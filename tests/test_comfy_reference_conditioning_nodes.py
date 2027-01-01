"""Public interfaces of image-edit conditioning nodes, without Torch."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import cast

import dinkster_core.conditioning
import dinkster_model_families.hunyuan
import dinkster_model_families.misc_models
import pytest
from dinkster_api.v1 import (
    CLIP_TYPE,
    CONDITIONING_TYPE,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    Input,
    Named,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    TypeExpr,
    schema_from_wire,
    schema_to_wire,
)
from dinkster_core.conditioning.reference_conditioning import (
    ReferenceLatent,
    ReferenceMultiLatent,
)
from dinkster_engine import ParentGraphBudget, admit_parent_graph
from dinkster_graph import Graph, GraphNode, Link, graph_to_wire, validate
from dinkster_model_families.hidream.hidream_patches import HiDreamO1ReferenceImages
from dinkster_model_families.misc_models.bernini_conditioning import BerniniConditioning
from dinkster_model_families.misc_models.boogu_encoders import TextEncodeBooguEdit
from dinkster_model_families.misc_models.fibo2_encoders import TextEncodeFibo2
from dinkster_model_families.misc_models.joyimage_encoders import TextEncodeJoyImageEdit
from dinkster_model_families.misc_models.mage_image_encoders import TextEncodeMageFlowEdit
from dinkster_model_families.misc_models.ming_image_encoders import TextEncodeMingImageEdit
from dinkster_model_families.misc_models.moss_image import TextEncodeMOSSImageEdit
from dinkster_model_families.misc_models.reference_conditioning import InstructPixToPixConditioning
from dinkster_model_families.qwen.qwen_image_encoders import TextEncodeQwenImage21
from dinkster_schema import ElaborationError, elaborate

from tests.body_rows import choices, groups, option_rows


def test_reference_conditioning_interfaces_and_manifest() -> None:
    for node, provider, package, node_id in (
        (
            InstructPixToPixConditioning,
            dinkster_model_families.misc_models,
            "model-families",
            "dinkster.misc.models.instruct_pix_to_pix_conditioning",
        ),
        (
            ReferenceLatent,
            dinkster_core.conditioning,
            "core",
            "dinkster.conditioning.reference_latent",
        ),
        (
            ReferenceMultiLatent,
            dinkster_core.conditioning,
            "core",
            "dinkster.conditioning.reference_multi_latent",
        ),
    ):
        manifest = tomllib.loads(
            (
                Path(__file__).resolve().parents[1]
                / f"packages/dinkster-nodes-{package}/dinkster-pack.toml"
            ).read_text()
        )
        assert node in provider.NODES
        assert node.schema().node_type == node_id
        assert node_id.rsplit(".", 1)[0] in manifest["pack"]["namespaces"]
    image_edit = InstructPixToPixConditioning.define_schema()
    assert [(port.id, port.type) for port in image_edit.inputs] == [
        ("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
        ("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ("vae", TypeExpr.concrete(VAE_TYPE)),
        ("pixels", TypeExpr.concrete(IMAGE_TYPE)),
    ]
    assert [(port.id, port.type) for port in image_edit.outputs] == [
        ("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
        ("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ("latent", TypeExpr.concrete(LATENT_TYPE)),
    ]
    reference = ReferenceLatent.define_schema()
    assert not reference.inputs[1].required
    conditioning = [["embedding", {"reference_latents": ["first"], "strength": 0.7}]]
    assert ReferenceLatent.execute(conditioning=conditioning)["CONDITIONING"] is conditioning


def test_hunyuan_vision_interfaces_are_native() -> None:
    from dinkster_api.v1 import (
        CLIP_VISION_OUTPUT_TYPE,
    )
    from dinkster_model_families.hunyuan.hunyuan3d import (
        Hunyuan3Dv2Conditioning,
        Hunyuan3Dv2ConditioningMultiView,
    )

    for node in (Hunyuan3Dv2Conditioning, Hunyuan3Dv2ConditioningMultiView):
        assert node in dinkster_model_families.hunyuan.NODES
        schema = node.schema()
        assert schema.category == "model/conditioning/hunyuan 3d"
        assert [(port.id, port.type) for port in schema.outputs] == [
            ("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
            ("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ]
        assert all(
            port.type == TypeExpr.concrete(CLIP_VISION_OUTPUT_TYPE) for port in schema.inputs
        )
    single, multi = Hunyuan3Dv2Conditioning, Hunyuan3Dv2ConditioningMultiView
    assert [(port.id, port.required) for port in single.schema().inputs] == [
        ("clip_vision_output", True)
    ]
    assert [(port.id, port.required) for port in multi.schema().inputs] == [
        ("front", False),
        ("left", False),
        ("back", False),
        ("right", False),
    ]


def test_reference_multi_latent_exposes_resize_and_optional_ordered_images() -> None:
    schema = ReferenceMultiLatent.schema()
    assert [(port.id, port.required) for port in schema.inputs] == [
        ("positive", True),
        ("negative", False),
        ("vae", False),
    ]
    assert [(port.id, port.type) for port in schema.outputs] == [
        ("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
        ("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ("empty_latent", TypeExpr.concrete(LATENT_TYPE)),
    ]
    combo = choices(schema)[0]
    assert combo.id == "resolution" and combo.default is None
    assert [option.key for option in combo.options] == ["keep resolution", "resize"]
    megapixels = option_rows(combo, combo.options[1])[0]
    assert isinstance(megapixels, Input)
    assert megapixels.id == "megapixels" and megapixels.default == 1.0
    assert isinstance(megapixels.widget, NumberWidget)
    assert megapixels.widget.min == 0.01
    assert megapixels.widget.max == 16.0
    family = groups(schema)[0]
    value = cast(Input, family.value)
    assert family.id == "images"
    assert (family.min_members, family.max_members, cast(Numbered, family.keys).prefix) == (
        1,
        100,
        "image",
    )
    assert isinstance(family.value, Input)
    assert value.type == TypeExpr.concrete(IMAGE_TYPE)


@pytest.mark.parametrize("node_type", ["TextEncodeMOSSImageEdit", "ReferenceMultiLatent"])
@pytest.mark.parametrize("connected", [(), (2, 9), (0,)])
def test_reference_image_families_keep_required_initial_positions(
    node_type: str, connected: tuple[int, ...]
) -> None:
    moss = node_type == "TextEncodeMOSSImageEdit"
    node = TextEncodeMOSSImageEdit if moss else ReferenceMultiLatent
    schema = schema_from_wire(schema_to_wire(node.schema()))
    family = groups(schema)[0]
    value = cast(Input, family.value)
    prefix = "image_" if moss else "image"
    assert (family.min_members, family.max_members, cast(Numbered, family.keys).prefix) == (
        1,
        10 if moss else 100,
        prefix,
    )
    assert isinstance(family.value, Input)
    assert value.required is moss
    member_indices = (9, 2, 0) if moss else (10, 9, 2, 0)
    members = tuple(f"images.{prefix}{index}" for index in member_indices)
    stored: dict[str, object] = (
        {
            "clip": Link("source", "clip"),
            "prompt": "edit",
            "vae": Link("source", "vae"),
            "edit_format": "Moss-Image-Edit",
        }
        if moss
        else {"positive": Link("source", "conditioning")}
    )
    choices = {} if moss else {"resolution": "keep resolution"}
    effective = elaborate(schema, (*stored, *members), slot_variants=choices)
    # The initial required member is the first position, whatever its key.
    assert sorted(
        (port.id, port.required) for port in effective.inputs if port.id in members
    ) == sorted(
        (f"images.{prefix}{index}", moss and position == 0)
        for position, index in enumerate(member_indices)
    )
    if moss:
        with pytest.raises(ElaborationError, match="needs at least 1 members"):
            elaborate(schema, stored, slot_variants=choices)
    else:
        absent = elaborate(schema, stored, slot_variants=choices)
        assert not [port.id for port in absent.inputs if port.id.startswith("images.")]
    if moss:
        # The limit counts members; a key's number is not a position.
        elaborate(schema, (*stored, *members, "images.image_10"))
        with pytest.raises(ElaborationError, match="more than 10 members"):
            elaborate(schema, (*stored, *(f"images.image_{index}" for index in range(11))))
    assert family.optional_after_minimum
    source = NodeSchema(
        "test.source",
        body=(
            Output("clip", TypeExpr.concrete(CLIP_TYPE)),
            Output("vae", TypeExpr.concrete(VAE_TYPE)),
            Output("image", TypeExpr.concrete(IMAGE_TYPE)),
            Output("conditioning", TypeExpr.concrete(CONDITIONING_TYPE)),
        ),
    )
    sink = NodeSchema(
        "test.sink",
        body=(
            Input("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
            Input("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ),
    )
    stored.update({f"images.{prefix}{index}": Link("source", "image") for index in connected})
    graph = Graph(
        {
            "source": GraphNode(source.node_type),
            "encode": GraphNode(schema.node_type, stored),
            "sink": GraphNode(
                sink.node_type,
                {
                    "positive": Link("encode", "CONDITIONING" if moss else "positive"),
                    "negative": Link("encode", "CONDITIONING" if moss else "negative"),
                },
            ),
        }
    )
    schemas = {item.node_type: item for item in (source, effective, sink)}
    diagnostics = validate(graph, schemas, ("sink",))
    assert [(item.code, item.node_id, item.input_id) for item in diagnostics] == (
        [("missing-input", "encode", f"images.{prefix}{member_indices[0]}")]
        if moss and member_indices[0] not in connected
        else []
    )
    if diagnostics:
        return
    before = graph_to_wire(graph)
    admitted = admit_parent_graph(
        graph,
        graph_to_wire(Graph({})),
        namespace="test.reference_images",
        origins=(),
        virtual_joins=(),
        budget=ParentGraphBudget(),
        schemas=schemas,
    )
    assert graph_to_wire(admitted.graph) == graph_to_wire(graph) == before
    if moss:
        without_vae = Graph(
            {
                **graph.nodes,
                "encode": GraphNode(
                    schema.node_type, {k: v for k, v in stored.items() if k != "vae"}
                ),
            }
        )
        assert validate(without_vae, schemas, ("sink",)) == []
    required_controls = ("clip", "prompt") if moss else ("positive",)
    for missing in required_controls:
        incomplete = Graph(
            {
                **graph.nodes,
                "encode": GraphNode(
                    schema.node_type, {k: v for k, v in stored.items() if k != missing}
                ),
            }
        )
        assert [
            (item.code, item.input_id) for item in validate(incomplete, schemas, ("sink",))
        ] == [("missing-input", missing)]


@pytest.mark.parametrize("connected", [(), (1, 4)])
def test_joy_authored_image_members_are_optional_in_native_graphs(
    connected: tuple[int, ...],
) -> None:
    schema = schema_from_wire(schema_to_wire(TextEncodeJoyImageEdit.schema()))
    family = groups(schema)[0]
    assert (family.min_members, family.max_members) == (0, 6)
    members = tuple(f"images.image{index}" for index in range(6))
    effective = elaborate(schema, ("clip", "prompt", *members))
    source = NodeSchema(
        "test.source",
        body=(
            Output("clip", TypeExpr.concrete(CLIP_TYPE)),
            Output("image", TypeExpr.concrete(IMAGE_TYPE)),
        ),
    )
    sink = NodeSchema(
        "test.sink",
        body=(
            Input("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
            Input("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ),
    )
    image_links = {members[index]: Link("source", "image") for index in connected}
    graph = Graph(
        {
            "source": GraphNode(source.node_type),
            "positive": GraphNode(
                schema.node_type, {"clip": Link("source", "clip"), "prompt": "edit", **image_links}
            ),
            "negative": GraphNode(
                schema.node_type, {"clip": Link("source", "clip"), "prompt": "avoid", **image_links}
            ),
            "sink": GraphNode(
                sink.node_type,
                {
                    "positive": Link("positive", "CONDITIONING"),
                    "negative": Link("negative", "CONDITIONING"),
                },
            ),
        }
    )
    before = graph_to_wire(graph)
    schemas = {item.node_type: item for item in (source, effective, sink)}
    assert validate(graph, schemas, ("sink",)) == []
    admitted = admit_parent_graph(
        graph,
        graph_to_wire(Graph({})),
        namespace="test.joy",
        origins=(),
        virtual_joins=(),
        budget=ParentGraphBudget(),
        schemas=schemas,
    )
    assert graph_to_wire(admitted.graph) == before
    assert graph_to_wire(graph) == before
    assert sorted(
        (port.id, port.type, port.required) for port in effective.inputs if port.id in members
    ) == sorted((member, TypeExpr.concrete(IMAGE_TYPE), False) for member in members)
    missing_clip = Graph(
        {**graph.nodes, "positive": GraphNode(schema.node_type, {"prompt": "edit"})}
    )
    assert [
        (item.code, item.node_id, item.input_id)
        for item in validate(missing_clip, schemas, ("sink",))
    ] == [("missing-input", "positive", "clip")]


@pytest.mark.parametrize("member_count,connected", [(1, ()), (16, (1, 13))])
def test_boogu_authored_image_members_are_optional_in_native_graphs(
    member_count: int, connected: tuple[int, ...]
) -> None:
    schema = schema_from_wire(schema_to_wire(TextEncodeBooguEdit.schema()))
    family = groups(schema)[0]
    assert family.min_members == 0
    assert cast(Named, family.keys).names == tuple(f"image_{index}" for index in range(1, 17))
    members = tuple(f"images.image_{index}" for index in range(1, member_count + 1))
    required = ("clip", "prompt", "negative_prompt", "vae")
    effective = elaborate(schema, (*required, *members))
    absent = elaborate(schema, required)
    assert sorted(port.id for port in absent.inputs) == sorted(required)
    source = NodeSchema(
        "test.source",
        body=(
            Output("clip", TypeExpr.concrete(CLIP_TYPE)),
            Output("vae", TypeExpr.concrete(VAE_TYPE)),
            Output("image", TypeExpr.concrete(IMAGE_TYPE)),
        ),
    )
    sink = NodeSchema(
        "test.sink",
        body=(
            Input("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
            Input("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ),
    )
    inputs = {
        "clip": Link("source", "clip"),
        "vae": Link("source", "vae"),
        "prompt": "edit",
        "negative_prompt": "avoid",
        **{f"images.image_{index}": Link("source", "image") for index in connected},
    }
    graph = Graph(
        {
            "source": GraphNode(source.node_type),
            "encode": GraphNode(schema.node_type, inputs),
            "sink": GraphNode(
                sink.node_type,
                {"positive": Link("encode", "positive"), "negative": Link("encode", "negative")},
            ),
        }
    )
    schemas = {item.node_type: item for item in (source, effective, sink)}
    before = graph_to_wire(graph)
    assert validate(graph, schemas, ("sink",)) == []
    admitted = admit_parent_graph(
        graph,
        graph_to_wire(Graph({})),
        namespace="test.boogu",
        origins=(),
        virtual_joins=(),
        budget=ParentGraphBudget(),
        schemas=schemas,
    )
    assert graph_to_wire(admitted.graph) == graph_to_wire(graph) == before
    assert sorted(
        (port.id, port.type, port.required) for port in effective.inputs if port.id in members
    ) == sorted((member, TypeExpr.concrete(IMAGE_TYPE), False) for member in members)
    for missing in ("clip", "vae"):
        incomplete = Graph(
            {
                **graph.nodes,
                "encode": GraphNode(
                    schema.node_type, {k: v for k, v in inputs.items() if k != missing}
                ),
            }
        )
        assert [
            (item.code, item.node_id, item.input_id)
            for item in validate(incomplete, schemas, ("sink",))
        ] == [("missing-input", "encode", missing)]


@pytest.mark.parametrize("node_type", ["BerniniConditioning", "HiDreamO1ReferenceImages"])
@pytest.mark.parametrize("state", ["absent", "unconnected", "sparse"])
def test_vision_reference_image_members_are_optional_in_native_graphs(
    node_type: str, state: str
) -> None:
    node = {
        "BerniniConditioning": BerniniConditioning,
        "HiDreamO1ReferenceImages": HiDreamO1ReferenceImages,
    }[node_type]
    schema = schema_from_wire(schema_to_wire(node.schema()))
    family = groups(schema)[0]
    assert family.min_members == 0
    if node_type == "BerniniConditioning":
        assert (family.id, family.max_members, cast(Numbered, family.keys).prefix) == (
            "reference_images",
            8,
            "reference_image_",
        )
        names = ("reference_image_0", "reference_image_7")
    else:
        assert family.id == "images"
        assert cast(Named, family.keys).names == tuple(f"image_{index}" for index in range(1, 101))
        names = ("image_1", "image_100")
    members = () if state == "absent" else tuple(f"{family.id}.{name}" for name in names)
    effective = elaborate(schema, (*[port.id for port in schema.inputs], *members))
    assert [
        (port.id, port.type, port.required) for port in effective.inputs if port.id in members
    ] == [(member, TypeExpr.concrete(IMAGE_TYPE), False) for member in members]
    source = NodeSchema(
        "test.source",
        body=(
            Output("conditioning", TypeExpr.concrete(CONDITIONING_TYPE)),
            Output("vae", TypeExpr.concrete(VAE_TYPE)),
            Output("image", TypeExpr.concrete(IMAGE_TYPE)),
        ),
    )
    sink = NodeSchema(
        "test.sink",
        body=(
            Input("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
            Input("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ),
    )
    inputs = {
        "positive": Link("source", "conditioning"),
        "negative": Link("source", "conditioning"),
    }
    if node_type == "BerniniConditioning":
        inputs["vae"] = Link("source", "vae")
    if state == "sparse":
        inputs[f"{family.id}.{names[-1]}"] = Link("source", "image")
    graph = Graph(
        {
            "source": GraphNode(source.node_type),
            "encode": GraphNode(schema.node_type, inputs),
            "sink": GraphNode(
                sink.node_type,
                {"positive": Link("encode", "positive"), "negative": Link("encode", "negative")},
            ),
        }
    )
    schemas = {item.node_type: item for item in (source, effective, sink)}
    before = graph_to_wire(graph)
    assert validate(graph, schemas, ("sink",)) == []
    admitted = admit_parent_graph(
        graph,
        graph_to_wire(Graph({})),
        namespace="test.vision",
        origins=(),
        virtual_joins=(),
        budget=ParentGraphBudget(),
        schemas=schemas,
    )
    assert graph_to_wire(admitted.graph) == graph_to_wire(graph) == before
    for missing in (
        ("positive", "negative", "vae")
        if node_type == "BerniniConditioning"
        else ("positive", "negative")
    ):
        incomplete = Graph(
            {
                **graph.nodes,
                "encode": GraphNode(
                    schema.node_type,
                    {key: value for key, value in inputs.items() if key != missing},
                ),
            }
        )
        assert [
            (item.code, item.node_id, item.input_id)
            for item in validate(incomplete, schemas, ("sink",))
        ] == [("missing-input", "encode", missing)]


@pytest.mark.parametrize(
    "node_type",
    [
        "TextEncodeQwenImage21",
        "TextEncodeMingImageEdit",
        "TextEncodeMageFlowEdit",
        "TextEncodeFibo2",
    ],
)
@pytest.mark.parametrize("state", ["absent", "unconnected", "sparse"])
def test_model_encoder_authored_images_are_optional_in_native_graphs(
    node_type: str, state: str
) -> None:
    node = {
        "TextEncodeQwenImage21": TextEncodeQwenImage21,
        "TextEncodeMingImageEdit": TextEncodeMingImageEdit,
        "TextEncodeMageFlowEdit": TextEncodeMageFlowEdit,
        "TextEncodeFibo2": TextEncodeFibo2,
    }[node_type]
    schema = schema_from_wire(schema_to_wire(node.schema()))
    family = groups(schema)[0]
    limit = 8 if node_type == "TextEncodeMingImageEdit" else 16
    assert (family.id, family.min_members) == ("images", 0)
    assert cast(Named, family.keys).names == tuple(
        f"image_{index}" for index in range(1, limit + 1)
    )
    assert not next(port for port in schema.inputs if port.id == "vae").required
    members = (
        () if state == "absent" else tuple(f"images.image_{index}" for index in range(1, limit + 1))
    )
    effective = elaborate(schema, (*[port.id for port in schema.inputs], *members))
    assert [
        (port.id, port.type, port.required) for port in effective.inputs if port.id in members
    ] == [(member, TypeExpr.concrete(IMAGE_TYPE), False) for member in members]
    source = NodeSchema(
        "test.source",
        body=(
            Output("clip", TypeExpr.concrete(CLIP_TYPE)),
            Output("image", TypeExpr.concrete(IMAGE_TYPE)),
        ),
    )
    sink = NodeSchema(
        "test.sink",
        body=(
            Input("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
            Input("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
        ),
    )
    inputs: dict[str, object] = {"clip": Link("source", "clip"), "prompt": "edit"}
    if any(port.id == "negative_prompt" for port in schema.inputs):
        inputs["negative_prompt"] = "avoid"
    if state == "sparse":
        inputs.update({f"images.image_{index}": Link("source", "image") for index in (2, limit)})
    paired = node_type != "TextEncodeMingImageEdit"
    graph = Graph(
        {
            "source": GraphNode(source.node_type),
            "encode": GraphNode(schema.node_type, inputs),
            "sink": GraphNode(
                sink.node_type,
                {
                    "positive": Link("encode", "positive" if paired else "CONDITIONING"),
                    "negative": Link("encode", "negative" if paired else "CONDITIONING"),
                },
            ),
        }
    )
    schemas = {item.node_type: item for item in (source, effective, sink)}
    before = graph_to_wire(graph)
    assert validate(graph, schemas, ("sink",)) == []
    admitted = admit_parent_graph(
        graph,
        graph_to_wire(Graph({})),
        namespace="test.encoders",
        origins=(),
        virtual_joins=(),
        budget=ParentGraphBudget(),
        schemas=schemas,
    )
    assert graph_to_wire(admitted.graph) == graph_to_wire(graph) == before
    for missing in ("clip", "prompt"):
        incomplete = Graph(
            {
                **graph.nodes,
                "encode": GraphNode(
                    schema.node_type,
                    {key: value for key, value in inputs.items() if key != missing},
                ),
            }
        )
        assert [
            (item.code, item.node_id, item.input_id)
            for item in validate(incomplete, schemas, ("sink",))
        ] == [("missing-input", "encode", missing)]
