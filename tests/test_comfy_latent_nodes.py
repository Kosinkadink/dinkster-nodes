"""Core latent node interfaces and metadata behavior stay exact."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dinkster_3d_models
import dinkster_flux
import dinkster_hidream
import dinkster_hunyuan
import dinkster_latent
import dinkster_misc_models
import dinkster_qwen
import dinkster_sd
import numpy as np
import pytest
from dinkster_api.v1 import Node, NodeSchema, Output, TypeExpr
from dinkster_graph import Graph, GraphNode, Link
from dinkster_latent.latent import (
    RepeatLatentBatch,
    SetLatentNoiseMask,
)
from dinkster_misc_models.mochi import EmptyMochiLatentVideo
from dinkster_values import EncodedLatentTensor, decode_latent, encode_latent

from dinkster.compose import PackSpec, ServingComposer, _installed_pack_spec
from tests.async_scenarios import run_scenario


@pytest.mark.parametrize("indices", [None, [9, 4]])
def test_accumulated_latent_seed_reset_preserves_tensors_and_batch_control(
    monkeypatch: pytest.MonkeyPatch,
    indices: list[int] | None,
) -> None:
    import torch
    from dinkster_api.v1 import (
        LATENT_TYPE,
        TypeRegistry,
        materialize_latent,
        register_inference_types,
    )
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_inference.cli_args import args
    from dinkster_latent.latent import PickFromLatentBatch
    from dinkster_latent.latent_advanced import LatentBatchSeedBehavior
    from dinkster_latent.post_processing import BatchLatentsNode
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import register_core_types
    from dinkster_workers import InProcessWorker

    monkeypatch.setattr(args, "cpu", True)
    from dinkster_inference.sample import prepare_noise

    samples = torch.arange(48, dtype=torch.float32).reshape(2, 4, 2, 3) / 7
    mask = torch.arange(12, dtype=torch.float32).reshape(2, 1, 2, 3) / 12

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "latent-fixture.seed_source",
                body=(Output("latent", TypeExpr.concrete(LATENT_TYPE)),),
            )

        @classmethod
        def execute(cls) -> Any:
            latent: dict[str, Any] = {"samples": samples, "noise_mask": mask}
            if indices is not None:
                latent["batch_index"] = indices
            return cls.outputs(latent=latent)

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_inference_types(registry)
        nodes = (Source, BatchLatentsNode, PickFromLatentBatch, LatentBatchSeedBehavior)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        result = await engine.run(
            Graph(
                {
                    "source": GraphNode("latent-fixture.seed_source"),
                    "join": GraphNode(
                        "dinkster.latent.batch_latents",
                        {f"latents.latent{i}": Link("source", "latent") for i in range(3)},
                        output_members={"latents": ("latent0", "latent1", "latent2")},
                        slot_variants={"if_sizes_differ": "stop"},
                    ),
                    "prefix": GraphNode(
                        "dinkster.latent.pick_from_latent_batch",
                        {"samples": Link("join", "LATENT"), "pick.start": 0, "pick.count": 5},
                        slot_variants={"pick": "range"},
                    ),
                    "reset": GraphNode(
                        "dinkster.latent.latent_batch_seed_behavior",
                        {"samples": Link("prefix", "LATENT"), "seed_behavior": "random"},
                    ),
                }
            ),
            ["prefix", "reset"],
        )
        control = materialize_latent(result.outputs["prefix"]["LATENT"].resolve())
        reset = materialize_latent(result.outputs["reset"]["LATENT"].resolve())
        expected_samples = torch.cat([samples] * 3)[:5]
        expected_mask = torch.cat([mask] * 3)[:5]
        for latent in (control, reset):
            assert torch.equal(latent["samples"], expected_samples)
            assert torch.equal(latent["noise_mask"], expected_mask)
        assert control["batch_index"] == ([0, 1, 0, 1, 0] if indices is None else [9, 4, 9, 4, 9])
        assert "batch_index" not in reset
        expected_noise = torch.randn(
            expected_samples.shape, generator=torch.Generator().manual_seed(123)
        )
        reset_noise = prepare_noise(reset["samples"], 123, reset.get("batch_index"))
        control_noise = prepare_noise(control["samples"], 123, control["batch_index"])
        assert isinstance(reset_noise, torch.Tensor)
        assert isinstance(control_noise, torch.Tensor)
        assert torch.equal(reset_noise, expected_noise)
        assert not torch.equal(control_noise, expected_noise)

    run_scenario(scenario())


def test_latent_info_unknown_dimensions_do_not_fail_worker_execution() -> None:
    import torch
    from dinkster_api.v1 import (
        CORE_INT,
        LATENT_TYPE,
        Input,
        TypeRegistry,
        register_inference_types,
    )
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_latent.image_dimensions import GetLatentSize
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import register_core_types
    from dinkster_workers import InProcessWorker

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="latent-fixture.info_source",
                body=(
                    Input("case", TypeExpr.concrete(CORE_INT)),
                    Output("latent", TypeExpr.concrete(LATENT_TYPE)),
                ),
            )

        @classmethod
        def execute(cls, *, case: int) -> Any:
            samples = torch.ones((2, 4, 2, 3) if case == 0 else (5, 4, 7, 2, 3))
            latent: dict[str, Any] = {"samples": samples}
            if case == 2:
                latent.update(downscale_ratio_spacial=8, frame_count_latent=7, picture_frames=25)
            return cls.outputs(latent=latent)

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_inference_types(registry)
        nodes = (Source, GetLatentSize)
        schemas = build_schemas(nodes)
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        for case in range(3):
            result = await engine.run(
                Graph(
                    nodes={
                        "source": GraphNode("latent-fixture.info_source", {"case": case}),
                        "info": GraphNode(
                            "dinkster.latent.get_latent_size", {"latent": Link("source", "latent")}
                        ),
                    }
                ),
                ["info"],
            )
            outputs = result.outputs["info"]
            assert outputs["batch_size"].resolve() == (2 if case == 0 else 5)
            assert outputs["frames"].resolve() == (1 if case == 0 else 7)
            assert outputs["is_video"].resolve() is (case != 0)
            assert outputs["width"].resolve() == 3 and outputs["height"].resolve() == 2
            if case == 2:
                assert outputs["pixel_width"].resolve() == 24
                assert outputs["pixel_height"].resolve() == 16
                assert outputs["picture_frames"].resolve() == 25
            else:
                assert outputs["pixel_width"].type_id == "core.absent"
                assert outputs["pixel_height"].type_id == "core.absent"
                if case == 0:
                    assert outputs["picture_frames"].resolve() == 1
                else:
                    assert outputs["picture_frames"].type_id == "core.absent"

    run_scenario(scenario())


def test_mochi_interface_is_registered_with_temporal_widget_defaults() -> None:
    schema = EmptyMochiLatentVideo.schema()
    assert EmptyMochiLatentVideo in dinkster_misc_models.NODES
    assert schema.node_type == "dinkster.misc.models.empty_mochi_latent_video"
    assert schema.category == "model/latent/mochi"
    assert [(spec.id, spec.default) for spec in schema.inputs] == [
        ("width", 848),
        ("height", 480),
        ("length", 25),
        ("batch_size", 1),
    ]
    assert [(spec.id, spec.type.types) for spec in schema.outputs] == [("LATENT", ("LATENT",))]


@pytest.mark.parametrize(
    ("node_id", "display", "category", "inputs"),
    [
        (
            "dinkster.latent.empty_latent_image",
            "Empty Latent Image",
            "",
            ("width", "height", "batch_size"),
        ),
        (
            "dinkster.sd.empty_sd3_latent_image",
            "EmptySD3LatentImage",
            "/stable diffusion",
            ("width", "height", "batch_size"),
        ),
        (
            "dinkster.flux.empty_flux2_latent_image",
            "Empty Flux 2 Latent",
            "/flux",
            ("width", "height", "batch_size"),
        ),
        (
            "dinkster.misc.models.empty_chroma_radiance_latent_image",
            "EmptyChromaRadianceLatentImage",
            "/chroma radiance",
            ("width", "height", "batch_size"),
        ),
        (
            "dinkster.hidream.empty_hi_dream_o1_latent_image",
            "Empty HiDream-O1 Latent Image",
            "/hidream",
            ("width", "height", "batch_size"),
        ),
        (
            "dinkster.qwen.empty_qwen_image_layered_latent_image",
            "Empty Qwen Image Layered Latent",
            "/qwen",
            ("width", "height", "layers", "batch_size"),
        ),
        (
            "dinkster.hunyuan.empty_latent_hunyuan3_dv2",
            "Empty Hunyuan 3D v2 Latent",
            "/hunyuan 3d",
            ("resolution", "batch_size"),
        ),
        (
            "dinkster.3d.models.empty_trellis2_latent_structure",
            "Empty Trellis2 Latent Structure",
            "/trellis",
            ("batch_size",),
        ),
        (
            "dinkster.latent.repeat_latent_batch",
            "Repeat Latent Batch",
            "/batch",
            ("samples", "amount"),
        ),
        ("dinkster.latent.set_latent_noise_mask", "Set Latent Noise Mask", "", ("samples", "mask")),
    ],
)
def test_latent_schemas_use_exact_core_interfaces(
    node_id: str, display: str, category: str, inputs: tuple[str, ...]
) -> None:
    node = next(
        node
        for pack in (
            dinkster_latent,
            dinkster_sd,
            dinkster_flux,
            dinkster_hidream,
            dinkster_misc_models,
            dinkster_qwen,
            dinkster_hunyuan,
            dinkster_3d_models,
        )
        for node in pack.NODES
        if node.schema().node_type == node_id
    )
    schema = node.schema()
    assert schema.display_name == display
    assert schema.category == (
        category if category == "experimental" else "model/latent" + category
    )
    assert tuple(spec.id for spec in schema.inputs) == inputs
    assert tuple((spec.id, spec.type.types) for spec in schema.outputs) == (
        ("LATENT", ("LATENT",)),
    )


class ArrayTensor:
    """CPU array fixture for tensor-only slicing, cloning and repetition."""

    def __init__(self, values: object) -> None:
        self.array = np.asarray(values)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape

    @property
    def ndim(self) -> int:
        return self.array.ndim

    def __getitem__(self, key: object) -> ArrayTensor:
        return ArrayTensor(self.array[cast(Any, key)])

    def __setitem__(self, key: object, value: ArrayTensor) -> None:
        self.array[cast(Any, key)] = value.array

    def __mul__(self, value: float) -> ArrayTensor:
        return ArrayTensor(self.array * value)

    def __add__(self, value: ArrayTensor) -> ArrayTensor:
        return ArrayTensor(self.array + value.array)

    def clone(self) -> ArrayTensor:
        return ArrayTensor(self.array.copy())

    def repeat(self, *shape: Any) -> ArrayTensor:
        dimensions = shape[0] if len(shape) == 1 else shape
        return ArrayTensor(np.tile(self.array, dimensions))

    def reshape(self, shape: tuple[int, ...]) -> ArrayTensor:
        return ArrayTensor(self.array.reshape(shape))

    def detach(self) -> ArrayTensor:
        return self


def test_repeat_offsets_nonconsecutive_indices_and_repeats_original_masks() -> None:
    source = ArrayTensor(np.array([10, 20, 30]).reshape(3, 1, 1, 1))
    masks = ArrayTensor(np.array([2, 7]).reshape(2, 1, 1, 1))
    latent = {"samples": source, "noise_mask": masks, "batch_index": [4, 9, 6]}
    result = cast(dict[str, Any], RepeatLatentBatch.execute(samples=latent, amount=3)["LATENT"])
    assert result["samples"].array.flatten().tolist() == [10, 20, 30] * 3
    assert result["noise_mask"].array.flatten().tolist() == [2, 7] * 3
    assert result["batch_index"] == [4, 9, 6, 10, 15, 12, 16, 21, 18]
    assert latent["batch_index"] == [4, 9, 6]


def test_mask_shape_is_batch_channel_height_width_without_changing_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(as_tensor=ArrayTensor))
    samples = object()
    mask = np.arange(24).reshape(2, 3, 4)
    latent = {"samples": samples, "note": "preserved"}
    result = cast(dict[str, Any], SetLatentNoiseMask.execute(samples=latent, mask=mask)["LATENT"])
    assert result["samples"] is samples
    assert result["note"] == "preserved"
    assert isinstance(result["noise_mask"], ArrayTensor)
    np.testing.assert_array_equal(result["noise_mask"].array, mask[:, None, :, :])
    assert "noise_mask" not in latent


class PortableLatentSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="latent-fixture.source",
            body=(
                Output("samples", TypeExpr.concrete("LATENT")),
                Output("mask", TypeExpr.concrete("MASK")),
            ),
        )

    @classmethod
    def execute(cls) -> dict[str, object]:
        return {
            "samples": {
                "samples": EncodedLatentTensor(
                    "float32", (1, 2, 2, 3), np.arange(12, dtype=np.float32).tobytes()
                ),
                "note": "keep",
            },
            "mask": np.arange(6, dtype=np.float32).reshape(1, 2, 3) / 5,
        }


@pytest.mark.parametrize("in_process", (True, False))
def test_manifest_executes_latent_and_mask_without_host_types(
    tmp_path: Path, in_process: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            as_tensor=np.asarray,
            cuda=SimpleNamespace(is_available=lambda: False),
            version=SimpleNamespace(hip=None),
        ),
    )

    async def scenario() -> None:
        composer = ServingComposer(worker_env={"PYTHONPATH": str(Path(__file__).parent)})
        try:
            (tmp_path / "latent_fixture_sources.py").write_text(
                "from test_comfy_latent_nodes import PortableLatentSource\n"
                "from dinkster_api.v1 import register_inference_types\n"
                "import sys, numpy as np\n"
                "from types import SimpleNamespace\n"
                "sys.modules.setdefault('torch', SimpleNamespace(as_tensor=np.asarray, "
                "cuda=SimpleNamespace(is_available=lambda: False), "
                "version=SimpleNamespace(hip=None)))\n"
                "NODES = (PortableLatentSource,)\n",
                encoding="ascii",
            )
            source_manifest = tmp_path / "dinkster-pack.toml"
            source_manifest.write_text(
                '[pack]\nname="latent-fixture"\npublisher="dinkster"\n'
                'namespaces=["latent-fixture"]\n[pack.entry]\n'
                'nodes="latent_fixture_sources:NODES"\n'
                'types="latent_fixture_sources:register_inference_types"\n',
                encoding="ascii",
            )
            await composer.add_pack(
                _installed_pack_spec("dinkster-latent", "dinkster_latent", in_process=in_process)
            )
            await composer.add_pack(PackSpec(manifest=source_manifest, in_process=in_process))
            tensor = EncodedLatentTensor(
                dtype="float32", shape=(1, 2, 2, 3), data=np.arange(12, dtype=np.float32).tobytes()
            )
            mask = np.arange(6, dtype=np.float32).reshape(1, 2, 3) / 5
            result = await composer.composition.make_engine(lambda _event: None).run(
                Graph(
                    nodes={
                        "source": GraphNode("latent-fixture.source"),
                        "masked": GraphNode(
                            "dinkster.latent.set_latent_noise_mask",
                            {"samples": Link("source", "samples"), "mask": Link("source", "mask")},
                        ),
                    }
                ),
                ["masked"],
            )
            output = cast(
                dict[str, Any],
                decode_latent(encode_latent(result.outputs["masked"]["LATENT"].resolve())),
            )
            assert output["samples"] == tensor
            assert output["noise_mask"].shape == (1, 1, 2, 3)
            assert output["noise_mask"].data == mask.tobytes()
            assert output["note"] == "keep"
        finally:
            await composer.close()

    run_scenario(scenario())
