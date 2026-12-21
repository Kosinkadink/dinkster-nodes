"""Model and text-encoder merging through the inference patcher contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar, cast

from dinkster_api.v1 import (
    CLIP_TYPE,
    CORE_FLOAT,
    MODEL_TYPE,
    Choice,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    Named,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementRule,
    TypeExpr,
    with_identity_replacement,
)


def _coefficient(name: str, *, subtract: bool = False) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_FLOAT),
        default=1.0,
        widget=NumberWidget(
            min=-10.0 if subtract else 0.0, max=10.0 if subtract else 1.0, step=0.01
        ),
    )


def _merge_schema(
    node_type: str, *, clip: bool = False, coefficient: str = "", display_name: str = ""
) -> NodeSchema:
    type_id = CLIP_TYPE if clip else MODEL_TYPE
    prefix = "clip" if clip else "model"
    inputs = (
        Input(prefix + "1", TypeExpr.concrete(type_id)),
        Input(prefix + "2", TypeExpr.concrete(type_id)),
    )
    if coefficient:
        inputs += (_coefficient(coefficient, subtract=coefficient == "multiplier"),)
    return NodeSchema(
        node_type=node_type,
        category="model/merging",
        body=(
            *inputs,
            Output("CLIP" if clip else "MODEL", TypeExpr.concrete(type_id)),
        ),
        display_name=display_name,
    )


def _merge(
    first: Any, second: Any, patch_strength: float, model_strength: float, *, clip: bool = False
) -> Any:
    merged = first.clone()
    patches = second.get_key_patches() if clip else second.get_key_patches("diffusion_model.")
    for key in patches:
        if clip and (key.endswith(".position_ids") or key.endswith(".logit_scale")):
            continue
        merged.add_patches({key: patches[key]}, patch_strength, model_strength)
    return merged


class ModelMergeSimple(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _merge_schema(
                "dinkster.models.model_merge_simple",
                coefficient="ratio",
                display_name="Model Merge Simple",
            ),
            "ModelMergeSimple",
        )

    @classmethod
    def execute(cls, *, model1: Any, model2: Any, ratio: float) -> Mapping[str, object]:
        return cls.outputs(MODEL=_merge(model1, model2, 1.0 - ratio, ratio))


class ModelMergeSubtract(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _merge_schema(
                "dinkster.models.model_merge_subtract",
                coefficient="multiplier",
                display_name="Model Merge Subtract",
            ),
            "ModelMergeSubtract",
        )

    @classmethod
    def execute(cls, *, model1: Any, model2: Any, multiplier: float) -> Mapping[str, object]:
        return cls.outputs(MODEL=_merge(model1, model2, -multiplier, multiplier))


class ModelMergeAdd(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _merge_schema("dinkster.models.model_merge_add", display_name="Model Merge Add"),
            "ModelMergeAdd",
        )

    @classmethod
    def execute(cls, *, model1: Any, model2: Any) -> Mapping[str, object]:
        return cls.outputs(MODEL=_merge(model1, model2, 1.0, 1.0))


class CLIPMergeSimple(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _merge_schema(
                "dinkster.models.clip_merge_simple",
                clip=True,
                coefficient="ratio",
                display_name="CLIP Merge Simple",
            ),
            "CLIPMergeSimple",
        )

    @classmethod
    def execute(cls, *, clip1: Any, clip2: Any, ratio: float) -> Mapping[str, object]:
        return cls.outputs(CLIP=_merge(clip1, clip2, 1.0 - ratio, ratio, clip=True))


class CLIPMergeSubtract(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _merge_schema(
                "dinkster.models.clip_merge_subtract",
                clip=True,
                coefficient="multiplier",
                display_name="CLIP Merge Subtract",
            ),
            "CLIPMergeSubtract",
        )

    @classmethod
    def execute(cls, *, clip1: Any, clip2: Any, multiplier: float) -> Mapping[str, object]:
        return cls.outputs(CLIP=_merge(clip1, clip2, -multiplier, multiplier, clip=True))


class CLIPMergeAdd(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _merge_schema(
                "dinkster.models.clip_merge_add", clip=True, display_name="CLIP Merge Add"
            ),
            "CLIPMergeAdd",
        )

    @classmethod
    def execute(cls, *, clip1: Any, clip2: Any) -> Mapping[str, object]:
        return cls.outputs(CLIP=_merge(clip1, clip2, 1.0, 1.0, clip=True))


def _block_key(name: str) -> str:
    """A block's member key: its prefix with the last dot dropped and dots as underscores."""
    return name.removesuffix(".").replace(".", "_")


class ModelMergeBlocks(Node):
    """Merges two models with one ratio per block prefix.

    ``BLOCKS`` lists ComfyUI's input ids, which are the model key prefixes the
    ratios apply to. Each becomes a member of the fixed ``ratios`` group, in the
    same order, with a display name derived from its member key."""

    NODE_TYPE: ClassVar[str] = "dinkster.models.model_merge_blocks"
    SOURCE: ClassVar[str] = "ModelMergeBlocks"
    DISPLAY_NAME: ClassVar[str] = "Model Merge Blocks"
    CATEGORY: ClassVar[str] = "model/merging"
    DESCRIPTION: ClassVar[str] = ""
    BLOCKS: ClassVar[tuple[str, ...]] = ("input", "middle", "out")

    @classmethod
    def define_schema(cls) -> NodeSchema:
        keys = tuple(_block_key(name) for name in cls.BLOCKS)
        schema = with_identity_replacement(
            NodeSchema(
                node_type=cls.NODE_TYPE,
                display_name=cls.DISPLAY_NAME,
                category=cls.CATEGORY,
                description=cls.DESCRIPTION,
                body=(
                    Input("model1", TypeExpr.concrete(MODEL_TYPE)),
                    Input("model2", TypeExpr.concrete(MODEL_TYPE)),
                    Group(
                        "ratios",
                        value=_coefficient("ratio"),
                        keys=Named(keys),
                        min_members=len(keys),
                        max_members=len(keys),
                        label="Block ratios",
                    ),
                    Output("MODEL", TypeExpr.concrete(MODEL_TYPE)),
                ),
            ),
            cls.SOURCE,
        )
        # ComfyUI stores each ratio under its block prefix; import each into its member.
        rule = ReplacementRule(
            from_type=cls.SOURCE,
            # ComfyUI 9e7bef50 defines each family's inputs in BLOCKS order.
            source_body=(
                Input("model1", TypeExpr.concrete(MODEL_TYPE)),
                Input("model2", TypeExpr.concrete(MODEL_TYPE)),
                *(_coefficient(name) for name in cls.BLOCKS),
                Output("MODEL", TypeExpr.concrete(MODEL_TYPE)),
            ),
            cases=(
                ReplacementCase.build(
                    cls.NODE_TYPE,
                    inputs={name: MappingSource.copy(name) for name in ("model1", "model2")},
                    outputs={"MODEL": "MODEL"},
                    input_families={
                        "ratios": InputFamilyMapping.from_members(
                            *(
                                InputFamilyMember.build(
                                    key, inputs={"ratio": MappingSource.copy(name)}
                                )
                                for key, name in zip(keys, cls.BLOCKS, strict=True)
                            )
                        )
                    },
                ),
            ),
        )
        return replace(schema, replacements=(rule,))

    @classmethod
    def execute(
        cls,
        *,
        model1: Any,
        model2: Any,
        ratios: Members[Item] | None = None,
        layout: Record | None = None,
    ) -> Mapping[str, object]:
        blocks = cls.BLOCKS
        if layout is not None:
            from .model_merging_specific import MERGE_LAYOUTS

            selected = next(
                node for node in (ModelMergeBlocks, *MERGE_LAYOUTS) if node.SOURCE == layout.key
            )
            blocks = selected.BLOCKS
            ratios = Members(
                Item(_block_key(name), layout[f"{selected.SOURCE}_{_block_key(name)}"])
                for name in blocks
            )
        assert ratios is not None
        prefixes = dict(zip((_block_key(name) for name in blocks), blocks, strict=True))
        by_prefix = {prefixes[member.key]: cast("float", member.value) for member in ratios}
        merged = model1.clone()
        patches = model2.get_key_patches("diffusion_model.")
        default_ratio = next(iter(by_prefix.values()))
        for key in patches:
            ratio = default_ratio
            unet_key = key[len("diffusion_model.") :]
            longest = 0
            for prefix, candidate in by_prefix.items():
                if unet_key.startswith(prefix) and longest < len(prefix):
                    ratio = candidate
                    longest = len(prefix)
            merged.add_patches({key: patches[key]}, 1.0 - ratio, ratio)
        return cls.outputs(MODEL=merged)


class ModelMergeBlocksV2(ModelMergeBlocks):
    NODE_TYPE = "dinkster.models.model_merge_blocks_v2"

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _merge_layout_schema()


def _merge_layout_schema() -> NodeSchema:
    from .model_merging_specific import MERGE_LAYOUTS

    layouts = (ModelMergeBlocks, *MERGE_LAYOUTS)
    rules: list[ReplacementRule] = []
    options: list[Option] = []
    for node in layouts:
        keys = tuple(_block_key(name) for name in node.BLOCKS)
        ratios = Group(
            "ratios",
            value=_coefficient("ratio"),
            keys=Named(keys),
            min_members=len(keys),
            max_members=len(keys),
            label="Block ratios",
        )
        options.append(
            Option(
                node.SOURCE,
                label=node.DISPLAY_NAME,
                rows=tuple(
                    replace(_coefficient(f"{node.SOURCE}_{key}"), label=key) for key in keys
                ),
            )
        )
        for native in (False, True):
            source = node.NODE_TYPE if native else node.SOURCE
            source_body = (
                Input("model1", TypeExpr.concrete(MODEL_TYPE)),
                Input("model2", TypeExpr.concrete(MODEL_TYPE)),
                *((ratios,) if native else tuple(_coefficient(name) for name in node.BLOCKS)),
                Output("MODEL", TypeExpr.concrete(MODEL_TYPE)),
            )
            inputs = {name: MappingSource.copy(name) for name in ("model1", "model2")}
            inputs.update(
                {
                    f"layout.{node.SOURCE}_{key}": MappingSource.copy(
                        f"ratios.{key}" if native else name
                    )
                    for key, name in zip(keys, node.BLOCKS, strict=True)
                }
            )
            rules.append(
                ReplacementRule(
                    from_type=source,
                    source_body=source_body,
                    preset_name=node.DISPLAY_NAME
                    if not native and node is not ModelMergeBlocks
                    else "",
                    preset_category=node.CATEGORY,
                    preset_search_terms=(node.SOURCE,),
                    cases=(
                        ReplacementCase.build(
                            ModelMergeBlocksV2.NODE_TYPE,
                            inputs=inputs,
                            outputs={"MODEL": "MODEL"},
                            slot_variants={"layout": node.SOURCE},
                        ),
                    ),
                )
            )
    return NodeSchema(
        node_type=ModelMergeBlocksV2.NODE_TYPE,
        display_name=ModelMergeBlocks.DISPLAY_NAME,
        category=ModelMergeBlocks.CATEGORY,
        body=(
            Input("model1", TypeExpr.concrete(MODEL_TYPE)),
            Input("model2", TypeExpr.concrete(MODEL_TYPE)),
            Choice(
                "layout", options=tuple(options), default=ModelMergeBlocks.SOURCE, label="Layout"
            ),
            Output("MODEL", TypeExpr.concrete(MODEL_TYPE)),
        ),
        replacements=tuple(rules),
    )
