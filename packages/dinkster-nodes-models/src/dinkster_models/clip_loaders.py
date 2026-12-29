"""Multi-checkpoint text encoders using admitted assets and embedding mounts."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    ASSET_TYPE,
    CLIP_TYPE,
    AssetRef,
    AssetWidget,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    LocalAssetRef,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    TypeExpr,
    initialize_inference_process,
    mount_roots_for_kind,
)
from dinkster_pack_helpers.model_file_loaders import combo_input, tracked_model_loading

from .model_file_loaders import (
    CLIP_TYPES,
    DUAL_CLIP_TYPES,
    CLIPLoader,
    DualCLIPLoader,
)


def _schema(node_type: str, display_name: str, recipe: str, count: int) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category="model/loaders",
        description="Recipes:\n" + recipe,
        body=(
            *tuple(
                Input(
                    f"clip_name{index}",
                    TypeExpr.concrete(ASSET_TYPE),
                    label=f"CLIP {index}",
                    widget=AssetWidget(kind="model/text-encoder"),
                )
                for index in range(1, count + 1)
            ),
            Output("CLIP", TypeExpr.concrete(CLIP_TYPE)),
        ),
        occupies=("gpu",),
    )


def _load_clip(names: tuple[object, ...]) -> Any:
    paths: list[str] = []
    for index, asset in enumerate(names, 1):
        if not isinstance(asset, (AssetRef, LocalAssetRef)):
            raise TypeError(f"clip_name{index} must be an AssetRef or LocalAssetRef")
        paths.append(str(asset.local_path()))
    initialize_inference_process()
    sd = importlib.import_module("dinkster_inference.sd")
    with tracked_model_loading():
        return sd.load_clip(
            ckpt_paths=paths,
            embedding_directory=[str(root) for root in mount_roots_for_kind("model/embedding")],
        )


class OrderedCLIPLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        node_type = "dinkster.models.load_clip"
        rules: list[ReplacementRule] = []
        layouts = (
            (CLIPLoader.define_schema(), "CLIPLoader", "Single", 1),
            (DualCLIPLoader.define_schema(), "DualCLIPLoader", "Dual", 2),
            (
                _schema(
                    "dinkster.models.triple_clip_loader",
                    "Load CLIP (Triple)",
                    "sd3: clip-l, clip-g, t5",
                    3,
                ),
                "TripleCLIPLoader",
                "Triple",
                3,
            ),
            (
                _schema(
                    "dinkster.models.quadruple_clip_loader",
                    "Load CLIP (Quadruple)",
                    "hidream: long clip-l, long clip-g, t5xxl, llama_8b_3.1_instruct",
                    4,
                ),
                "QuadrupleCLIPLoader",
                "Quadruple",
                4,
            ),
        )
        for old, comfy, label, count in layouts:
            names = (
                ("clip_name",)
                if count == 1
                else tuple(f"clip_name{index}" for index in range(1, count + 1))
            )
            inputs = {name: MappingSource.copy(name) for name in ("type", "device")}
            if count > 2:
                inputs = {
                    "type": MappingSource.constant("auto"),
                    "device": MappingSource.constant("default"),
                }
            case = ReplacementCase.build(
                node_type,
                inputs=inputs,
                input_families={
                    "encoders": InputFamilyMapping.from_members(
                        *(
                            InputFamilyMember.build(
                                str(index), inputs={"encoder": MappingSource.copy(name)}
                            )
                            for index, name in enumerate(names, 1)
                        )
                    )
                },
                outputs={"CLIP": "CLIP"},
            )
            for source in (old.node_type, comfy, f"{comfy}GGUF"):
                # GGUF aliases never had a device widget; preserve their default device.
                source_inputs = (*names, "type") if count <= 2 else names
                if source != f"{comfy}GGUF" and count <= 2:
                    source_inputs = (*source_inputs, "device")
                source_body = tuple(spec for spec in old.inputs if spec.id in source_inputs)
                source_case = case
                if source == f"{comfy}GGUF" and count <= 2:
                    source_case = ReplacementCase.build(
                        node_type,
                        inputs={**inputs, "device": MappingSource.constant("default")},
                        input_families=dict(case.input_families),
                        outputs={"CLIP": "CLIP"},
                    )
                rules.append(
                    ReplacementRule(
                        source,
                        migration=ReplacementMigration(source_inputs),
                        source_body=(*source_body, *old.outputs),
                        cases=(source_case,),
                        preset_name=f"Load CLIP ({label})" if source == old.node_type else "",
                        preset_category="model/loaders",
                        preset_search_terms=(
                            comfy,
                            f"{comfy}GGUF",
                            "sd3" if count == 3 else "hidream" if count == 4 else label.lower(),
                        ),
                    )
                )
        return NodeSchema(
            node_type=node_type,
            display_name="Load CLIP",
            category="model/loaders",
            description=(
                "Ordered encoders. Auto: single SD, dual SDXL, triple SD3 (clip-l, clip-g, t5), "
                "quadruple HiDream (long clip-l, long clip-g, t5, llama). "
                "Explicit type/device apply to one or two encoders; three/four use auto/default."
            ),
            body=(
                Output("CLIP", TypeExpr.concrete(CLIP_TYPE), own_row=True),
                Group(
                    "encoders",
                    value=Input(
                        "encoder",
                        TypeExpr.concrete(ASSET_TYPE),
                        label="Encoder",
                        widget=AssetWidget(kind="model/text-encoder"),
                    ),
                    keys=Numbered("", start=1),
                    grows="button",
                    min_members=1,
                    max_members=4,
                    reorderable=True,
                    add_label="Add encoder",
                    open_name=False,
                ),
                combo_input(
                    "type", tuple(dict.fromkeys(("auto", *CLIP_TYPES, *DUAL_CLIP_TYPES))), "auto"
                ),
                combo_input("device", ("default", "cpu"), "default"),
            ),
            replacements=tuple(rules),
            occupies=("gpu",),
        )

    @classmethod
    def execute(
        cls, *, encoders: Members[Item], type: str = "auto", device: str = "default"
    ) -> Mapping[str, object]:
        names = tuple(member.value for member in encoders)
        count = len(names)
        if not 1 <= count <= 4:
            raise ValueError("Load CLIP supports one to four encoders")
        if device not in ("default", "cpu"):
            raise ValueError("Load CLIP device must be default or cpu")
        if count <= 2:
            types = CLIP_TYPES if count == 1 else DUAL_CLIP_TYPES
            selected = ("stable_diffusion" if count == 1 else "sdxl") if type == "auto" else type
            if selected not in types:
                raise ValueError(f"CLIP type {selected!r} does not support {count} encoders")
            if count == 1:
                return CLIPLoader.execute(clip_name=names[0], type=selected, device=device)
            return DualCLIPLoader.execute(
                clip_name1=names[0], clip_name2=names[1], type=selected, device=device
            )
        if type != "auto" or device != "default":
            raise ValueError("Three/four encoders require auto type and default device")
        return cls.outputs(CLIP=_load_clip(names))
