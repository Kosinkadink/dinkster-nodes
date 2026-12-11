"""The Preview node: draws whatever is plugged into it."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    ABSENT,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    Formula,
    Input,
    MappingSource,
    MirrorBinding,
    Node,
    NodeSchema,
    Output,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    State,
    TypeExpr,
    Value,
    materialize_image,
)

_DRAWN_ON_A_PICTURE = (MASK_TYPE, "REGION", "POINTS")
_TINT_STRENGTH = 0.5


def _tint(mask: Any, background: Any) -> Any:
    """The mask as a red tint at half strength over the picture, one mask per
    picture or one mask for all, scaled to the picture's size."""
    torch = importlib.import_module("torch")
    pictures = materialize_image(background)[..., :3].float()
    masks = materialize_image(mask).float()
    if masks.shape[0] not in (1, pictures.shape[0]):
        raise ValueError("The mask must have one frame or one for each picture.")
    height, width = pictures.shape[1:3]
    if masks.shape[1:3] != (height, width):
        masks = torch.nn.functional.interpolate(
            masks.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(1)
    alpha = masks.clamp(0, 1).unsqueeze(-1).expand(pictures.shape[0], -1, -1, 1) * _TINT_STRENGTH
    red = torch.tensor([1.0, 0.0, 0.0], dtype=pictures.dtype, device=pictures.device)
    return pictures * (1 - alpha) + red * alpha


def _imports() -> tuple[ReplacementRule, ...]:
    """ComfyUI's preview nodes open as Preview. A wire from their pass-through
    output leaves Preview's "output"; Preview Any's text output becomes a
    Convert to Text node wired from Preview's "output". Source outputs are
    named as ComfyUI saves them: a display name, else the kind."""
    node = "dinkster.utilities.preview"

    def case(source: str, *, output: str | None = None) -> ReplacementCase:
        return ReplacementCase.build(
            node,
            inputs={"input": MappingSource.copy(source)},
            outputs={} if output is None else {"output": output},
        )

    return (
        ReplacementRule("PreviewImage", cases=(case("images", output="images"),)),
        ReplacementRule("MaskPreview", cases=(case("mask", output="mask"),)),
        ReplacementRule("PreviewAudio", cases=(case("audio", output="audio"),)),
        ReplacementRule(
            "FastPreview",
            migration=ReplacementMigration(("image", "format", "max_size")),
            source_body=(
                Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                Input("format", TypeExpr.concrete(CORE_COMBO), default="JPEG"),
                Input("max_size", TypeExpr.concrete(CORE_INT), default=768),
            ),
            cases=(case("image"),),
        ),
        ReplacementRule(
            "FastPreviewBatch",
            migration=ReplacementMigration(("input", "max_thumb_size", "crf", "max_grid_frames")),
            source_body=(
                Input("input", TypeExpr.variable("input")),
                Input("max_thumb_size", TypeExpr.concrete(CORE_INT), default=512),
                Input("crf", TypeExpr.concrete(CORE_INT), default=25),
                Input("max_grid_frames", TypeExpr.concrete(CORE_INT), default=1024),
            ),
            cases=(
                ReplacementCase.build(
                    node,
                    inputs={"input": MappingSource.copy("input")},
                    warning="The preview's frame-rate setting stays at its default.",
                ),
            ),
        ),
        ReplacementRule(
            "PreviewImageOrMask",
            migration=ReplacementMigration(("input",)),
            source_body=(Input("input", TypeExpr.variable("input")),),
            cases=(case("input"),),
        ),
        ReplacementRule(
            "ImageAndMaskPreview",
            migration=ReplacementMigration(("mask_opacity", "mask_color", "pass_through")),
            source_body=(
                Input("mask_opacity", TypeExpr.concrete(CORE_FLOAT), default=1.0),
                Input("mask_color", TypeExpr.concrete(CORE_STRING), default="255, 255, 255"),
                Input("pass_through", TypeExpr.concrete(CORE_BOOLEAN), default=False),
                Input("image", TypeExpr.concrete(IMAGE_TYPE), required=False),
                Input("mask", TypeExpr.concrete(MASK_TYPE), required=False),
                Output("composite", TypeExpr.concrete(IMAGE_TYPE)),
            ),
            cases=tuple(
                ReplacementCase.build(
                    node,
                    when=(
                        ReplacementPredicate.all_of(
                            *predicates,
                            ReplacementPredicate.output_connected("composite"),
                        )
                        if composite_wired
                        else ReplacementPredicate.all_of(*predicates)
                        if predicates
                        else None
                    ),
                    inputs=inputs,
                    warning=" ".join(
                        sentence
                        for sentence in (
                            "The combined image output is not kept." if composite_wired else "",
                            overlay_warning,
                        )
                        if sentence
                    ),
                )
                for inputs, predicates, overlay_warning in (
                    (
                        {
                            "input": MappingSource.copy("mask"),
                            "background": MappingSource.copy("image"),
                        },
                        (
                            ReplacementPredicate.input_connected("image"),
                            ReplacementPredicate.input_connected("mask"),
                        ),
                        "The mask uses a fixed overlay look.",
                    ),
                    (
                        {"input": MappingSource.copy("mask")},
                        (ReplacementPredicate.input_connected("mask"),),
                        "",
                    ),
                    ({"input": MappingSource.copy("image")}, (), ""),
                )
                for composite_wired in (True, False)
            ),
        ),
        ReplacementRule(
            "PreviewAny",
            cases=(
                ReplacementCase.build(
                    node,
                    nodes={"text": ReplacementNode("dinkster.text.convert_to_text")},
                    inputs={"input": MappingSource.copy("source")},
                    links=(ReplacementLink("output", "text:value"),),
                    outputs={"text:text": "STRING"},
                ),
            ),
        ),
    )


class Preview(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        shown = TypeExpr.variable("shown")
        return NodeSchema(
            node_type="dinkster.utilities.preview",
            display_name="Preview",
            category="utilities",
            description="Shows whatever is plugged in, drawn as what it is.",
            mirror_bindings={
                "held": MirrorBinding("input"),
                "held_list": MirrorBinding("input", shape="list"),
            },
            body=(
                Input("input", shown),
                Input(
                    "background",
                    TypeExpr.concrete(IMAGE_TYPE),
                    required=False,
                    visible=Formula(
                        " or ".join(
                            f"linked_type(input) == '{kind}'" for kind in _DRAWN_ON_A_PICTURE
                        )
                    ),
                ),
                # The rate a batch of pictures plays at in the preview: saved
                # with the node, never received by the run.
                State("frame_rate", TypeExpr.concrete(CORE_FLOAT), default=24.0, part_of_run=False),
                Output(
                    "drawn",
                    TypeExpr.concrete(IMAGE_TYPE),
                    preview=True,
                    visible=False,
                    optional=True,
                ),
                Output(
                    "output",
                    shown,
                    preview=True,
                    mirror=Formula("held if known(held) else held_list"),
                ),
            ),
            output_node=True,
            input_values=True,
            search_terms=(
                "preview",
                "preview image",
                "preview mask",
                "preview audio",
                "preview video",
                "preview as text",
                "preview any",
                "show",
                "view",
                "display",
                "inspect",
                "debug",
                "PreviewImage",
                "MaskPreview",
                "PreviewAudio",
                "PreviewAny",
            ),
            replacements=_imports(),
        )

    @classmethod
    def execute(cls, *, input_values: Mapping[str, Value]) -> Mapping[str, object]:
        value = input_values["input"]
        background = input_values.get("background")
        drawn: object = ABSENT
        if background is not None and value.type_id == MASK_TYPE:
            drawn = _tint(value.resolve(), background.resolve())
        elif background is not None and value.type_id in _DRAWN_ON_A_PICTURE:
            # The editor draws regions and points over the picture itself.
            drawn = background.resolve()
        return cls.outputs(drawn=drawn, output=value)
