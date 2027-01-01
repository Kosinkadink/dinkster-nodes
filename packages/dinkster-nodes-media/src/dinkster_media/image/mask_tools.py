"""Mask creation, adjustment, measurement and image selection."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

import numpy as np
from dinkster_api.v1 import (
    COLOR_TYPE,
    CORE_COMBO,
    CURVE_TYPE,
    REGION_TYPE,
    BooleanWidget,
    Choice,
    ColorWidget,
    ComboWidget,
    Curve,
    CurveWidget,
    CustomWidgetDescriptor,
    Editor,
    Formula,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    NumberChain,
    Numbered,
    NumberWidget,
    Option,
    Output,
    Record,
    Region,
    RegionItem,
    Regions,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    Section,
    TypeExpr,
    Use,
    coerce_points,
    materialize_image,
    needed_outputs,
)
from dinkster_pack_helpers.batch_resize import (
    batch_count_input,
    batch_resize_section,
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as BOOL
from dinkster_pack_helpers.declaration_types import FLOAT as FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as IMAGE
from dinkster_pack_helpers.declaration_types import INT as INT
from dinkster_pack_helpers.declaration_types import MASK as MASK
from dinkster_pack_helpers.declaration_types import POINTS as POINTS
from dinkster_pack_helpers.declaration_types import STRING as STRING
from PIL import Image, ImageDraw, ImageFont

from .support import media_dimensions

cv2: Any = importlib.import_module("cv2")


def number(
    name: str,
    default: float | int,
    minimum: float = 0,
    maximum: float = 16384,
    *,
    chain: NumberChain | None = None,
) -> Input:
    return Input(
        name,
        INT if isinstance(default, int) else FLOAT,
        default=default,
        widget=NumberWidget(
            min=minimum, max=maximum, step=1 if isinstance(default, int) else 0.01, chain=chain
        ),
    )


def combo(name: str, values: tuple[str, ...]) -> Input:
    return Input(
        name, TypeExpr.concrete(CORE_COMBO), default=values[0], widget=ComboWidget(options=values)
    )


def array(value: Any) -> np.ndarray:
    value = materialize_image(value)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def replacement(
    schema: NodeSchema,
    core: str,
    inputs: dict[str, MappingSource],
    output: str = "MASK",
    migration: ReplacementMigration | None = None,
    source_body: tuple[Input | Output, ...] | None = None,
    **choices: str,
) -> NodeSchema:
    rule = ReplacementRule(
        core,
        cases=(
            ReplacementCase.build(
                schema.node_type,
                inputs=inputs,
                outputs={schema.outputs[0].id: output},
                slot_variants=choices,
            ),
        ),
        migration=migration,
        source_body=source_body,
    )
    return replace(
        schema, replacements=(*schema.replacements, rule), search_terms=(*schema.search_terms, core)
    )


def grow_mask(mask: Any, grow: int, tapered: bool = True) -> Any:
    if not grow:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS if tapered else cv2.MORPH_RECT, (3, 3))
    operation = cv2.dilate if grow > 0 else cv2.erode
    return np.stack(
        [
            operation(frame, kernel, iterations=abs(grow), borderType=cv2.BORDER_REFLECT)
            for frame in mask
        ]
    )


def feather_mask(mask: Any, left: int = 0, top: int = 0, right: int = 0, bottom: int = 0) -> Any:
    result = mask.copy()
    h, w = result.shape[-2:]
    for amount, axis, reverse in (
        (left, 2, False),
        (right, 2, True),
        (top, 1, False),
        (bottom, 1, True),
    ):
        length = w if axis == 2 else h
        amount = min(amount, length)
        ramp = np.ones(length, dtype=np.float32)
        if amount:
            ramp[:amount] = np.arange(1, amount + 1) / amount
        if reverse:
            ramp = ramp[::-1]
        result *= ramp[None, None, :] if axis == 2 else ramp[None, :, None]
    return result


class AdjustMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.adjust_mask",
            display_name="Adjust Mask",
            category="image/mask",
            search_terms=("Grow Mask", "Feather Mask", "Threshold Mask"),
            body=(
                Input("mask", MASK),
                number("grow", 0, -16384),
                Input(
                    "tapered_corners",
                    BOOL,
                    label="tapered corners",
                    default=True,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                number("blur", 0.0, 0, 256),
                Input(
                    "invert",
                    BOOL,
                    default=False,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Section(
                    "feather",
                    label="Feather",
                    collapsed=True,
                    rows=tuple(number(side, 0) for side in ("left", "top", "right", "bottom")),
                ),
                Section(
                    "cleanup",
                    label="Clean up",
                    collapsed=True,
                    rows=(
                        Choice(
                            "threshold",
                            default="off",
                            options=(
                                Option("off"),
                                Option("on", rows=(number("level", 0.5, 0, 1),)),
                            ),
                        ),
                        Input(
                            "fill_holes",
                            BOOL,
                            label="fill holes",
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        number("remove_specks", 0),
                        Choice(
                            "snap",
                            label="snap to blocks",
                            default="off",
                            options=(
                                Option("off"),
                                Option("on", rows=(number("block_size", 8, 1, 512),)),
                            ),
                        ),
                    ),
                ),
                Output("mask", MASK),
            ),
        )
        # ComfyUI 9e7bef50 nodes_mask.py defines these saved widget orders.
        for core, mappings, source_body in (
            (
                "GrowMask",
                {
                    "grow": MappingSource.copy("expand"),
                    "tapered_corners": MappingSource.copy("tapered_corners"),
                },
                (
                    Input("mask", MASK),
                    number("expand", 0, -16384),
                    Input("tapered_corners", BOOL, default=True),
                    Output("MASK", MASK),
                ),
            ),
            (
                "FeatherMask",
                {key: MappingSource.copy(key) for key in ("left", "top", "right", "bottom")},
                (
                    Input("mask", MASK),
                    *(number(key, 0) for key in ("left", "top", "right", "bottom")),
                    Output("MASK", MASK),
                ),
            ),
            ("ThresholdMask", {"threshold.level": MappingSource.copy("value")}, None),
        ):
            schema = replacement(
                schema,
                core,
                {"mask": MappingSource.copy("mask"), **mappings},
                source_body=source_body,
                snap="off",
                threshold="on" if core == "ThresholdMask" else "off",
            )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "RoundMask",
                    migration=ReplacementMigration(("mask",)),
                    source_body=(Input("mask", MASK), Output("MASK", MASK)),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"threshold": "on", "snap": "off"},
                            inputs={
                                "mask": MappingSource.copy("mask"),
                                "threshold.level": MappingSource.constant(0.5),
                            },
                            outputs={"mask": "MASK"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "BlockifyMask",
                    migration=ReplacementMigration(("masks", "block_size", "device")),
                    source_body=(
                        Input("masks", MASK),
                        number("block_size", 32, 8, 512),
                        combo("device", ("cpu", "gpu")),
                        Output("mask", MASK),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            nodes={"binary": ReplacementNode(schema.node_type)},
                            slot_variants={
                                "snap": "on",
                                "threshold": "off",
                                "binary:snap": "off",
                                "binary:threshold": "on",
                            },
                            inputs={
                                "mask": MappingSource.copy("masks"),
                                "snap.block_size": MappingSource.copy("block_size"),
                                "binary:threshold.level": MappingSource.constant(0.0),
                            },
                            links=(ReplacementLink("mask", "binary:mask"),),
                            outputs={"binary:mask": "mask"},
                            discard_inputs=("device",),
                            warning=(
                                "Blocks line up with the image corner, not the mask's bounding box."
                            ),
                        ),
                    ),
                ),
                ReplacementRule(
                    "GrowMaskWithBlur",
                    migration=ReplacementMigration(
                        (
                            "mask",
                            "expand",
                            "incremental_expandrate",
                            "tapered_corners",
                            "flip_input",
                            "blur_radius",
                            "lerp_alpha",
                            "decay_factor",
                            "fill_holes",
                        )
                    ),
                    source_body=(
                        Input("mask", MASK),
                        number("expand", 0, -16384),
                        number("incremental_expandrate", 0.0, 0, 100),
                        Input("tapered_corners", BOOL, default=True),
                        Input("flip_input", BOOL, default=False),
                        number("blur_radius", 0.0, 0, 100),
                        number("lerp_alpha", 1.0, 0, 1),
                        number("decay_factor", 1.0, 0, 1),
                        Input("fill_holes", BOOL, default=False, required=False),
                        Output("mask", MASK),
                        Output("mask_inverted", MASK),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                *(
                                    (
                                        ReplacementPredicate.not_(
                                            ReplacementPredicate.input_connected("fill_holes")
                                        ),
                                        ReplacementPredicate.value_equals("fill_holes", True),
                                    )
                                    if fill == "saved"
                                    else (ReplacementPredicate.input_connected("fill_holes"),)
                                    if fill == "wired"
                                    else ()
                                ),
                                *(
                                    (
                                        ReplacementPredicate.any_of(
                                            *(
                                                ReplacementPredicate.any_of(
                                                    ReplacementPredicate.input_connected(name),
                                                    ReplacementPredicate.not_(
                                                        ReplacementPredicate.value_equals(
                                                            name, default
                                                        )
                                                    ),
                                                )
                                                for name, default in (
                                                    ("incremental_expandrate", 0.0),
                                                    ("lerp_alpha", 1.0),
                                                    ("decay_factor", 1.0),
                                                )
                                            )
                                        ),
                                    )
                                    if temporal
                                    else ()
                                ),
                                *(
                                    (
                                        ReplacementPredicate.any_of(
                                            ReplacementPredicate.input_connected("flip_input"),
                                            ReplacementPredicate.value_equals("flip_input", True),
                                        ),
                                    )
                                    if flip
                                    else ()
                                ),
                            )
                            if fill != "off" or temporal or flip
                            else None,
                            nodes={
                                "inverted": ReplacementNode("dinkster.image.invert_mask"),
                                **(
                                    {"blur": ReplacementNode(schema.node_type)}
                                    if fill == "saved"
                                    else {}
                                ),
                            },
                            slot_variants={
                                "threshold": "on" if fill == "saved" else "off",
                                "snap": "off",
                                **(
                                    {"blur:threshold": "off", "blur:snap": "off"}
                                    if fill == "saved"
                                    else {}
                                ),
                            },
                            inputs={
                                "mask": MappingSource.copy("mask"),
                                "grow": MappingSource.copy("expand"),
                                "tapered_corners": MappingSource.copy("tapered_corners"),
                                "blur:blur" if fill == "saved" else "blur": MappingSource.copy(
                                    "blur_radius"
                                ),
                                "fill_holes": MappingSource.constant(True)
                                if fill == "saved"
                                else MappingSource.copy("fill_holes"),
                                **(
                                    {"threshold.level": MappingSource.constant(0.0)}
                                    if fill == "saved"
                                    else {}
                                ),
                            },
                            links=(
                                *(
                                    (ReplacementLink("mask", "blur:mask"),)
                                    if fill == "saved"
                                    else ()
                                ),
                                ReplacementLink(
                                    "blur:mask" if fill == "saved" else "mask", "inverted:mask"
                                ),
                            ),
                            outputs={
                                "blur:mask" if fill == "saved" else "mask": "mask",
                                "inverted:MASK": "mask_inverted",
                            },
                            discard_inputs=(
                                "incremental_expandrate",
                                "flip_input",
                                "lerp_alpha",
                                "decay_factor",
                            ),
                            warning_inputs=(
                                *(
                                    ("incremental_expandrate", "lerp_alpha", "decay_factor")
                                    if temporal
                                    else ()
                                ),
                                *(("flip_input",) if flip else ()),
                            ),
                            warning=" ".join(
                                text
                                for show, text in (
                                    (
                                        temporal,
                                        "Per-frame growth, blending and decay are not preserved.",
                                    ),
                                    (flip, "Inverting the input before growing is not preserved."),
                                    (
                                        fill == "wired",
                                        "When fill holes is wired on, grey pixels stay grey "
                                        "instead of becoming white.",
                                    ),
                                )
                                if show
                            ),
                        )
                        for fill in ("saved", "wired", "off")
                        for temporal, flip in (
                            (True, True),
                            (True, False),
                            (False, True),
                            (False, False),
                        )
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        mask: Any,
        grow: int = 0,
        blur: float = 0,
        invert: bool = False,
        left: int = 0,
        top: int = 0,
        right: int = 0,
        bottom: int = 0,
        threshold: Record | None = None,
        fill_holes: bool = False,
        remove_specks: int = 0,
        tapered_corners: bool = True,
        snap: Record | None = None,
    ) -> Mapping[str, object]:
        result: Any = grow_mask(array(mask), grow, tapered_corners)
        if blur > 0:
            result = np.stack([cv2.GaussianBlur(frame, (0, 0), blur) for frame in result])
        if invert:
            result = 1 - result
        result = feather_mask(result, left, top, right, bottom)
        if threshold is not None and threshold.key == "on":
            result = (result > float(cast(float, threshold["level"]))).astype(np.float32)
        if fill_holes or remove_specks:
            from scipy import ndimage

            for index, frame in enumerate(result):
                selected = frame > 0
                if fill_holes:
                    selected = ndimage.binary_fill_holes(selected)
                    frame[selected & (frame == 0)] = 1
                if remove_specks:
                    labels, _ = ndimage.label(selected)
                    sizes = np.bincount(labels.ravel())
                    frame[(labels > 0) & (sizes[labels] < remove_specks)] = 0
                result[index] = frame
        if snap is not None and snap.key == "on":
            size = cast(int, snap["block_size"])
            h, w = result.shape[-2:]
            for y in range(0, h, size):
                for x in range(0, w, size):
                    block = result[:, y : y + size, x : x + size]
                    block[:] = block.mean(axis=(1, 2), keepdims=True)
        return cls.outputs(mask=np.clip(result, 0, 1))


class CreateMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        # x and y say where the shape sits until points are wired to "position".
        placed = Formula("not linked(position)")
        bounds = (
            Input(
                "position",
                POINTS,
                required=False,
                tooltip="Points to follow, one for each frame: the shape's origin sits on each.",
            ),
            *(
                replace(
                    number(key, default, -16384 if key in ("x", "y") else 1),
                    **({"visible": placed} if key in ("x", "y") else {}),
                )
                for key, default in (
                    ("x", 256),
                    ("y", 256),
                    ("shape_width", 256),
                    ("shape_height", 256),
                )
            ),
            replace(
                combo("origin", ("center", "top left")),
                tooltip="Which point of the shape sits at x and y.",
            ),
        )
        ends = tuple(
            Row(rows=(number(f"{end}_x", x, -16384), number(f"{end}_y", 256, -16384)))
            for end, x in (("start", 512), ("end", 0))
        )
        # Only a known outer list supplies the frame count through levels.
        from_wires = (
            "linked(shape.points) or linked(shape.position) or "
            "(known(linked_list(level.values)) and linked_list(level.values))"
        )
        picture = Editor(
            "picture",
            CustomWidgetDescriptor(
                "SHAPE",
                {"unfolded": True},
                reads={
                    "image": "size.image",
                    "frame_width": "size.width",
                    "frame_height": "size.height",
                    "value": "shape.value",
                    "origin": "shape.origin",
                    "position": "shape.position",
                    "frames": "frames",
                    "grow": "grow_per_frame",
                    "level": "level.curve",
                    "values": "level.values",
                },
                writes={
                    **{key: f"shape.{key}" for key in ("x", "y", "shape_width", "shape_height")},
                    "points": "shape.points",
                    **{key: f"shape.{key}" for key in ("start_x", "start_y", "end_x", "end_y")},
                },
            ),
        )
        schema = NodeSchema(
            "dinkster.image.create_mask",
            display_name="Create Mask",
            category="image/mask",
            body=(
                Choice(
                    "size",
                    default="typed",
                    options=(
                        Option(
                            "typed",
                            rows=tuple(
                                number(
                                    side,
                                    512,
                                    1,
                                    chain=NumberChain(("width", "height"), "keep_ratio"),
                                )
                                for side in ("width", "height")
                            ),
                        ),
                        Option("image", rows=(Input("image", IMAGE),)),
                    ),
                ),
                picture,
                Choice(
                    "shape",
                    default="solid",
                    shared=bounds,
                    options=(
                        Option("solid", rows=(number("value", 1.0, 0, 1),)),
                        Option("rectangle", rows=tuple(Use(row.id) for row in bounds)),
                        Option("ellipse", rows=tuple(Use(row.id) for row in bounds)),
                        Option(
                            "polygon",
                            rows=(
                                Input(
                                    "points",
                                    POINTS,
                                    default=DEFAULT_POLYGON,
                                    tooltip="The corners, in order; points for each frame move it.",
                                ),
                            ),
                        ),
                        Option("gradient", rows=ends),
                        Option(
                            "text",
                            rows=(
                                Input("text", STRING, default="Mask"),
                                number("font_size", 64, 1, 1024),
                                Use("x"),
                                Use("y"),
                            ),
                        ),
                    ),
                ),
                Section(
                    "time",
                    label="Over time",
                    collapsed=True,
                    rows=(
                        replace(
                            number("frames", 1, 1, 4096), visible=Formula(f"not ({from_wires})")
                        ),
                        Input(
                            "frames_from_wires",
                            BOOL,
                            default=False,
                            hidden=True,
                            pin=False,
                            automatic=Formula(from_wires),
                        ),
                        number("grow_per_frame", 0, -16384),
                        Choice(
                            "level",
                            default="curve",
                            options=(
                                Option(
                                    "curve",
                                    rows=(
                                        Input(
                                            "curve",
                                            TypeExpr.concrete(CURVE_TYPE),
                                            default={
                                                "points": [
                                                    {"position": 0.0, "value": 1.0},
                                                    {"position": 1.0, "value": 1.0},
                                                ],
                                                "interpolation": "linear",
                                            },
                                            widget=CurveWidget(),
                                        ),
                                    ),
                                ),
                                Option(
                                    "values",
                                    rows=(
                                        Input(
                                            "values",
                                            FLOAT,
                                            accepts_list=True,
                                            required=False,
                                            pin_first=True,
                                            tooltip="Each frame's level, or one level for all.",
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                Output("mask", MASK),
            ),
        )
        schema = replacement(
            schema,
            "SolidMask",
            {
                "size.width": MappingSource.copy("width"),
                "size.height": MappingSource.copy("height"),
                "shape.value": MappingSource.copy("value"),
            },
            migration=ReplacementMigration(("value", "width", "height")),
            size="typed",
            shape="solid",
            level="curve",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "FloatToMask",
                    migration=ReplacementMigration(("input_values", "width", "height")),
                    source_body=(
                        Input(
                            "input_values", FLOAT, default=0.0, accepts_list=True, pin_first=True
                        ),
                        number("width", 100, 1),
                        number("height", 100, 1),
                        Output("MASK", MASK),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"size": "typed", "shape": "solid", "level": "values"},
                            inputs={
                                "size.width": MappingSource.copy("width"),
                                "size.height": MappingSource.copy("height"),
                                "shape.value": MappingSource.constant(1.0),
                                "level.values": MappingSource.copy("input_values"),
                            },
                            outputs={"mask": "MASK"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "CreateTextMask",
                    migration=ReplacementMigration(
                        (
                            "invert",
                            "frames",
                            "text_x",
                            "text_y",
                            "font_size",
                            "font_color",
                            "text",
                            "font",
                            "width",
                            "height",
                            "start_rotation",
                            "end_rotation",
                        )
                    ),
                    source_body=(
                        Input("invert", BOOL, default=False),
                        number("frames", 1, 1, 4096),
                        number("text_x", 0, 0, 4096),
                        number("text_y", 0, 0, 4096),
                        number("font_size", 32, 8, 4096),
                        Input("font_color", STRING, default="white"),
                        Input("text", STRING, default="HELLO!"),
                        Input("font", TypeExpr.concrete(CORE_COMBO), widget=ComboWidget()),
                        number("width", 512, 16, 4096),
                        number("height", 512, 16, 4096),
                        number("start_rotation", 0, 0, 359),
                        number("end_rotation", 0, -359, 359),
                        Output("IMAGE", IMAGE),
                        Output("MASK", MASK),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.input_connected("font_color")
                            if colour == "wired"
                            else ReplacementPredicate.not_(
                                ReplacementPredicate.value_equals("font_color", "white")
                            )
                            if colour == "saved"
                            else None,
                            nodes={
                                "adjust": ReplacementNode("dinkster.image.adjust_mask"),
                                "image": ReplacementNode("dinkster.image.mask_to_image"),
                            },
                            slot_variants={
                                "size": "typed",
                                "shape": "text",
                                "level": "curve",
                                "adjust:threshold": "off",
                                "adjust:snap": "off",
                            },
                            inputs={
                                "size.width": MappingSource.copy("width"),
                                "size.height": MappingSource.copy("height"),
                                "frames": MappingSource.copy("frames"),
                                "shape.text": MappingSource.copy("text"),
                                "shape.font_size": MappingSource.copy("font_size"),
                                "shape.x": MappingSource.copy("text_x"),
                                "shape.y": MappingSource.copy("text_y"),
                                "adjust:invert": MappingSource.copy("invert"),
                            },
                            links=(
                                ReplacementLink("mask", "adjust:mask"),
                                ReplacementLink("adjust:mask", "image:mask"),
                            ),
                            outputs={"adjust:mask": "MASK", "image:IMAGE": "IMAGE"},
                            warning=(
                                "Font and word wrap are not preserved. "
                                + (
                                    "If the wired colour is not white, colour is not preserved. "
                                    if colour == "wired"
                                    else "Colour is not preserved. "
                                    if colour == "saved"
                                    else ""
                                )
                                + (
                                    "If the start and end rotations differ, "
                                    "rotation is not preserved."
                                )
                            ),
                        )
                        for colour in ("wired", "saved", "white")
                    ),
                ),
                ReplacementRule(
                    "CreateGradientMask",
                    migration=ReplacementMigration(("invert", "frames", "width", "height")),
                    source_body=(
                        Input("invert", BOOL, default=False),
                        number("frames", 0, 0, 255),
                        number("width", 256, 16, 4096),
                        number("height", 256, 16, 4096),
                        Output("MASK", MASK),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=when,
                            nodes={
                                "adjust": ReplacementNode("dinkster.image.adjust_mask"),
                                **(
                                    {"empty": ReplacementNode("dinkster.image.pick_from_batch")}
                                    if empty
                                    else {}
                                ),
                            },
                            slot_variants={
                                "size": "typed",
                                "shape": "gradient",
                                "level": "curve",
                                "adjust:threshold": "off",
                                "adjust:snap": "off",
                                **({"empty:pick": "indexes"} if empty else {}),
                            },
                            inputs={
                                "size.width": MappingSource.copy("width"),
                                "size.height": MappingSource.copy("height"),
                                "frames": (
                                    MappingSource.constant(1)
                                    if empty
                                    else MappingSource.copy("frames")
                                ),
                                "adjust:invert": MappingSource.copy("invert"),
                                **(
                                    {
                                        "empty:pick.indexes": MappingSource.constant(""),
                                    }
                                    if empty
                                    else {}
                                ),
                            },
                            links=(
                                ReplacementLink("mask", "adjust:mask"),
                                *(
                                    (ReplacementLink("adjust:mask", "empty:batch"),)
                                    if empty
                                    else ()
                                ),
                            ),
                            outputs={"empty:batch" if empty else "adjust:mask": "MASK"},
                            warning=warning,
                        )
                        for when, empty, warning in (
                            (
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected("frames")
                                    ),
                                    ReplacementPredicate.value_equals("frames", 0),
                                ),
                                True,
                                "",
                            ),
                            (
                                ReplacementPredicate.input_connected("frames"),
                                False,
                                "The gradient and its animation are different. "
                                "A wired zero frame count gives one frame or stops the run "
                                "instead of an empty mask.",
                            ),
                            (None, False, "The gradient and its animation are different."),
                        )
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        size: Record,
        shape: Record,
        frames: int = 1,
        frames_from_wires: bool = False,
        grow_per_frame: int = 0,
        level: Record | None = None,
    ) -> Mapping[str, object]:
        dimensions = dict[str, Any](size)
        fields = dict[str, Any](shape)
        if size.key == "image":
            h, w = array(dimensions["image"]).shape[1:3]
        else:
            w, h = int(dimensions["width"]), int(dimensions["height"])
        values = _levels(level)
        counts: dict[str, int] = {}
        polygons: list[list[tuple[float, float]]] = []
        path: list[tuple[float, float] | None] = []
        if shape.key == "polygon":
            points = coerce_points(fields["points"]).scaled(w, h)
            polygons = [[(p.x, p.y) for p in frame if p.visible] for frame in points.frames]
            # Typed points are one steady polygon; wired ones give the frame count.
            if len(polygons) > 1 or frames_from_wires:
                counts["points"] = len(polygons)
        elif shape.key in ("rectangle", "ellipse") and fields.get("position") is not None:
            path = _path(coerce_points(fields["position"]).scaled(w, h))
            counts["position"] = len(path)
        if isinstance(values, list):
            counts["values"] = len(values)
        if len(set(counts.values())) > 1:
            raise ValueError(
                "the wired inputs give different numbers of frames: "
                + ", ".join(f"{name} {count}" for name, count in counts.items())
            )
        if frames_from_wires or "values" in counts:
            frames = next(iter(counts.values()), 1)
        if shape.key == "polygon":
            polygons = match_batch_counts([polygons], count=frames)[0]
        elif path:
            path = match_batch_counts([path], count=frames)[0]
        result: list[Any] = []
        for index in range(frames):
            if shape.key == "polygon":
                at: tuple[float, float] | None = None
                frame = polygons[index]
            else:
                at = path[index] if path else None
                frame = []
            mask = _shape_mask(shape.key, fields, w, h, polygon=frame, at=at)
            value = grow_mask(mask, grow_per_frame * index)[0]
            if isinstance(values, list):
                value = value * values[index % len(values)]
            elif isinstance(values, Curve):
                position = index / max(1, frames - 1)
                value = value * values.evaluate(
                    values.start * (1 - position) + values.end * position
                )
            elif values is not None:
                value = value * values
            result.append(value)
        return cls.outputs(mask=np.clip(np.stack(result), 0, 1))


DEFAULT_POLYGON = {
    "width": 512,
    "height": 512,
    "frames": [
        [
            {"x": 0.0, "y": 0.0, "visible": True},
            {"x": 256.0, "y": 0.0, "visible": True},
            {"x": 128.0, "y": 256.0, "visible": True},
        ]
    ],
}


def _levels(level: Record | None) -> Curve | float | list[float] | None:
    """The curve, the one level, or the level of each frame."""
    if level is None:
        return None
    chosen = dict[str, Any](level)
    if level.key == "curve":
        return cast(Curve | None, chosen.get("curve"))
    supplied = chosen.get("values")
    if isinstance(supplied, (list, tuple)):
        return [float(item) for item in cast("list[Any]", supplied)]
    return None if supplied is None else float(supplied)


def _path(points: Any) -> list[tuple[float, float] | None]:
    """One position for each frame: each frame's first visible point, or, for
    a single frame, each of its points in turn. A frame with none is empty."""
    if len(points.frames) == 1:
        return [(p.x, p.y) if p.visible else None for p in points.frames[0]] or [None]
    return [next(((p.x, p.y) for p in frame if p.visible), None) for frame in points.frames]


def _shape_mask(
    key: str,
    fields: Mapping[str, Any],
    w: int,
    h: int,
    *,
    polygon: list[tuple[float, float]],
    at: tuple[float, float] | None,
) -> np.ndarray:
    canvas = Image.new("F", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    if key == "solid":
        draw.rectangle((0, 0, w, h), fill=float(fields["value"]))
    elif key in ("rectangle", "ellipse"):
        width, height = int(fields["shape_width"]), int(fields["shape_height"])
        if at is None and fields.get("position") is not None:
            return np.zeros((1, h, w), dtype=np.float32)
        x, y = (round(at[0]), round(at[1])) if at else (int(fields["x"]), int(fields["y"]))
        if fields.get("origin", "center") == "center":
            x, y = x - width // 2, y - height // 2
        box = (x, y, x + width - 1, y + height - 1)
        (draw.rectangle if key == "rectangle" else draw.ellipse)(box, fill=1)
    elif key == "polygon":
        # A frame with fewer than three visible points has no area.
        if len(polygon) >= 3:
            draw.polygon(polygon, fill=1)
    elif key == "text":
        draw.text(
            (int(fields["x"]), int(fields["y"])),
            str(fields["text"]),
            fill=1,
            font=ImageFont.load_default(int(fields["font_size"])),
        )
    elif key == "gradient":
        # Full at the start, empty at the end, held beyond either end.
        start = np.array([float(fields["start_x"]), float(fields["start_y"])])
        step = np.array([float(fields["end_x"]), float(fields["end_y"])]) - start
        y, x = np.mgrid[:h, :w]
        along = (x - start[0]) * step[0] + (y - start[1]) * step[1]
        span = float(step @ step)
        canvas = Image.fromarray(
            (1 - np.clip(along / span, 0, 1) if span else np.ones((h, w))).astype("f")
        )
    return np.asarray(canvas, dtype=np.float32)[None]


class MaskFromImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.mask_from_image",
            display_name="Mask from Image",
            category="image/mask",
            body=(
                Input("image", IMAGE),
                Choice(
                    "source",
                    label="from",
                    default="channel",
                    options=(
                        Option(
                            "channel", rows=(combo("channel", ("red", "green", "blue", "alpha")),)
                        ),
                        Option("brightness"),
                        Option(
                            "color",
                            rows=(
                                Input(
                                    "color",
                                    TypeExpr.concrete(COLOR_TYPE),
                                    default="#000000",
                                    widget=ColorWidget(),
                                ),
                                number("tolerance", 0.0, 0, 1),
                            ),
                        ),
                        Option(
                            "hue range",
                            rows=(number("start", 0.0, 0, 360), number("end", 360.0, 0, 360)),
                        ),
                        Option("difference", rows=(Input("second", IMAGE),)),
                    ),
                ),
                replace(
                    batch_resize_section(counts=True, input_labels=("image", "second")),
                    label="Details",
                    visible=Formula("source == 'difference'"),
                ),
                Output("mask", MASK),
            ),
        )
        schema = replacement(
            schema,
            "ImageToMask",
            {"image": MappingSource.copy("image"), "source.channel": MappingSource.copy("channel")},
            migration=ReplacementMigration(("image", "channel")),
            source="channel",
            if_sizes_differ="resize to the first",
        )
        return replacement(
            schema,
            "ImageColorToMask",
            {"image": MappingSource.copy("image"), "source.color": MappingSource.copy("color")},
            migration=ReplacementMigration(("image", "color")),
            source="color",
            if_sizes_differ="resize to the first",
        )

    @classmethod
    def execute(
        cls,
        *,
        image: Any,
        source: Record,
        if_sizes_differ: Record | None = None,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        selected = source
        fields = dict[str, Any](source)
        pixels: np.ndarray = match_image_channels(
            [array(image)], kind="alpha", node="Mask from Image"
        )[0]
        rgb = pixels[..., :3]
        if selected.key == "channel":
            channel = ("red", "green", "blue", "alpha").index(str(selected["channel"]))
            mask = pixels[..., channel]
        elif selected.key == "brightness":
            mask = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        elif selected.key == "color":
            value = fields["color"]
            color = int(value.lstrip("#"), 16) if isinstance(value, str) else int(value)
            target = np.array([(color >> shift) & 255 for shift in (16, 8, 0)])
            distance = np.max(np.abs(np.rint(np.clip(rgb, 0, 1) * 255) - target), axis=-1)
            mask = (distance <= float(fields["tolerance"]) * 255).astype(np.float32)
        elif selected.key == "hue range":
            hue = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)[..., 0] for frame in rgb])
            start, end = float(fields["start"]), float(fields["end"])
            mask = (
                (hue >= start) & (hue <= end) if start <= end else (hue >= start) | (hue <= end)
            ).astype(np.float32)
        elif selected.key == "difference":
            torch = importlib.import_module("torch")
            paired = match_media_sizes(
                match_image_channels(
                    [torch.as_tensor(rgb), torch.as_tensor(array(selected["second"]))],
                    kind="color",
                    node="Mask from Image",
                ),
                if_sizes_differ,
            )
            first, second = match_batch_counts(paired, if_counts_differ, count=len(rgb))
            mask = (first - second).abs().mean(dim=-1).numpy()
        else:
            raise ValueError("unknown mask source")
        return cls.outputs(mask=np.clip(mask, 0, 1).astype(np.float32))


class CombineMasks(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.combine_masks",
            display_name="Combine Masks",
            category="image/mask",
            body=(
                Output("mask", MASK, own_row=True),
                Group(
                    "masks",
                    value=Input("mask", MASK),
                    keys=Numbered("mask", start=0),
                    min_members=2,
                    optional_after_minimum=True,
                ),
                combo("operation", ("add", "subtract", "intersect", "difference")),
                Section(
                    "placement",
                    label="Placement",
                    collapsed=True,
                    rows=(number("x", 0, -16384), number("y", 0, -16384), batch_count_input()),
                ),
            ),
        )
        cases: list[ReplacementCase] = []
        for operation, target in (
            ("and", "intersect"),
            ("or", "add"),
            ("xor", "difference"),
            ("multiply", "intersect"),
            ("subtract", "subtract"),
            ("add", "add"),
        ):
            binary = operation in ("and", "or", "xor")
            if binary:
                # Round only the overlap: the core operation preserves soft coverage outside it.
                cases.append(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.value_equals("operation", operation),
                        nodes={
                            "destination": ReplacementNode("dinkster.image.adjust_mask"),
                            "source": ReplacementNode("dinkster.image.adjust_mask"),
                            "x": ReplacementNode("dinkster.utilities.primitive_int"),
                            "y": ReplacementNode("dinkster.utilities.primitive_int"),
                            "first": ReplacementNode("dinkster.image.adjust_mask"),
                            "second": ReplacementNode("dinkster.image.adjust_mask"),
                            "size": ReplacementNode("dinkster.image.mask_info"),
                            "ones": ReplacementNode("dinkster.image.create_mask"),
                            "binary": ReplacementNode(schema.node_type),
                            "destination_size": ReplacementNode("dinkster.image.mask_info"),
                            "zeros": ReplacementNode("dinkster.image.create_mask"),
                            "overlap": ReplacementNode(schema.node_type),
                            "isolate": ReplacementNode(schema.node_type),
                            "clear": ReplacementNode(schema.node_type),
                        },
                        slot_variants={
                            "destination:threshold": "off",
                            "destination:snap": "off",
                            "source:threshold": "off",
                            "source:snap": "off",
                            "first:threshold": "on",
                            "first:snap": "off",
                            "second:threshold": "on",
                            "second:snap": "off",
                            "ones:size": "typed",
                            "ones:shape": "solid",
                            "ones:level": "curve",
                            "zeros:size": "typed",
                            "zeros:shape": "solid",
                            "zeros:level": "curve",
                        },
                        inputs={
                            "operation": MappingSource.constant("add"),
                            "binary:operation": MappingSource.constant(target),
                            "clear:operation": MappingSource.constant("subtract"),
                            "destination:mask": MappingSource.copy("destination"),
                            "source:mask": MappingSource.copy("source"),
                            "x:value": MappingSource.copy("x"),
                            "y:value": MappingSource.copy("y"),
                            "first:threshold.level": MappingSource.constant(0.5),
                            "second:threshold.level": MappingSource.constant(0.5),
                            "ones:shape.value": MappingSource.constant(1.0),
                            "zeros:shape.value": MappingSource.constant(0.0),
                            "overlap:operation": MappingSource.constant("add"),
                            "isolate:operation": MappingSource.constant("intersect"),
                        },
                        input_families={
                            f"{prefix}masks": InputFamilyMapping.from_members(
                                *(
                                    InputFamilyMember.build(
                                        f"mask{i}",
                                        inputs={},
                                    )
                                    for i in range(2)
                                )
                            )
                            for prefix in ("", "binary:", "clear:", "overlap:", "isolate:")
                        },
                        links=(
                            ReplacementLink("destination:mask", "first:mask"),
                            ReplacementLink("destination:mask", "clear:masks.mask0"),
                            ReplacementLink("destination:mask", "destination_size:mask"),
                            ReplacementLink("source:mask", "second:mask"),
                            ReplacementLink("source:mask", "size:mask"),
                            *(
                                ReplacementLink(f"{axis}:INT", f"{prefix}{axis}")
                                for prefix in ("binary:", "clear:", "overlap:")
                                for axis in ("x", "y")
                            ),
                            ReplacementLink("size:width", "ones:size.width"),
                            ReplacementLink("size:height", "ones:size.height"),
                            ReplacementLink("destination_size:width", "zeros:size.width"),
                            ReplacementLink("destination_size:height", "zeros:size.height"),
                            ReplacementLink("zeros:mask", "overlap:masks.mask0"),
                            ReplacementLink("ones:mask", "overlap:masks.mask1"),
                            ReplacementLink("first:mask", "binary:masks.mask0"),
                            ReplacementLink("second:mask", "binary:masks.mask1"),
                            ReplacementLink("binary:mask", "isolate:masks.mask0"),
                            ReplacementLink("overlap:mask", "isolate:masks.mask1"),
                            ReplacementLink("ones:mask", "clear:masks.mask1"),
                            ReplacementLink("clear:mask", "masks.mask0"),
                            ReplacementLink("isolate:mask", "masks.mask1"),
                        ),
                        outputs={"mask": "MASK"},
                    )
                )
                continue
            cases.append(
                ReplacementCase.build(
                    schema.node_type,
                    when=None
                    if operation == "add"
                    else ReplacementPredicate.value_equals("operation", operation),
                    inputs={
                        "operation": MappingSource.constant(target),
                        "x": MappingSource.copy("x"),
                        "y": MappingSource.copy("y"),
                    },
                    input_families={
                        "masks": InputFamilyMapping.from_members(
                            InputFamilyMember.build(
                                "mask0",
                                inputs={"mask": MappingSource.copy("destination")},
                            ),
                            InputFamilyMember.build(
                                "mask1",
                                inputs={"mask": MappingSource.copy("source")},
                            ),
                        )
                    },
                    outputs={"mask": "MASK"},
                )
            )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    "MaskComposite",
                    cases=tuple(cases),
                    source_body=(
                        Input("destination", MASK),
                        Input("source", MASK),
                        number("x", 0),
                        number("y", 0),
                        combo("operation", ("multiply", "add", "subtract", "and", "or", "xor")),
                        Output("MASK", MASK),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        masks: Members[Item],
        operation: str = "add",
        x: int = 0,
        y: int = 0,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        values = match_batch_counts([array(item.value) for item in masks], if_counts_differ)
        result = values[0].copy()
        for value in values[1:]:
            left, top = max(0, x), max(0, y)
            right, bottom = (
                min(result.shape[2], x + value.shape[2]),
                min(result.shape[1], y + value.shape[1]),
            )
            if right <= left or bottom <= top:
                continue
            destination = result[:, top:bottom, left:right]
            value = value[:, top - y : bottom - y, left - x : right - x]
            if operation == "add":
                combined = destination + value
            elif operation == "subtract":
                combined = destination - value
            elif operation == "intersect":
                combined = destination * value
            elif operation == "difference":
                combined = np.abs(destination - value)
            else:
                raise ValueError("unknown mask operation")
            result[:, top:bottom, left:right] = np.clip(combined, 0, 1)
        return cls.outputs(mask=result)


class MaskInfo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "dinkster.image.mask_info",
            display_name="Mask Info",
            category="image/mask",
            body=(
                Input("mask", MASK),
                Output("area", TypeExpr.list_of(INT)),
                Output("region", TypeExpr.concrete(REGION_TYPE), label="regions"),
                Output("empty", TypeExpr.list_of(BOOL)),
                Output("width", INT),
                Output("height", INT),
                Output("count", INT),
                Output("average", TypeExpr.list_of(FLOAT)),
            ),
        )

    @classmethod
    def execute(cls, *, mask: Any) -> Mapping[str, object]:
        needed = needed_outputs()
        selected = (
            {"area", "region", "empty", "width", "height", "count", "average"}
            if needed is None
            else needed
        )
        count, height, width, _ = media_dimensions(mask, is_mask=True)
        result: dict[str, object] = {
            name: value
            for name, value in (("width", width), ("height", height), ("count", count))
            if name in selected
        }
        if selected & {"area", "region", "empty", "average"}:
            masks = array(mask)
            boxes: list[tuple[RegionItem, ...]] = []
            areas: list[int] = []
            empty: list[bool] = []
            averages: list[float] = []
            for frame in masks:
                if "average" in selected:
                    averages.append(float(frame.mean()))
                if "region" in selected:
                    y, x = np.nonzero(frame > 0)
                    area = int(len(x))
                    box = (
                        Region(
                            x=int(x.min()),
                            y=int(y.min()),
                            width=int(x.max() - x.min() + 1),
                            height=int(y.max() - y.min() + 1),
                        )
                        if area
                        else Region(x=0, y=0, width=0, height=0)
                    )
                    boxes.append((RegionItem(box, mask=frame),))
                elif selected & {"area", "empty"}:
                    area = int(np.count_nonzero(frame > 0))
                else:
                    continue
                areas.append(area)
                empty.append(area == 0)
            if "area" in selected:
                result["area"] = areas
            if "empty" in selected:
                result["empty"] = empty
            if "average" in selected:
                result["average"] = averages
            if "region" in selected:
                result["region"] = Regions(tuple(boxes), (height, width))
        return cls.outputs(**result)


NODES = (AdjustMask, CreateMask, MaskFromImage, CombineMasks, MaskInfo)
