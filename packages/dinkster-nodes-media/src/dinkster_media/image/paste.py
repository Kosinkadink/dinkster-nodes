"""Image placement using the shared layer blend modes and bounding boxes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

import numpy as np
from dinkster_api.v1 import (
    CORE_STRING,
    REGION_TYPE,
    BooleanWidget,
    Choice,
    Formula,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    Option,
    Output,
    Record,
    Regions,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    StringWidget,
    TypeExpr,
    ValueTransform,
    blend,
)
from dinkster_pack_helpers.batch_resize import (
    ANTIALIAS_HELP,
    RESIZE_METHODS,
    batch_count_input,
    composite_output_channels,
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as BOOL

from .mask_tools import IMAGE, MASK, array, combo, feather_mask, number, replacement
from .ported.image_layers import _BLEND_MODES  # pyright: ignore[reportPrivateUsage]

cv2: Any = importlib.import_module("cv2")


def place(
    destination: Any,
    source: Any,
    x: int,
    y: int,
    mask: Any = None,
    opacity: float = 1,
    mode: str = "normal",
    preserve_transparency: bool = False,
) -> Any:
    """Clip source coordinates before blending, including negative placements."""
    result = destination.copy()
    h, w = source.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(result.shape[1], x + w), min(result.shape[0], y + h)
    if right <= left or bottom <= top:
        return result
    sx, sy = left - x, top - y
    src = source[sy : sy + bottom - top, sx : sx + right - left]
    dst = result[top:bottom, left:right]
    if preserve_transparency:
        weight = (
            opacity
            if mask is None
            else opacity * mask[sy : sy + bottom - top, sx : sx + right - left, None]
        )
        dst[...] = dst * (1 - weight) + src * weight
        return np.clip(result, 0, 1)
    alpha = src[..., 3:4] if src.shape[-1] == 4 else np.ones((*src.shape[:2], 1), dtype="f")
    alpha = alpha * opacity
    if mask is not None:
        alpha = alpha * mask[sy : sy + bottom - top, sx : sx + right - left, None]
    base_alpha = dst[..., 3:4] if dst.shape[-1] == 4 else np.ones_like(alpha)
    output_alpha = alpha + base_alpha * (1 - alpha)
    blended = blend(dst[..., :3], src[..., :3], mode.replace("-", "_"), seed=0)
    premultiplied = (
        (1 - alpha) * base_alpha * dst[..., :3]
        + (1 - base_alpha) * alpha * src[..., :3]
        + base_alpha * alpha * blended
    )
    dst[..., :3] = np.divide(
        premultiplied, output_alpha, out=np.zeros_like(premultiplied), where=output_alpha > 0
    )
    if dst.shape[-1] == 4:
        dst[..., 3:4] = output_alpha
    return np.clip(result, 0, 1)


class PasteBack(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.paste_back",
            version=2,
            display_name="Paste Back",
            category="image/compositing",
            search_terms=("box", "bbox", "bounding box", "detection", "region", "segs"),
            body=(
                Input("original", IMAGE),
                Input("crop", IMAGE),
                Input("region", TypeExpr.concrete(REGION_TYPE), label="regions"),
                Input("mask", MASK, required=False),
                number("feather", 0),
                Section(
                    "details",
                    label="Details",
                    collapsed=True,
                    rows=(
                        replace(
                            combo("method", (*RESIZE_METHODS, "lanczos (full precision)")),
                            default="bilinear",
                        ),
                        Input(
                            "antialias",
                            BOOL,
                            default=True,
                            tooltip=ANTIALIAS_HELP,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                            disabled=Formula("method not in ['bilinear', 'bicubic']"),
                        ),
                        replace(
                            combo("mask_method", ("bilinear", "same as the piece")),
                            label="mask method",
                            visible=Formula("linked(mask)"),
                        ),
                        replace(
                            combo("see_through_parts", ("show the original", "stay see-through")),
                            label="see-through parts",
                        ),
                        batch_count_input(),
                    ),
                ),
                Output("image", IMAGE),
            ),
        )
        blend_changed = ReplacementPredicate.any_of(
            ReplacementPredicate.input_connected("border_blending"),
            ReplacementPredicate.not_(ReplacementPredicate.value_equals("border_blending", 0)),
        )
        scale_changed = ReplacementPredicate.any_of(
            ReplacementPredicate.input_connected("crop_rescale"),
            ReplacementPredicate.not_(ReplacementPredicate.value_equals("crop_rescale", 1)),
        )
        edges_changed = ReplacementPredicate.all_of(
            blend_changed,
            ReplacementPredicate.any_of(
                *(
                    predicate
                    for name in ("border_top", "border_bottom", "border_left", "border_right")
                    for predicate in (
                        ReplacementPredicate.input_connected(name),
                        ReplacementPredicate.value_equals(name, False),
                    )
                )
            ),
        )
        saved_inputs = tuple(
            row.id for row in schema.inputs if row.id not in {"antialias", "mask_method"}
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    schema.node_type,
                    migration=ReplacementMigration(saved_inputs),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.not_(
                                ReplacementPredicate.any_of(
                                    ReplacementPredicate.value_present("antialias"),
                                    ReplacementPredicate.input_connected("antialias"),
                                    ReplacementPredicate.input_controlled("antialias"),
                                )
                            ),
                            inputs={
                                **{name: MappingSource.copy(name) for name in saved_inputs},
                                "antialias": MappingSource.constant(False),
                            },
                            outputs={"image": "image"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "ImageUncropByMask",
                    migration=ReplacementMigration(("destination", "source", "mask", "bbox")),
                    source_body=(
                        Input("destination", IMAGE),
                        Input("source", IMAGE),
                        Input("mask", MASK),
                        Input("bbox", TypeExpr.concrete(REGION_TYPE)),
                        Output("image", IMAGE),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={
                                "original": MappingSource.copy("destination"),
                                "crop": MappingSource.copy("source"),
                                "mask": MappingSource.copy("mask"),
                                "region": MappingSource.copy("bbox"),
                                "method": MappingSource.constant("lanczos"),
                                "antialias": MappingSource.constant(False),
                                "mask_method": MappingSource.constant("bilinear"),
                                "see_through_parts": MappingSource.constant("stay see-through"),
                            },
                            outputs={"image": "image"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "BatchUncrop",
                    migration=ReplacementMigration(
                        (
                            "original_images",
                            "cropped_images",
                            "bboxes",
                            "border_blending",
                            "crop_rescale",
                            "border_top",
                            "border_bottom",
                            "border_left",
                            "border_right",
                        )
                    ),
                    source_body=(
                        Input("original_images", IMAGE),
                        Input("cropped_images", IMAGE),
                        Input("bboxes", TypeExpr.concrete(REGION_TYPE)),
                        number("border_blending", 0.25, 0, 1),
                        number("crop_rescale", 1.0, 0, 10),
                        *(
                            Input(name, BOOL, default=True)
                            for name in (
                                "border_top",
                                "border_bottom",
                                "border_left",
                                "border_right",
                            )
                        ),
                        Output("IMAGE", IMAGE),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=(
                                ReplacementPredicate.all_of(
                                    *(
                                        predicate
                                        for changed, predicate in (
                                            (blend_loss, blend_changed),
                                            (scale_loss, scale_changed),
                                            (edges_loss, edges_changed),
                                        )
                                        if changed
                                    )
                                )
                                if blend_loss or scale_loss or edges_loss
                                else None
                            ),
                            inputs={
                                "original": MappingSource.copy("original_images"),
                                "crop": MappingSource.copy("cropped_images"),
                                "region": MappingSource.copy("bboxes"),
                                "method": MappingSource.constant("bicubic"),
                                "antialias": MappingSource.constant(True),
                            },
                            outputs={"image": "IMAGE"},
                            warning=" ".join(
                                sentence
                                for changed, sentence in (
                                    (blend_loss, "Edge blending is not kept."),
                                    (scale_loss, "The crop is not rescaled."),
                                    (edges_loss, "The edge switches are not kept."),
                                )
                                if changed
                            ),
                        )
                        for blend_loss in (True, False)
                        for scale_loss in (True, False)
                        for edges_loss in ((True, False) if blend_loss else (False,))
                    ),
                ),
                ReplacementRule(
                    "BatchUncropAdvanced",
                    migration=ReplacementMigration(
                        (
                            "original_images",
                            "cropped_images",
                            "cropped_masks",
                            "combined_crop_mask",
                            "bboxes",
                            "border_blending",
                            "crop_rescale",
                            "use_combined_mask",
                            "use_square_mask",
                            "combined_bounding_box",
                        )
                    ),
                    source_body=(
                        Input("original_images", IMAGE),
                        Input("cropped_images", IMAGE),
                        Input("cropped_masks", MASK),
                        Input("combined_crop_mask", MASK),
                        Input("bboxes", TypeExpr.concrete(REGION_TYPE)),
                        number("border_blending", 0.25, 0, 1),
                        number("crop_rescale", 1.0, 0, 10),
                        Input("use_combined_mask", BOOL, default=False),
                        Input("use_square_mask", BOOL, default=True),
                        Input(
                            "combined_bounding_box", TypeExpr.concrete(REGION_TYPE), required=False
                        ),
                        Output("IMAGE", IMAGE),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.any_of(
                                        ReplacementPredicate.input_connected("use_square_mask"),
                                        ReplacementPredicate.input_controlled("use_square_mask"),
                                        ReplacementPredicate.input_connected("use_combined_mask"),
                                        ReplacementPredicate.input_controlled("use_combined_mask"),
                                    )
                                ),
                                ReplacementPredicate.value_equals("use_combined_mask", False),
                                ReplacementPredicate.value_equals("use_square_mask", not use_mask),
                                *(
                                    predicate
                                    for changed, predicate in (
                                        (blend_loss, blend_changed),
                                        (scale_loss, scale_changed),
                                    )
                                    if changed
                                ),
                            ),
                            inputs={
                                "original": MappingSource.copy("original_images"),
                                "crop": MappingSource.copy("cropped_images"),
                                "region": MappingSource.copy("bboxes"),
                                **(
                                    {"mask": MappingSource.copy("cropped_masks")}
                                    if use_mask
                                    else {}
                                ),
                                "method": MappingSource.constant("bicubic"),
                                "antialias": MappingSource.constant(True),
                                "mask_method": MappingSource.constant("same as the piece"),
                            },
                            outputs={"image": "IMAGE"},
                            discard_inputs=(
                                "combined_crop_mask",
                                "combined_bounding_box",
                                *(("cropped_masks",) if not use_mask else ()),
                            ),
                            warning=" ".join(
                                sentence
                                for changed, sentence in (
                                    (blend_loss, "Edge blending is not kept."),
                                    (scale_loss, "The crop is not rescaled."),
                                )
                                if changed
                            ),
                        )
                        for blend_loss in (True, False)
                        for scale_loss in (True, False)
                        for use_mask in (True, False)
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        original: Any,
        crop: Any,
        region: Regions,
        mask: Any = None,
        feather: int = 0,
        method: str = "bilinear",
        antialias: bool = True,
        mask_method: str = "bilinear",
        see_through_parts: str = "show the original",
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        original, crop = array(original), array(crop)
        images, crops = match_image_channels([original, crop], kind="alpha", node="Paste Back")
        matched = match_batch_counts(
            [images, crops, region.frames, *([array(mask)] if mask is not None else [])],
            if_counts_differ,
            count=len(images),
        )
        images, crops, regions = matched[:3]
        masks = matched[3] if mask is not None else None
        result: list[Any] = []
        for index, image in enumerate(images):
            placed = image.copy()
            for item in regions[index]:
                box = item.box
                x, y, w, h = int(box.x), int(box.y), int(box.width), int(box.height)
                if w <= 0 or h <= 0:
                    continue
                source = match_media_sizes(
                    [crops[index : index + 1]],
                    Record(
                        "resize to the first",
                        {"method": method, "fit": "stretch", "antialias": antialias},
                    ),
                    target_size=(h, w),
                )[0][0]
                weight = np.ones((h, w), dtype="f")
                if masks is not None:
                    weight = match_media_sizes(
                        [masks[index : index + 1]],
                        Record(
                            "resize to the first",
                            {
                                "method": method
                                if mask_method == "same as the piece"
                                else "bilinear",
                                "fit": "stretch",
                                "antialias": antialias
                                if mask_method == "same as the piece"
                                else False,
                            },
                        ),
                        target_size=(h, w),
                    )[0][0]
                elif item.mask is not None:
                    weight = cv2.warpAffine(
                        item.to_mask(image.shape[1], image.shape[0]),
                        np.array([[1, 0, -x], [0, 1, -y]], dtype="f"),
                        (w, h),
                    )
                weight = feather_mask(weight[None], *([feather] * 4))[0]
                placed = place(
                    placed,
                    source,
                    x,
                    y,
                    weight,
                    preserve_transparency=see_through_parts == "stay see-through",
                )
            result.append(placed)
        return cls.outputs(
            image=composite_output_channels(
                np.stack(result),
                original,
                crop,
                preserve_foreground_alpha=see_through_parts == "stay see-through",
            )
        )


class CompositeImages(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.composite_images",
            display_name="Composite Images",
            category="image/compositing",
            search_terms=("Blend Images", "Image Composite Masked"),
            body=(
                Input("background", IMAGE, preserve_precision=False),
                Input("foreground", IMAGE, preserve_precision=False),
                Choice(
                    "at",
                    default="position",
                    options=(
                        Option("position", rows=(number("x", 0, -16384), number("y", 0, -16384))),
                        Option(
                            "corner",
                            rows=(
                                combo(
                                    "corner",
                                    ("top left", "top right", "bottom left", "bottom right"),
                                ),
                                number("margin", 0),
                            ),
                        ),
                    ),
                ),
                Input("mask", MASK, required=False),
                number("scale", 1.0, 0.01, 100),
                number("opacity", 1.0, 0, 1),
                combo("blend_mode", _BLEND_MODES),
                Section(
                    "source_size",
                    label="Source size",
                    collapsed=True,
                    rows=(combo("fit", ("original size", "stretch", "fill")), batch_count_input()),
                ),
                Output("image", IMAGE, preserve_precision=False),
            ),
        )
        schema = replacement(
            schema,
            "ImageCompositeMasked",
            {
                "background": MappingSource.copy("destination"),
                "foreground": MappingSource.copy("source"),
                "mask": MappingSource.copy("mask"),
                "at.x": MappingSource.copy("x"),
                "at.y": MappingSource.copy("y"),
            },
            output="IMAGE",
            at="position",
        )
        base = replace(
            schema.replacements[0].cases[0],
            warning="See-through parts of the top picture now show what is behind them.",
        )
        resized = replace(
            base,
            when=ReplacementPredicate.value_equals("resize_source", True),
            inputs=(*base.inputs, ("fit", MappingSource.constant("stretch"))),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    "ImageCompositeMasked",
                    # ComfyUI 9e7bef50 nodes_mask.py: x, y, resize_source.
                    source_body=(
                        Input("destination", IMAGE),
                        Input("source", IMAGE),
                        number("x", 0),
                        number("y", 0),
                        Input("resize_source", BOOL, default=False),
                        Input("mask", MASK, required=False),
                        Output("IMAGE", IMAGE),
                    ),
                    cases=(resized, base),
                ),
                ReplacementRule(
                    "DrawMaskOnImage",
                    migration=ReplacementMigration(("image", "mask", "color", "device")),
                    source_body=(
                        Input("image", IMAGE),
                        Input("mask", MASK),
                        Input(
                            "color",
                            TypeExpr.concrete(CORE_STRING),
                            default="0, 0, 0",
                            widget=StringWidget(),
                        ),
                        combo("device", ("cpu", "gpu")),
                        Output("images", IMAGE),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=(
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected("color")
                                    ),
                                    ReplacementPredicate.any_of(
                                        *(
                                            ReplacementPredicate.value_equals("color", black)
                                            for black in (
                                                "0, 0, 0",
                                                "#000",
                                                "#000000",
                                                "#000f",
                                                "#000F",
                                                "#000000ff",
                                                "#000000fF",
                                                "#000000Ff",
                                                "#000000FF",
                                            )
                                        )
                                    ),
                                )
                                if default_color
                                else None
                            ),
                            nodes={
                                "info": ReplacementNode("dinkster.image.info"),
                                "black": ReplacementNode("dinkster.image.empty_image"),
                                "mask_size": ReplacementNode("dinkster.image.resize"),
                            },
                            slot_variants={"at": "position", "mask_size:to": "match"},
                            inputs={
                                "mask_size:input": MappingSource.copy("mask"),
                                "mask_size:method": MappingSource.constant("nearest-exact"),
                                "mask_size:antialias": MappingSource.constant(False),
                                "info:image": MappingSource.copy("image"),
                                "black:color": MappingSource.constant(0),
                            },
                            links=(
                                ReplacementLink("info:image", "background"),
                                ReplacementLink("info:image", "mask_size:to.match"),
                                ReplacementLink("mask_size:output", "mask"),
                                ReplacementLink("info:width", "black:width"),
                                ReplacementLink("info:height", "black:height"),
                                ReplacementLink("black:IMAGE", "foreground"),
                            ),
                            outputs={"image": "images"},
                            warning=(
                                ("" if default_color else "The fill color is now black. ")
                                + "Images with alpha blend differently."
                            ),
                        )
                        for default_color in (True, False)
                    ),
                ),
                ReplacementRule(
                    "ImageBlend",
                    source_body=(
                        Input("image1", IMAGE),
                        Input("image2", IMAGE),
                        number("blend_factor", 0.5, 0, 1),
                        combo(
                            "blend_mode",
                            ("normal", "multiply", "screen", "overlay", "soft_light", "difference"),
                        ),
                        Output("IMAGE", IMAGE),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.value_equals("blend_mode", "difference"),
                            nodes={
                                "factor": ReplacementNode("dinkster.image.create_mask"),
                                "factor_image": ReplacementNode("dinkster.image.mask_to_image"),
                                "scaled": ReplacementNode(schema.node_type),
                            },
                            slot_variants={
                                "at": "position",
                                "factor:size": "typed",
                                "factor:shape": "solid",
                                "factor:level": "curve",
                                "scaled:at": "position",
                            },
                            inputs={
                                "background": MappingSource.copy("image1"),
                                "scaled:background": MappingSource.copy("image2"),
                                "factor:shape.value": MappingSource.copy("blend_factor"),
                                "factor:size.width": MappingSource.constant(1),
                                "factor:size.height": MappingSource.constant(1),
                                "scaled:blend_mode": MappingSource.constant("multiply"),
                                "scaled:fit": MappingSource.constant("stretch"),
                                "blend_mode": MappingSource.constant("subtract"),
                                "fit": MappingSource.constant("fill"),
                            },
                            # Core difference is clamp(destination - factor * source), not
                            # opacity mixed with an already-clamped subtract blend.
                            links=(
                                ReplacementLink("factor:mask", "factor_image:mask"),
                                ReplacementLink("factor_image:IMAGE", "scaled:foreground"),
                                ReplacementLink("scaled:image", "foreground"),
                            ),
                            outputs={"image": "IMAGE"},
                            warning="See-through parts of the top picture "
                            "now show what is behind them.",
                        ),
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"at": "position"},
                            inputs={
                                "background": MappingSource.copy("image1"),
                                "foreground": MappingSource.copy("image2"),
                                "opacity": MappingSource.copy("blend_factor"),
                                "blend_mode": MappingSource.from_value(
                                    "blend_mode",
                                    ValueTransform.enum_rename(
                                        {
                                            "normal": "normal",
                                            "multiply": "multiply",
                                            "screen": "screen",
                                            "overlay": "overlay",
                                            "soft_light": "soft-light",
                                        }
                                    ),
                                ),
                                "fit": MappingSource.constant("fill"),
                            },
                            outputs={"image": "IMAGE"},
                            warning="See-through parts of the top picture "
                            "now show what is behind them.",
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        background: Any,
        foreground: Any,
        at: Record,
        mask: Any = None,
        scale: float = 1,
        opacity: float = 1,
        blend_mode: str = "normal",
        fit: str = "original size",
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        background, foreground = array(background), array(foreground)
        images, sources = match_image_channels(
            [background, foreground], kind="alpha", node="Composite Images"
        )
        masks = array(mask) if mask is not None else None
        paired = match_batch_counts(
            [images, sources, *([masks] if masks is not None else [])],
            if_counts_differ,
            count=len(images),
        )
        images, sources = paired[:2]
        masks = paired[2] if masks is not None else None
        result: list[Any] = []
        for index, image in enumerate(images):
            source = sources[index]
            if fit in ("stretch", "fill"):
                source = match_media_sizes(
                    [image[None], source[None]],
                    Record(
                        "resize to the first",
                        {
                            "method": "bicubic" if fit == "fill" else "bilinear",
                            "fit": "fill and crop" if fit == "fill" else "stretch",
                            "antialias": False,
                        },
                    ),
                )[1][0]
            h, w = max(1, round(source.shape[0] * scale)), max(1, round(source.shape[1] * scale))
            source = cv2.resize(source, (w, h), interpolation=cv2.INTER_LINEAR)
            selected_mask = None if masks is None else cv2.resize(masks[index], (w, h))
            if at.key == "position":
                x, y = cast(int, at["x"]), cast(int, at["y"])
            else:
                corner, margin = str(at["corner"]), cast(int, at["margin"])
                x = image.shape[1] - w - margin if corner.endswith("right") else margin
                y = image.shape[0] - h - margin if corner.startswith("bottom") else margin
            result.append(place(image, source, x, y, selected_mask, opacity, blend_mode))
        return cls.outputs(
            image=composite_output_channels(np.stack(result), background, foreground)
        )
