"""Deterministic CPU image generation and ordinary drawing overlays."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from dinkster_api.v1 import (
    REGION_TYPE,
    Choice,
    ColorWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberChain,
    Option,
    Output,
    RegionItem,
    Regions,
    ReplacementCase,
    ReplacementLink,
    ReplacementNode,
    ReplacementRule,
    Section,
    StringWidget,
    TypeExpr,
    Use,
    image_math,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as BOOLEAN
from dinkster_pack_helpers.declaration_types import FLOAT as FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as IMAGE
from dinkster_pack_helpers.declaration_types import INT as INT
from dinkster_pack_helpers.declaration_types import MASK as MASK
from dinkster_pack_helpers.declaration_types import STRING as STRING
from scipy import ndimage

from .migration import with_v1_migration
from .support import (
    MAX_DIMENSION,
    materialized_inputs,
)
from .support import (
    color_from_int as _color_from_int,
)
from .support import (
    combo_input as _combo,
)
from .support import (
    image_array as _image_array,
)
from .support import (
    linear_ramp as _linear_ramp,
)
from .support import (
    mask_array as _mask_array,
)
from .support import (
    number_input as _number,
)
from .support import (
    parse_color as _parse_color,
)
from .support import (
    radial_ramp as _radial_ramp,
)
from .support import (
    validate_canvas as _validate_canvas,
)

overlay_rgba = image_math.overlay_rgba
text_coverage = image_math.text_coverage


def _color_input(
    id: str,
    default: str,
) -> Input:
    return Input(
        id,
        STRING,
        required=False,
        default=default,
        widget=ColorWidget(alpha=True),
    )


def _broadcast_image_coverage(
    image: np.ndarray, coverage: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    image_batch, coverage_batch = int(image.shape[0]), int(coverage.shape[0])
    if image_batch == coverage_batch:
        return image, coverage
    if image_batch == 1:
        return np.broadcast_to(image, (coverage_batch, *image.shape[1:])), coverage
    if coverage_batch == 1:
        return image, np.broadcast_to(coverage, (image_batch, *coverage.shape[1:]))
    raise ValueError(
        "image and overlay batches must be equal or singleton, got "
        f"{image_batch} and {coverage_batch}"
    )


def _overlay_color(
    image: np.ndarray,
    coverage: np.ndarray,
    color: str,
    opacity: float,
    alpha_mode: str = "source_over",
) -> np.ndarray:
    if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be finite and between 0 and 1")
    if alpha_mode not in ("source_over", "max"):
        raise ValueError(f"unknown alpha composition mode: {alpha_mode}")
    image, coverage = _broadcast_image_coverage(image, coverage)
    rgba = _parse_color(color)
    alpha = np.clip(coverage, 0.0, 1.0) * opacity * rgba[3]
    return overlay_rgba(image, alpha, rgba, alpha_mode)


def _resize_mask_nearest_exact(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = int(mask.shape[1]), int(mask.shape[2])
    rows = np.minimum(
        np.floor((np.arange(height) + 0.5) * source_height / height).astype(np.int64),
        source_height - 1,
    )
    columns = np.minimum(
        np.floor((np.arange(width) + 0.5) * source_width / width).astype(np.int64),
        source_width - 1,
    )
    return np.ascontiguousarray(mask[:, rows[:, None], columns[None, :]])


class MakeImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        specs = (
            _color_input("color_a", "#000000"),
            _color_input("color_b", "#ffffff"),
            _number("color_value", INT, 0, minimum=0, maximum=0xFFFFFF, step=1),
            _number("angle", FLOAT, 0.0, step=0.1),
            _number("center_x", FLOAT, 0.5, step=0.01),
            _number("center_y", FLOAT, 0.5, step=0.01),
            _number("radius", FLOAT, 0.5, minimum=0.001, step=0.01),
            _number("tile_size", INT, 32, minimum=1, maximum=MAX_DIMENSION, step=1),
        )
        by_id = {item.id: item for item in specs}
        return with_v1_migration(
            NodeSchema(
                node_type="dinkster.image.generate",
                version=2,
                display_name="Create Image",
                category="image/create",
                body=(
                    *(
                        _number(
                            side,
                            INT,
                            512,
                            minimum=1,
                            maximum=MAX_DIMENSION,
                            step=1,
                            chain=NumberChain(("width", "height"), "keep_ratio"),
                        )
                        for side in ("width", "height")
                    ),
                    _number("batch_size", INT, 1, minimum=1, maximum=4096, step=1),
                    _combo("channels", ("rgb", "rgba"), "rgb"),
                    Choice(
                        "color_source",
                        options=(
                            Option("hex", rows=(by_id["color_a"],)),
                            Option("integer", rows=(by_id["color_value"],)),
                        ),
                        default="hex",
                    ),
                    Choice(
                        "operation",
                        options=(
                            Option("solid"),
                            Option("linear_gradient", rows=(Use("color_b"), by_id["angle"])),
                            Option(
                                "radial_gradient",
                                rows=(
                                    Use("color_b"),
                                    by_id["center_x"],
                                    by_id["center_y"],
                                    by_id["radius"],
                                ),
                            ),
                            Option("checkerboard", rows=(Use("color_b"), by_id["tile_size"])),
                        ),
                        shared=(by_id["color_b"],),
                        default="solid",
                    ),
                    Output("image", IMAGE, preview=True),
                ),
                search_terms=(
                    "EmptyImage",
                    "Image Blank",
                    "Image Generate Gradient",
                    "solid color image",
                ),
            )
        )

    @classmethod
    @materialized_inputs
    def execute(
        cls,
        *,
        operation: str = "solid",
        width: int = 512,
        height: int = 512,
        batch_size: int = 1,
        channels: str = "rgb",
        color_a: str = "#000000",
        color_b: str = "#ffffff",
        color_source: str = "hex",
        color_value: int = 0,
        angle: float = 0.0,
        center_x: float = 0.5,
        center_y: float = 0.5,
        radius: float = 0.5,
        tile_size: int = 32,
    ) -> Mapping[str, object]:
        channel_count = 3 if channels == "rgb" else 4 if channels == "rgba" else 0
        if channel_count == 0:
            raise ValueError(f"unknown image channel layout: {channels}")
        _validate_canvas(width, height, batch_size, channel_count)
        if color_source == "hex":
            first = _parse_color(color_a)[:channel_count]
        elif color_source == "integer":
            first = _color_from_int(color_value)[:channel_count]
        else:
            raise ValueError(f"unknown color source: {color_source}")
        second = _parse_color(color_b)[:channel_count]
        if operation == "solid":
            plane = np.broadcast_to(first, (height, width, channel_count)).copy()
        elif operation == "linear_gradient":
            ramp = _linear_ramp(width, height, angle)
            plane = first + ramp[:, :, None] * (second - first)
        elif operation == "radial_gradient":
            ramp = _radial_ramp(width, height, center_x, center_y, radius)
            plane = first + ramp[:, :, None] * (second - first)
        elif operation == "checkerboard":
            if tile_size < 1:
                raise ValueError("tile_size must be positive")
            rows, columns = np.ogrid[:height, :width]
            selected = ((columns // tile_size) + (rows // tile_size)) % 2 == 0
            plane = np.where(selected[:, :, None], first, second)
        else:
            raise ValueError(f"unknown image creation operation: {operation}")
        output = np.broadcast_to(
            plane[None, :, :, :], (batch_size, height, width, channel_count)
        ).copy()
        return cls.outputs(image=np.ascontiguousarray(output, dtype=np.float32))


class DrawText(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.draw_text",
            display_name="Draw Text on Image",
            category="image/draw",
            body=(
                Input("image", IMAGE),
                Input("text", STRING, widget=StringWidget(multiline=True)),
                _number("x", INT, 0, step=1),
                _number("y", INT, 0, step=1),
                _number("font_size", INT, 32, minimum=1, maximum=1024, step=1),
                _color_input("color", "#ffffff"),
                _number("opacity", FLOAT, 1.0, minimum=0.0, maximum=1.0, step=0.01),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        _number(
                            "line_spacing",
                            INT,
                            4,
                            minimum=0,
                            maximum=1024,
                            step=1,
                        ),
                    ),
                ),
                Output("image", IMAGE, preview=True),
            ),
            search_terms=("DrawText+", "text overlay", "AddText"),
        )

    @classmethod
    def execute(
        cls,
        *,
        image: object,
        text: str,
        x: int = 0,
        y: int = 0,
        font_size: int = 32,
        color: str = "#ffffff",
        opacity: float = 1.0,
        line_spacing: int = 4,
    ) -> Mapping[str, object]:
        source = _image_array(image)
        coverage = text_coverage(
            int(source.shape[2]), int(source.shape[1]), text, x, y, font_size, line_spacing
        )
        return cls.outputs(image=_overlay_color(source, coverage, color, opacity))


REGION_COLORS = (
    "#1f78b5",
    "#ff800d",
    "#2ba12b",
    "#d62629",
    "#9466bd",
    "#8c574a",
    "#e378c2",
    "#808080",
    "#bdbd21",
    "#17bfcf",
    "#f0c20f",
    "#6badd6",
)


def region_color(item: RegionItem, position: int) -> str:
    """A region's colour: by its track id when it has one, else its place in the frame."""
    identity = item.track_id
    index = identity if isinstance(identity, int) else position
    if isinstance(identity, str):
        index = sum(identity.encode("utf-8"))
    return REGION_COLORS[index % len(REGION_COLORS)]


def region_caption(item: RegionItem) -> str:
    parts = [str(item.track_id)] if item.track_id is not None else []
    if item.label:
        parts.append(item.label)
    if item.score is not None:
        parts.append(f"{item.score:.2f}")
    return " ".join(parts)


def _overlay_caption(
    frame: np.ndarray, text: str, x: int, y: int, size: int, opacity: float
) -> np.ndarray:
    """White text with a black edge whose top-left corner is at x, y."""
    height, width = int(frame.shape[1]), int(frame.shape[2])
    coverage = text_coverage(
        width,
        height,
        text,
        max(0, min(width - 1, x)),
        max(0, min(height - 1, y)),
        size,
        0,
    )
    frame = _overlay_color(
        frame, ndimage.maximum_filter(coverage, size=(1, 3, 3)), "#000000", opacity
    )
    return _overlay_color(frame, coverage, "#ffffff", opacity)


def draw_region_masks(
    frames: Sequence[Sequence[tuple[RegionItem, np.ndarray]]], width: int, height: int
) -> np.ndarray:
    """Every region of each frame on black, told apart where they overlap.

    Each region gets Draw Regions' tint, an outline in the same colour and, at its
    top-left corner, its caption or else its number in the frame. Outlines and
    numbers go over every tint so an overlap shows both regions. The text scales
    with the picture so it still reads when the picture is shrunk to fit a node.
    """
    rendered = np.zeros((len(frames), height, width, 3), dtype=np.float32)
    thickness = max(1, round(min(width, height) / 240))
    text_size = max(12, round(min(width, height) / 20))
    for index, frame in enumerate(frames):
        view = rendered[index : index + 1]
        shown = [
            (position, item, pixels)
            for position, (item, pixels) in enumerate(frame)
            if np.any(pixels > 0)
        ]
        for position, item, pixels in shown:
            view = _overlay_color(view, pixels[None], region_color(item, position), 0.5)
        for position, item, pixels in shown:
            inside = pixels > 0
            edge = inside & ~ndimage.binary_erosion(inside, iterations=thickness, border_value=0)
            view = _overlay_color(
                view, edge[None].astype(np.float32), region_color(item, position), 1.0
            )
        for position, item, pixels in shown:
            rows = np.flatnonzero(np.any(pixels > 0, axis=1))
            columns = np.flatnonzero(np.any(pixels > 0, axis=0))
            view = _overlay_caption(
                view,
                region_caption(item) or str(position + 1),
                int(columns[0]) + thickness + 1,
                int(rows[0]) + thickness + 1,
                text_size,
                1.0,
            )
        rendered[index : index + 1] = view
    return rendered


class DrawRegions(Node):
    COLORS = REGION_COLORS

    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.draw_regions",
            display_name="Draw Regions",
            category="image/draw",
            search_terms=("box", "bbox", "bounding box", "detection", "region", "segs"),
            body=(
                Input("image", IMAGE, required=False),
                Input("regions", TypeExpr.concrete(REGION_TYPE)),
                _number("opacity", FLOAT, 0.5, minimum=0.0, maximum=1.0, step=0.05),
                Output("image", IMAGE, preview=True),
            ),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    from_type="DrawBBoxes",
                    source_body=(
                        Input("image", IMAGE, required=False),
                        Input("bboxes", TypeExpr.concrete(REGION_TYPE)),
                        Output("out_image", IMAGE),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={
                                "image": MappingSource.copy("image"),
                                "regions": MappingSource.copy("bboxes"),
                            },
                            outputs={"image": "out_image"},
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="SAM3_TrackPreview",
                    source_body=(
                        Input("track_data", TypeExpr.concrete(REGION_TYPE)),
                        Output("track_data", TypeExpr.concrete(REGION_TYPE)),
                        Input("images", IMAGE, required=False),
                        Output("images", IMAGE, optional=True),
                        _number("opacity", FLOAT, 0.5, minimum=0.0, maximum=1.0, step=0.05),
                        _number("fps", FLOAT, 24.0, minimum=1.0, maximum=120.0, step=1.0),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.region.filter",
                            nodes={"draw": ReplacementNode(schema.node_type)},
                            inputs={
                                "regions": MappingSource.copy("track_data"),
                                "draw:image": MappingSource.copy("images"),
                                "draw:opacity": MappingSource.copy("opacity"),
                            },
                            links=(ReplacementLink("regions", "draw:regions"),),
                            outputs={"regions": "track_data", "draw:image": "images"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    @materialized_inputs
    def execute(
        cls,
        *,
        regions: Regions,
        image: object = None,
        opacity: float = 0.5,
    ) -> Mapping[str, object]:
        if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
            raise ValueError("opacity must be finite and between zero and one")
        frames = regions.frames or ((),)
        if image is None:
            height, width = regions.image_size or (512, 512)
            _validate_canvas(width, height, len(frames), 3)
            source = np.zeros((len(frames), height, width, 3), dtype=np.float32)
        else:
            source = _image_array(image)
        count = max(len(frames), len(source))
        if len(frames) not in (1, count) or len(source) not in (1, count):
            raise ValueError("images and regions must have matching frame counts or one frame")
        _validate_canvas(int(source.shape[2]), int(source.shape[1]), count, int(source.shape[3]))
        rendered = np.broadcast_to(source, (count, *source.shape[1:])).copy()
        height, width = int(source.shape[1]), int(source.shape[2])
        for index in range(count):
            for position, item in enumerate(frames[index % len(frames)]):
                pixels = item.to_mask(width, height)
                rendered[index : index + 1] = _overlay_color(
                    rendered[index : index + 1], pixels[None], region_color(item, position), opacity
                )
                caption = region_caption(item)
                if caption and np.any(pixels > 0):
                    rendered[index : index + 1] = _overlay_caption(
                        rendered[index : index + 1],
                        caption,
                        round(item.box.x),
                        round(item.box.y),
                        max(12, height // 40),
                        opacity,
                    )
        return cls.outputs(image=rendered)


class DrawMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.draw_mask",
            display_name="Draw Mask on Image",
            category="image/draw",
            body=(
                Input("image", IMAGE),
                Input("mask", MASK),
                _number("x", INT, 0, step=1),
                _number("y", INT, 0, step=1),
                _color_input("color", "#ff0000"),
                _number("opacity", FLOAT, 0.5, minimum=0.0, maximum=1.0, step=0.01),
                Input("invert", BOOLEAN, required=False, default=False),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        _combo(
                            "mask_size",
                            ("preserve", "resize_to_image"),
                            "preserve",
                        ),
                        _combo(
                            "batch_policy",
                            ("singleton_broadcast", "cyclic_repeat"),
                            "singleton_broadcast",
                        ),
                        _combo(
                            "alpha_mode",
                            ("source_over", "max"),
                            "source_over",
                        ),
                    ),
                ),
                Output("image", IMAGE, preview=True),
            ),
            search_terms=("DrawMaskOnImage", "mask color overlay", "Mix Color By Mask"),
        )

    @classmethod
    def execute(
        cls,
        *,
        image: object,
        mask: object,
        x: int = 0,
        y: int = 0,
        color: str = "#ff0000",
        opacity: float = 0.5,
        invert: bool = False,
        mask_size: str = "preserve",
        batch_policy: str = "singleton_broadcast",
        alpha_mode: str = "source_over",
    ) -> Mapping[str, object]:
        source = _image_array(image)
        mask_array = _mask_array(mask)
        image_height, image_width = int(source.shape[1]), int(source.shape[2])
        if mask_size == "resize_to_image":
            if mask_array.shape[1:3] != source.shape[1:3]:
                mask_array = _resize_mask_nearest_exact(mask_array, image_width, image_height)
        elif mask_size != "preserve":
            raise ValueError(f"unknown mask size policy: {mask_size}")
        image_batch, mask_batch = int(source.shape[0]), int(mask_array.shape[0])
        if batch_policy == "singleton_broadcast":
            if image_batch == 1 and mask_batch > 1:
                source = np.broadcast_to(source, (mask_batch, *source.shape[1:]))
            elif mask_batch == 1 and image_batch > 1:
                mask_array = np.broadcast_to(mask_array, (image_batch, *mask_array.shape[1:]))
            elif image_batch != mask_batch:
                raise ValueError(
                    "image and mask batches must be equal or singleton, got "
                    f"{image_batch} and {mask_batch}"
                )
        elif batch_policy == "cyclic_repeat":
            indexes = np.arange(image_batch) % mask_batch
            mask_array = mask_array[indexes]
        else:
            raise ValueError(f"unknown batch policy: {batch_policy}")
        if type(invert) is not bool:
            raise TypeError("invert must be a boolean")
        if invert:
            mask_array = 1.0 - mask_array
        coverage = np.zeros(source.shape[:3], dtype=np.float32)
        mask_height, mask_width = mask_array.shape[1:3]
        destination_left, destination_top = max(0, x), max(0, y)
        destination_right = min(image_width, x + mask_width)
        destination_bottom = min(image_height, y + mask_height)
        if destination_right > destination_left and destination_bottom > destination_top:
            source_left, source_top = destination_left - x, destination_top - y
            source_right = source_left + destination_right - destination_left
            source_bottom = source_top + destination_bottom - destination_top
            coverage[:, destination_top:destination_bottom, destination_left:destination_right] = (
                mask_array[:, source_top:source_bottom, source_left:source_right]
            )
        return cls.outputs(
            image=_overlay_color(source, coverage, color, opacity, alpha_mode=alpha_mode)
        )


DRAWING_NODES: tuple[type[Node], ...] = (MakeImage, DrawText, DrawRegions, DrawMask)


__all__ = ["DRAWING_NODES", "DrawMask", "DrawRegions", "DrawText", "MakeImage"]
