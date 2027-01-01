"""One Crop for an image, a mask or a video, with the region the cut came from."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import numpy as np
from dinkster_api.v1 import (
    ABSENT,
    CORE_BOOLEAN,
    MEDIA_DEFAULT_WINDOW_BYTES,
    Choice,
    ComboOption,
    ComboWidget,
    CustomWidgetDescriptor,
    Editor,
    Formula,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberChain,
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
    Set,
    SlotValue,
    State,
    Step,
    TypeChoice,
    TypeExpr,
    Use,
    ValueTransform,
    Variant,
    assemble_video,
    bind_video_value,
    coerce_video,
    copy_media_semantics,
    crop_edit,
    disassemble_video,
    edit_video,
    effective_video_facts,
    is_edited_media,
    iter_video_pixels,
    materialize_image,
    open_media_window,
    resolver_from_env,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    match_batch_counts,
    match_media_sizes,
)
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MASK as _MASK
from dinkster_pack_helpers.declaration_types import REGION as _REGIONS
from dinkster_pack_helpers.declaration_types import VIDEO as _VIDEO

from .support import is_non_cpu_tensor, media_dimensions, record_media_edits

RATIOS = ("free", "1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16")
RECTANGLE = ("x", "y", "width", "height")
EDGES = ("left", "top", "right", "bottom")

type Box = tuple[int, int, int, int]
"""Left, top, right and bottom in whole pixels."""


def _combo(name: str, options: Sequence[str], default: str, tooltip: str) -> Input:
    return Input(
        name,
        _COMBO,
        default=default,
        widget=ComboWidget(tuple(ComboOption(option) for option in options)),
        tooltip=tooltip,
    )


def _number(name: str, tooltip: str, *, chain: NumberChain | None = None) -> Input:
    size = _side(name)
    pixel = (
        f"((ceil(1000 / {size}) / 10 "
        f"if known({size}) and {size} != None and {size} > 0 else 0.1) "
        "if set_by.unit == 'percent' else 1)"
    )
    extent = f"(100 if set_by.unit == 'percent' else {size})"
    maximum = None
    lower: float | Formula | None = None
    if name in ("left", "top"):
        maximum = Formula(f"{extent} - {pixel}")
    elif name in ("right", "bottom"):
        opposite = "left" if name == "right" else "top"
        removed = f"max(0, floor(set_by.{opposite} * {size} / 100 + 0.5))"
        maximum = Formula(
            f"(floor(({size} - {removed} - 1) * 1000 / {size}) / 10 "
            f"if known({size}) and {size} != None and {size} > 0 "
            f"else 100 - max(0, set_by.{opposite}) - 0.1) "
            "if set_by.unit == 'percent' else "
            f"{size} - max(0, floor(set_by.{opposite} + 0.5)) - 1"
        )
    elif name in ("x", "y"):
        length = "width" if name == "x" else "height"
        lower = Formula(f"min(0, {pixel} - set_by.{length})")
        maximum = Formula(f"{extent} - {pixel}")
    else:
        lower = Formula(pixel)
    return Input(
        name,
        _FLOAT,
        default=0.0,
        # Whole pixels, or percent in tenths.
        widget=NumberWidget(
            min=lower,
            max=maximum,
            step=Formula("1 if set_by.unit == 'pixels' else 0.1"),
            precision=Formula("0 if set_by.unit == 'pixels' else 1"),
            unit=Formula("'%' if set_by.unit == 'percent' else ''"),
            chain=chain,
        ),
        tooltip=tooltip,
    )


def round_half_up(value: float) -> int:
    """Whole pixels round halves up, the same way the editor's picture does."""
    return math.floor(value + 0.5)


def typed_box(
    set_by: str, unit: str, numbers: Sequence[float], width: int, height: int
) -> tuple[float, float, float, float]:
    """The box the typed numbers name, in pixels and before clipping."""
    first, second, third, fourth = numbers
    if unit == "percent":
        first, third = first * width / 100, third * width / 100
        second, fourth = second * height / 100, fourth * height / 100
    elif unit != "pixels":
        raise ValueError(f"unknown crop unit: {unit}")
    if set_by == "rectangle":
        left, top = round_half_up(first), round_half_up(second)
        return left, top, left + round_half_up(third), top + round_half_up(fourth)
    if set_by == "edges":
        return (
            round_half_up(first),
            round_half_up(second),
            width - round_half_up(third),
            height - round_half_up(fourth),
        )
    raise ValueError(f"unknown crop setting: {set_by}")


def fit_box(box: Sequence[float], width: int, height: int, multiple: int) -> Box:
    """Clip the box to the picture, then shrink it toward its own middle to a
    multiple, never below one multiple; an empty box is refused."""
    left, top = max(0, int(box[0])), max(0, int(box[1]))
    right, bottom = min(width, int(box[2])), min(height, int(box[3]))
    if right <= left or bottom <= top:
        raise ValueError(
            f"the crop keeps nothing of the {width} x {height} picture; "
            "check its numbers or the region it was given"
        )
    left, right = _snap(left, right, width, multiple)
    top, bottom = _snap(top, bottom, height, multiple)
    return left, top, right, bottom


def _snap(start: int, end: int, size: int, multiple: int) -> tuple[int, int]:
    length = end - start
    kept = max(multiple, length // multiple * multiple)
    kept = min(kept, size)
    start += (length - kept) // 2
    start = min(max(0, start), size - kept)
    return start, start + kept


def _mask_frames(mask: object) -> np.ndarray:
    array = np.asarray(materialize_image(mask).detach().cpu().float())
    return array.reshape((-1, array.shape[-2], array.shape[-1]))


def _mask_box(frame: np.ndarray) -> Box | None:
    rows = np.flatnonzero(frame.max(axis=1) > 0)
    if not rows.size:
        return None
    columns = np.flatnonzero(frame.max(axis=0) > 0)
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def _union(boxes: Sequence[Box]) -> Box:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _region_box(item: RegionItem) -> Box:
    box = item.box
    return (
        round_half_up(box.x),
        round_half_up(box.y),
        round_half_up(box.right),
        round_half_up(box.bottom),
    )


def _shape_box(
    box: Box, *, padding: int, grow: float, ratio: str, width: int, height: int
) -> tuple[float, float, float, float]:
    """Grow a found box about its middle, pad it, then widen its short side to the ratio."""
    center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half_width = (box[2] - box[0]) * grow / 2 + padding
    half_height = (box[3] - box[1]) * grow / 2 + padding
    if ratio != "free":
        across, down = (float(part) for part in ratio.split(":"))
        if half_width * down < half_height * across:
            half_width = half_height * across / down
        else:
            half_height = half_width * down / across
    left, right = _inside(center_x - half_width, center_x + half_width, width)
    top, bottom = _inside(center_y - half_height, center_y + half_height, height)
    return round_half_up(left), round_half_up(top), round_half_up(right), round_half_up(bottom)


def _inside(start: float, end: float, size: int) -> tuple[float, float]:
    """Slide a span back inside the picture before clipping, so a box near an
    edge keeps its size where it can."""
    if end - start >= size:
        return 0.0, float(size)
    shift = max(0.0, -start) - max(0.0, end - size)
    return start + shift, end + shift


def follow_boxes(
    boxes: Sequence[Box], *, smoothing: float, width: int, height: int, multiple: int
) -> list[Box]:
    """One box per frame, all the size of the largest, centred on each frame's
    box with its middle smoothed over the frames before it."""
    box_width = max(box[2] - box[0] for box in boxes)
    box_height = max(box[3] - box[1] for box in boxes)
    left, top, right, bottom = fit_box(
        (0, 0, min(box_width, width), min(box_height, height)), width, height, multiple
    )
    box_width, box_height = right - left, bottom - top
    result: list[Box] = []
    center: tuple[float, float] | None = None
    for box in boxes:
        target = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        center = (
            target
            if center is None
            else (
                smoothing * center[0] + (1 - smoothing) * target[0],
                smoothing * center[1] + (1 - smoothing) * target[1],
            )
        )
        x = min(max(0, round_half_up(center[0] - box_width / 2)), width - box_width)
        y = min(max(0, round_half_up(center[1] - box_height / 2)), height - box_height)
        result.append((x, y, x + box_width, y + box_height))
    return result


def _filled(boxes: Sequence[Box | None]) -> list[Box]:
    """Frames with nothing found take the box of the nearest frame that has one."""
    known = [index for index, box in enumerate(boxes) if box is not None]
    return [
        cast(Box, boxes[min(known, key=lambda other: abs(other - index))])
        for index in range(len(boxes))
    ]


def _region(box: Box) -> Region:
    return Region(box[0], box[1], box[2] - box[0], box[3] - box[1])


def _cut(frames: Any, boxes: Sequence[Box]) -> Any:
    """Cut a [frames, height, width, ...] batch: one box for all, or one per frame."""
    if len(boxes) == 1:
        left, top, right, bottom = boxes[0]
        return frames[:, top:bottom, left:right, ...]
    count = int(frames.shape[0])
    parts = [
        frames[index : index + 1, top:bottom, left:right, ...]
        for index, (left, top, right, bottom) in (
            (index, boxes[min(index, len(boxes) - 1)]) for index in range(count)
        )
    ]
    if isinstance(frames, np.ndarray):
        return np.concatenate(parts)
    import torch

    return torch.cat(parts)


def _cut_media(value: Any, boxes: Sequence[Box], *, is_mask: bool) -> Any:
    """Record a single steady crop edit on CPU IMAGE/MASK; materialize dynamic per-frame crops."""
    if len(boxes) == 1 and not is_non_cpu_tensor(value):
        left, top, right, bottom = boxes[0]
        return record_media_edits(
            value,
            (crop_edit(left, top, right - left, bottom - top),),
            is_mask=is_mask,
        )
    frames = materialize_image(value)
    if is_mask:
        frames = frames.reshape((-1, frames.shape[-2], frames.shape[-1]))
    return _cut(frames, boxes)


def _resize_batch_tensor(pixels: Any, width: int, height: int, fit: str) -> Any:
    from .size import resize

    if fit == "pad":
        scale = min(width / pixels.shape[2], height / pixels.shape[1])
        kept_width = max(1, min(width, round_half_up(pixels.shape[2] * scale)))
        kept_height = max(1, min(height, round_half_up(pixels.shape[1] * scale)))
        kept = resize(pixels, kept_width, kept_height, "bilinear")
        result = pixels.new_zeros((pixels.shape[0], height, width, pixels.shape[-1]))
        left, top = (width - kept_width) // 2, (height - kept_height) // 2
        result[:, top : top + kept_height, left : left + kept_width] = kept
        return result
    return resize(pixels, width, height, "bilinear")


def _sized_crop(value: Any, kind: str, size: Record) -> Any:
    if size.key == "as_cropped":
        return value
    import torch

    width, height = int(cast(int, size["width"])), int(cast(int, size["height"]))
    fit = str(size["fit"])
    if kind == "video":
        parts = disassemble_video(coerce_video(value), deferred=True)
        images = parts["images"]
        if is_edited_media(images):
            edited = cast(Any, images)
            total = int(edited.shape[0])
            channels = int(edited.shape[3])
            frame_bytes = max(1, int(edited.max_stage_frame_bytes))
            window_bytes = max(MEDIA_DEFAULT_WINDOW_BYTES, frame_bytes)
            chunk_size = max(1, MEDIA_DEFAULT_WINDOW_BYTES // frame_bytes)
            out: np.ndarray | None = None
            with open_media_window(edited, max_window_bytes=window_bytes) as reader:
                for start in range(0, total, chunk_size):
                    count = min(chunk_size, total - start)
                    chunk = torch.as_tensor(reader.read(start, count, normalize=False))
                    resized_chunk = _resize_batch_tensor(chunk, width, height, fit).cpu().numpy()
                    if out is None:
                        out = np.empty((total, height, width, channels), dtype=resized_chunk.dtype)
                    out[start : start + count] = resized_chunk
            resized_images: Any = copy_media_semantics(
                images,
                out
                if out is not None
                else np.empty((0, height, width, channels), dtype=np.float32),
            )
        else:
            resized_images = copy_media_semantics(
                images,
                _resize_batch_tensor(torch.as_tensor(images), width, height, fit).cpu().numpy(),
            )
        return assemble_video(
            resized_images,
            audio=parts["audio"],
            fps=parts["fps"],
            bit_depth=str(parts["bit_depth"] or "auto"),
            color_space="sRGB",
        )
    pixels = materialize_image(value)
    if kind == "mask":
        pixels = pixels.unsqueeze(-1)
    result = _resize_batch_tensor(pixels, width, height, fit)
    return result[..., 0] if kind == "mask" else result


def _crop_regions(
    cls: type[Crop],
    value: Any,
    kind: str,
    set_by: Record,
    width: int,
    height: int,
    frame_count: int,
    multiple: int,
) -> Mapping[str, object]:
    regions = cast(Regions, set_by["regions"])
    frames = match_batch_counts([regions.frames], count=frame_count)[0]
    areas = cast(Record, set_by["areas"])
    size = cast(Record, areas["size"])
    each = areas.key == "each_one"
    padding = int(cast(int, set_by.get("padding", 0)))
    follow = cast(Record, set_by["box"])
    groups: list[list[RegionItem | None]]
    if each:
        tracks: dict[tuple[str, object], list[RegionItem | None]] = {}
        for index, frame in enumerate(frames):
            for ordinal, item in enumerate(frame):
                key = ("id", item.track_id) if item.track_id is not None else ("index", ordinal)
                tracks.setdefault(key, [None] * frame_count)[index] = item
        groups = list(tracks.values())
    else:
        groups = [
            [
                RegionItem(_region(_union([_region_box(item) for item in frame])))
                if frame
                else None
                for frame in frames
            ]
        ]
    if not groups or all(item is None for group in groups for item in group):
        raise ValueError("Crop: the regions are empty, so there is nothing to crop to")
    crops: list[Any] = []
    output_frames: list[list[RegionItem]] = [[] for _ in range(frame_count)]
    for group in groups:
        known = [index for index, item in enumerate(group) if item is not None]
        sources = [
            cast(RegionItem, group[min(known, key=lambda other: abs(other - index))])
            for index in range(frame_count)
        ]
        boxes = [
            fit_box(
                (box[0] - padding, box[1] - padding, box[2] + padding, box[3] + padding),
                width,
                height,
                1,
            )
            for item in sources
            for box in [_region_box(item)]
        ]
        if follow.key == "follow" and len(boxes) > 1:
            boxes = follow_boxes(
                boxes,
                smoothing=float(cast(float, follow.get("smoothing", 0.5))),
                width=width,
                height=height,
                multiple=multiple,
            )
        else:
            boxes = [fit_box(_union(boxes), width, height, multiple)]
        if kind == "video" and len(boxes) == 1:
            boxes = [_even_video_box(boxes[0], width, height)]
        crop = (
            _crop_video(value, boxes)
            if kind == "video"
            else _cut_media(value, boxes, is_mask=(kind == "mask"))
        )
        crops.append(_sized_crop(crop, kind, size))
        for index, source in enumerate(sources):
            box = _region(boxes[min(index, len(boxes) - 1)])
            output_frames[index].append(source.with_changes(box=box) if each else RegionItem(box))
    if each and (kind == "video" or size.key == "as_cropped"):
        result = crops
    elif each:
        import torch

        result = torch.cat(crops)
    else:
        result = crops[0]
    return cls.outputs(
        result_kind={"result": result},
        regions=Regions(tuple(tuple(frame) for frame in output_frames), (height, width)),
        set_by={},
    )


def _side(name: str) -> str:
    """The picture's size along a field's axis, in the field's unit."""
    return "last_width" if name in ("x", "width", "left", "right") else "last_height"


def _unit_steps(names: Sequence[str]) -> tuple[Step, ...]:
    """A change of unit keeps the box: the four numbers are rescaled by the
    size the last run saw."""
    steps: list[Step] = []
    for name in names:
        field, size = f"set_by.{name}", _side(name)
        steps.append(
            Set(
                field,
                Formula(
                    f"{field} if previous(set_by.unit) == set_by.unit else "
                    f"(round({field} * 100 / {size}, 1) if set_by.unit == 'percent' "
                    f"else round({field} * {size} / 100))"
                ),
            )
        )
    return tuple(steps)


def _set_by_steps() -> tuple[Step, ...]:
    """Switching between rectangle and edges keeps the box."""

    def full(name: str) -> str:
        return f"(100 if set_by.unit == 'percent' else {_side(name)})"

    first_rectangle = (
        "set_by == 'rectangle' and not rectangle_initialized "
        "and set_by.x == 0 and set_by.y == 0 "
        "and set_by.width == 0 and set_by.height == 0"
    )
    pairs = {
        ("rectangle", "edges"): {
            "left": "set_by.x",
            "top": "set_by.y",
            "right": f"{full('x')} - set_by.x - set_by.width",
            "bottom": f"{full('y')} - set_by.y - set_by.height",
        },
        ("edges", "rectangle"): {
            "x": "set_by.left",
            "y": "set_by.top",
            "width": f"{full('x')} - set_by.left - set_by.right",
            "height": f"{full('y')} - set_by.top - set_by.bottom",
        },
    }
    steps: list[Step] = []
    for (before, after), fields in pairs.items():
        for name, value in fields.items():
            field = f"set_by.{name}"
            initial = (
                "(100 if set_by.unit == 'percent' else "
                f"({_side(name)} if known({_side(name)}) else 0))"
                if after == "rectangle" and name in ("width", "height")
                else "0"
            )
            steps.append(
                Set(
                    field,
                    Formula(
                        f"({value}) if previous(set_by) == '{before}' and set_by == '{after}' "
                        f"else {initial} if {first_rectangle} "
                        f"and set_by == '{after}' "
                        f"else {field}"
                    ),
                )
            )
    steps.append(
        Set("rectangle_initialized", Formula("rectangle_initialized or set_by == 'rectangle'"))
    )
    return tuple(steps)


class Crop(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        box = Choice(
            "box",
            options=(
                Option("steady"),
                Option(
                    "follow",
                    rows=(
                        Input(
                            "smoothing",
                            _FLOAT,
                            default=0.5,
                            widget=NumberWidget(min=0.0, max=0.99, step=0.01),
                            tooltip="How slowly the box follows: 0 jumps to each frame's box.",
                        ),
                    ),
                ),
            ),
            default="steady",
            tooltip="For a batch or a video: one box for every frame, or a box that "
            "follows each frame.",
        )
        unit = _combo(
            "unit",
            ("pixels", "percent"),
            "pixels",
            "Whether the four numbers are pixels or percent of the picture.",
        )
        size = Choice(
            "size",
            options=(
                Option("as_cropped", label="as cropped"),
                Option(
                    "set",
                    rows=(
                        Input("width", _INT, default=512, widget=NumberWidget(min=1, max=16384)),
                        Input("height", _INT, default=512, widget=NumberWidget(min=1, max=16384)),
                        _combo(
                            "fit",
                            ("stretch", "pad"),
                            "stretch",
                            "Pad keeps the crop's shape and fills the rest with black.",
                        ),
                    ),
                ),
            ),
            default="as_cropped",
        )
        schema = NodeSchema(
            node_type="dinkster.image.crop",
            display_name="Crop",
            category="image/transform",
            description="Cut a part out of an image, a mask or a video, and give the region it "
            "came from.",
            body=(
                TypeChoice(
                    "input",
                    variants=(
                        Variant("image", _IMAGE),
                        Variant("mask", _MASK),
                        Variant("video", _VIDEO),
                    ),
                    type_variable="T",
                    accepts_edits=True,
                ),
                Editor(
                    "picture",
                    CustomWidgetDescriptor(
                        "CROP",
                        {"unfolded": True, "fromInputs": True},
                        reads={"input": "input"},
                        writes={
                            **{name: f"set_by.{name}" for name in (*RECTANGLE, *EDGES)},
                            "unit": "set_by.unit",
                            "multiple_of": "multiple_of",
                            "last_width": "last_width",
                            "last_height": "last_height",
                        },
                    ),
                ),
                Choice(
                    "set_by",
                    shared=(
                        unit,
                        box,
                        Input(
                            "padding",
                            _INT,
                            default=0,
                            widget=NumberWidget(min=0, max=16384, step=1),
                            visible=Formula('set_by == "mask" or linked(set_by.regions)'),
                            tooltip="Pixels added on every side, clipped to the picture.",
                        ),
                    ),
                    on_edit=_set_by_steps(),
                    options=(
                        Option(
                            "rectangle",
                            rows=(
                                Use("unit", on_edit=_unit_steps(RECTANGLE)),
                                Row(
                                    rows=(
                                        _number("x", "Left side of the kept part."),
                                        _number("y", "Top of the kept part."),
                                    )
                                ),
                                Row(
                                    rows=(
                                        _number(
                                            "width",
                                            "Width kept.",
                                            chain=NumberChain(("width", "height"), "keep_ratio"),
                                        ),
                                        _number(
                                            "height",
                                            "Height kept.",
                                            chain=NumberChain(("width", "height"), "keep_ratio"),
                                        ),
                                    )
                                ),
                            ),
                        ),
                        Option(
                            "edges",
                            rows=(
                                Use("unit", on_edit=_unit_steps(EDGES)),
                                Row(
                                    rows=(
                                        _number(
                                            "left",
                                            "Removed from the left.",
                                            chain=NumberChain(EDGES, "share_number"),
                                        ),
                                        _number(
                                            "top",
                                            "Removed from the top.",
                                            chain=NumberChain(EDGES, "share_number"),
                                        ),
                                    )
                                ),
                                Row(
                                    rows=(
                                        _number(
                                            "right",
                                            "Removed from the right.",
                                            chain=NumberChain(EDGES, "share_number"),
                                        ),
                                        _number(
                                            "bottom",
                                            "Removed from the bottom.",
                                            chain=NumberChain(EDGES, "share_number"),
                                        ),
                                    )
                                ),
                            ),
                        ),
                        Option(
                            "mask",
                            rows=(
                                Input(
                                    "mask",
                                    _MASK,
                                    tooltip="The crop keeps the box around it.",
                                    accepts_edits=True,
                                ),
                                Use("padding"),
                                Input(
                                    "grow",
                                    _FLOAT,
                                    default=1.0,
                                    widget=NumberWidget(min=1.0, max=8.0, step=0.05),
                                    tooltip="Grow the box about its middle by this factor.",
                                ),
                                _combo(
                                    "ratio",
                                    RATIOS,
                                    "free",
                                    "Widen the box's short side to this width to height ratio.",
                                ),
                                _combo(
                                    "if_empty",
                                    ("stop", "whole", "skip"),
                                    "stop",
                                    "With an empty mask: stop the run, keep the whole picture, "
                                    "or skip this node and the nodes after it.",
                                ),
                                Use("box"),
                                batch_resize_section(
                                    counts=True,
                                    fixed_size=True,
                                    fixed_count=True,
                                    input_labels=("input", "mask"),
                                ),
                                Output("mask", _MASK, tooltip="The mask cut the same way."),
                            ),
                        ),
                        Option(
                            "region",
                            rows=(
                                Input(
                                    "regions",
                                    _REGIONS,
                                    tooltip="Areas to crop around, grouped by frame.",
                                ),
                                Choice(
                                    "areas",
                                    options=(
                                        Option("each_one", label="each one", rows=(Use("size"),)),
                                        Option(
                                            "around_all", label="around all", rows=(Use("size"),)
                                        ),
                                    ),
                                    shared=(size,),
                                    default="around_all",
                                    visible=Formula("linked(set_by.regions)"),
                                ),
                                Use("padding"),
                                Use("box"),
                            ),
                        ),
                    ),
                    default="edges",
                ),
                Input(
                    "multiple_of",
                    _INT,
                    default=1,
                    widget=NumberWidget(min=1, max=1024, step=1),
                    tooltip="Shrink the kept size to a multiple of this; 1 is off.",
                ),
                State("last_width", _INT, part_of_run=False),
                State("last_height", _INT, part_of_run=False),
                Input(
                    "rectangle_initialized",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    default=False,
                    hidden=True,
                    pin=False,
                    sent=False,
                ),
                Choice(
                    "result_kind",
                    leader=Formula(
                        '"list" if set_by == "region" and set_by.areas == "each_one" '
                        'and (selected_variant(input) == "video" '
                        'or set_by.areas.size == "as_cropped") else "batch"'
                    ),
                    options=(
                        Option(
                            "list",
                            rows=(
                                Output(
                                    "result", TypeExpr.list_of(TypeExpr.variable("T")), preview=True
                                ),
                            ),
                        ),
                        Option(
                            "batch", rows=(Output("result", TypeExpr.variable("T"), preview=True),)
                        ),
                    ),
                ),
                Output("regions", _REGIONS, tooltip="Where each cut came from, in pixels."),
            ),
            search_terms=(
                "crop",
                "cut",
                "crop image",
                "crop mask",
                "crop video",
                "image",
                "mask",
                "video",
                "region",
                "box",
                "bbox",
                "bounding box",
                "detection",
                "segs",
                "crop to mask",
                "crop by bounding boxes",
                "inpaint crop",
            ),
        )
        return _with_comfy_rules(schema)

    @classmethod
    def execute(
        cls,
        *,
        input: SlotValue,
        set_by: Record,
        multiple_of: int = 1,
        result_kind: Record | None = None,
    ) -> Mapping[str, object]:
        kind = input.variant
        value: Any = input.value
        if kind == "video":
            value = bind_video_value(value, resolver_from_env())
            facts = effective_video_facts(value)
            width, height = int(cast(int, facts["width"])), int(cast(int, facts["height"]))
            frame_count = (
                int(cast(int, facts["frame_count"]))
                if facts["frame_count_kind"] == "header"
                else sum(1 for _ in iter_video_pixels(value))
            )
        else:
            frame_count, height, width, _ = media_dimensions(value, is_mask=(kind == "mask"))
        mask_out: object = ABSENT
        masks: Any = None
        if set_by.key == "region":
            return _crop_regions(cls, value, kind, set_by, width, height, frame_count, multiple_of)
        if set_by.key in ("rectangle", "edges"):
            names = RECTANGLE if set_by.key == "rectangle" else EDGES
            numbers = [float(cast(float, set_by.get(name, 0.0))) for name in names]
            unit = str(set_by.get("unit", "pixels"))
            boxes = [
                fit_box(
                    typed_box(set_by.key, unit, numbers, width, height), width, height, multiple_of
                )
            ]
        else:
            masks = materialize_image(set_by["mask"])
            masks = masks.reshape((-1, masks.shape[-2], masks.shape[-1]))
            masks = match_media_sizes(
                match_batch_counts(
                    [masks],
                    str(set_by.get("if_counts_differ", "repeat the last")),
                    count=frame_count,
                ),
                cast(Record | None, set_by.get("if_sizes_differ")),
                target_size=(height, width),
            )[0]
            found = [_mask_box(frame) for frame in _mask_frames(masks)]
            if all(box is None for box in found):
                choice = str(set_by.get("if_empty", "stop"))
                if choice == "skip":
                    return cls.outputs(
                        result_kind={"result": ABSENT}, regions=ABSENT, set_by={"mask": ABSENT}
                    )
                if choice != "whole":
                    raise ValueError("the mask is empty, so there is nothing to crop to")
                found = [(0, 0, width, height)]
            follow = cast(Record, set_by["box"])
            known = _filled(found)
            if follow.key != "follow" or len(known) == 1:
                known = [_union(known)]

            def shaped(box: Box) -> Box:
                return cast(
                    Box,
                    _shape_box(
                        box,
                        padding=int(cast(int, set_by.get("padding", 0))),
                        grow=float(cast(float, set_by.get("grow", 1.0))),
                        ratio=str(set_by.get("ratio", "free")),
                        width=width,
                        height=height,
                    ),
                )

            if len(known) > 1:
                boxes = follow_boxes(
                    [fit_box(shaped(box), width, height, 1) for box in known],
                    smoothing=float(cast(float, follow.get("smoothing", 0.5))),
                    width=width,
                    height=height,
                    multiple=multiple_of,
                )
            else:
                boxes = [fit_box(shaped(known[0]), width, height, multiple_of)]
        if kind == "video" and len(boxes) == 1:
            boxes = [_even_video_box(boxes[0], width, height)]
        if set_by.key == "mask":
            mask_out = _cut_media(masks, boxes, is_mask=True)
        if kind == "video":
            result = _crop_video(value, boxes)
        else:
            result = _cut_media(value, boxes, is_mask=(kind == "mask"))
        return cls.outputs(
            result_kind={"result": result},
            regions=Regions(
                tuple(
                    (RegionItem(_region(boxes[min(index, len(boxes) - 1)])),)
                    for index in range(frame_count)
                ),
                (height, width),
            ),
            set_by={"mask": mask_out} if set_by.key == "mask" else {},
        )


def _even_video_box(box: Box, width: int, height: int) -> Box:
    """The box a recorded video cut keeps: the engine moves its corner down to
    even pixels and evens its size, and a cut that evens to nothing keeps the
    whole frame, so the region says what was cut."""
    left, top, right, bottom = box
    x = min(left, width - 1) // 2 * 2
    y = min(top, height - 1) // 2 * 2
    w = min(right - left, width - x)
    h = min(bottom - top, height - y)
    if (x, y, w, h) == (0, 0, width, height):
        return (0, 0, width, height)
    w, h = w // 2 * 2, h // 2 * 2
    return (x, y, x + w, y + h) if w and h else (0, 0, width, height)


def _cut_windowed_video_images(images: Any, boxes: Sequence[Box]) -> Any:
    if not is_edited_media(images):
        return _cut(images, boxes)
    total = int(images.shape[0])
    channels = int(images.shape[3])
    first_left, first_top, first_right, first_bottom = boxes[0]
    box_w = first_right - first_left
    box_h = first_bottom - first_top
    same_size = all((b[2] - b[0]) == box_w and (b[3] - b[1]) == box_h for b in boxes)
    if not same_size:
        return _cut(materialize_image(images).detach().cpu().numpy(), boxes)
    frame_bytes = max(1, int(images.max_stage_frame_bytes))
    window_bytes = max(MEDIA_DEFAULT_WINDOW_BYTES, frame_bytes)
    chunk_size = max(1, MEDIA_DEFAULT_WINDOW_BYTES // frame_bytes)
    out: np.ndarray | None = None
    with open_media_window(images, max_window_bytes=window_bytes) as reader:
        for start in range(0, total, chunk_size):
            count = min(chunk_size, total - start)
            chunk = reader.read(start, count, normalize=False)
            if out is None:
                out = np.empty((total, box_h, box_w, channels), dtype=chunk.dtype)
            for local_idx in range(count):
                idx = start + local_idx
                left, top, right, bottom = boxes[min(idx, len(boxes) - 1)]
                out[idx] = chunk[local_idx, top:bottom, left:right, ...]
    return copy_media_semantics(
        images,
        out if out is not None else np.empty((0, box_h, box_w, channels), dtype=np.float32),
    )


def _crop_video(value: dict[str, object], boxes: Sequence[Box]) -> object:
    """One box is recorded on the video and cut when it is saved or decoded;
    a box per frame needs the frames."""
    if len(boxes) == 1:
        left, top, right, bottom = boxes[0]
        facts = effective_video_facts(value)
        if (left, top, right, bottom) == (0, 0, facts["width"], facts["height"]):
            return value
        edited = edit_video(
            value, {"crop": {"x": left, "y": top, "width": right - left, "height": bottom - top}}
        )
        if "components" not in value or value["edits"]:
            return edited
        # Record a lazy crop edit on EditedImage components or slice dense arrays in place.
        components = dict(cast("Mapping[str, object]", value["components"]))
        raw_images = components["images"]
        if is_edited_media(raw_images):
            cut_images: Any = record_media_edits(
                raw_images,
                (crop_edit(left, top, right - left, bottom - top),),
                is_mask=False,
            )
        else:
            cut_images = copy_media_semantics(
                raw_images,
                np.ascontiguousarray(cast(Any, raw_images)[:, top:bottom, left:right, ...]),
            )
        return assemble_video(
            cut_images,
            audio=components["audio"],
            fps=components["fps"],
            bit_depth=str(components["bit_depth"]),
            color_space="sRGB",
        )
    parts = disassemble_video(coerce_video(value), deferred=True)
    return assemble_video(
        _cut_windowed_video_images(parts["images"], boxes),
        audio=parts["audio"],
        fps=parts["fps"],
        bit_depth=str(parts["bit_depth"] or "auto"),
        color_space="sRGB",
    )


def _with_comfy_rules(schema: NodeSchema) -> NodeSchema:
    """ComfyUI workflows with a crop node open on Crop with their values."""
    target = schema.node_type

    def rectangle(
        inputs: Mapping[str, MappingSource], variant: str, output: str
    ) -> ReplacementCase:
        return ReplacementCase.build(
            target,
            inputs={
                "input": inputs["input"],
                "set_by.unit": MappingSource.constant("pixels"),
                **{f"set_by.{name}": inputs[name] for name in RECTANGLE},
            },
            outputs={"result_kind.result": output},
            slot_variants={"input": variant, "set_by": "rectangle", "result_kind": "batch"},
        )

    def copied(*names: str) -> dict[str, MappingSource]:
        return {name: MappingSource.copy(name) for name in names}

    def field(source: str, *path: str) -> MappingSource:
        return MappingSource.from_value(source, ValueTransform.field(*path))

    whole_edges = {
        "set_by.unit": MappingSource.constant("pixels"),
    }
    rules = (
        ReplacementRule(
            from_type="ImageCrop",
            cases=(
                rectangle(
                    {"input": MappingSource.copy("image"), **copied(*RECTANGLE)}, "image", "IMAGE"
                ),
            ),
            migration=ReplacementMigration(("image", "width", "height", "x", "y")),
        ),
        ReplacementRule(
            from_type="CropMask",
            cases=(
                rectangle(
                    {"input": MappingSource.copy("mask"), **copied(*RECTANGLE)}, "mask", "MASK"
                ),
            ),
            migration=ReplacementMigration(("mask", "x", "y", "width", "height")),
        ),
        ReplacementRule(
            from_type="ImageCropV2",
            cases=(
                ReplacementCase.build(
                    target,
                    when=ReplacementPredicate.input_connected("crop_region"),
                    inputs={
                        "input": MappingSource.copy("image"),
                        "set_by.regions": MappingSource.link("crop_region"),
                    },
                    outputs={"result_kind.result": "IMAGE"},
                    slot_variants={
                        "input": "image",
                        "set_by": "region",
                        "set_by.box": "steady",
                        "set_by.areas": "around_all",
                        "set_by.areas.size": "as_cropped",
                        "result_kind": "batch",
                    },
                ),
                rectangle(
                    {
                        "input": MappingSource.copy("image"),
                        **{name: field("crop_region", name) for name in RECTANGLE},
                    },
                    "image",
                    "IMAGE",
                ),
            ),
            migration=ReplacementMigration(("image", "crop_region")),
        ),
        ReplacementRule(
            from_type="VideoCrop",
            cases=(
                ReplacementCase.build(
                    target,
                    when=ReplacementPredicate.any_of(
                        ReplacementPredicate.not_(ReplacementPredicate.value_present("crop")),
                        ReplacementPredicate.value_equals(
                            "crop", {"crop": {"x": 0, "y": 0, "width": 0, "height": 0}}
                        ),
                    ),
                    inputs={"input": MappingSource.copy("video"), **whole_edges},
                    outputs={"result_kind.result": "video"},
                    slot_variants={"input": "video", "set_by": "edges", "result_kind": "batch"},
                ),
                rectangle(
                    {
                        "input": MappingSource.copy("video"),
                        **{name: field("crop", "crop", name) for name in RECTANGLE},
                    },
                    "video",
                    "video",
                ),
            ),
            migration=ReplacementMigration(("video", "crop")),
        ),
        ReplacementRule(
            from_type="ImageCropByMask",
            source_body=(Input("image", _IMAGE), Input("mask", _MASK), Output("image", _IMAGE)),
            migration=ReplacementMigration(("image", "mask")),
            cases=(
                ReplacementCase.build(
                    target,
                    nodes={
                        "binary": ReplacementNode("dinkster.image.adjust_mask"),
                        "info": ReplacementNode("dinkster.image.mask_info"),
                    },
                    inputs={
                        "input": MappingSource.copy("image"),
                        "binary:mask": MappingSource.copy("mask"),
                        "binary:threshold.level": MappingSource.constant(0.5),
                        "set_by.box.smoothing": MappingSource.constant(0.0),
                    },
                    links=(
                        ReplacementLink("binary:mask", "info:mask"),
                        ReplacementLink("info:region", "set_by.regions"),
                    ),
                    outputs={"result_kind.result": "image"},
                    slot_variants={
                        "input": "image",
                        "set_by": "region",
                        "set_by.areas": "around_all",
                        "set_by.areas.size": "as_cropped",
                        "set_by.box": "follow",
                        "result_kind": "batch",
                        "binary:threshold": "on",
                        "binary:snap": "off",
                    },
                ),
            ),
        ),
        ReplacementRule(
            from_type="CropByBBoxes",
            cases=tuple(
                ReplacementCase.build(
                    target,
                    when=ReplacementPredicate.value_equals("keep_aspect", True)
                    if fit == "pad"
                    else None,
                    inputs={
                        "input": MappingSource.copy("image"),
                        "set_by.regions": MappingSource.copy("bboxes"),
                        "set_by.padding": MappingSource.copy("padding"),
                        "set_by.areas.size.width": MappingSource.copy("output_width"),
                        "set_by.areas.size.height": MappingSource.copy("output_height"),
                        "set_by.areas.size.fit": MappingSource.constant(fit),
                        "set_by.box.smoothing": MappingSource.constant(0.0),
                    },
                    outputs={"result_kind.result": "IMAGE"},
                    slot_variants={
                        "input": "image",
                        "set_by": "region",
                        "set_by.box": "follow",
                        "set_by.areas": "around_all",
                        "set_by.areas.size": "set",
                        "result_kind": "batch",
                    },
                )
                for fit in ("pad", "stretch")
            ),
            migration=ReplacementMigration(
                ("image", "bboxes", "output_width", "output_height", "padding", "keep_aspect")
            ),
        ),
        ReplacementRule(
            from_type="BatchCropFromMask",
            source_body=(
                Input("original_images", _IMAGE),
                Input("masks", _MASK),
                Input(
                    "crop_size_mult",
                    _FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=10.0, step=0.001),
                ),
                Input(
                    "bbox_smooth_alpha",
                    _FLOAT,
                    default=0.5,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                ),
                Output("original_images", _IMAGE),
                Output("cropped_images", _IMAGE),
                Output("bboxes", _REGIONS),
                Output("width", _INT),
                Output("height", _INT),
            ),
            migration=ReplacementMigration(
                ("original_images", "masks", "crop_size_mult", "bbox_smooth_alpha")
            ),
            cases=(
                ReplacementCase.build(
                    target,
                    nodes={
                        "original": ReplacementNode("dinkster.image.info"),
                        "cropped": ReplacementNode("dinkster.image.info"),
                    },
                    inputs={
                        "original:image": MappingSource.copy("original_images"),
                        "set_by.mask": MappingSource.copy("masks"),
                        "set_by.grow": MappingSource.copy("crop_size_mult"),
                        "set_by.box.smoothing": MappingSource.copy("bbox_smooth_alpha"),
                        "set_by.if_sizes_differ.method": MappingSource.constant("bilinear"),
                        "set_by.if_sizes_differ.antialias": MappingSource.constant(False),
                        "set_by.if_sizes_differ.fit": MappingSource.constant("stretch"),
                    },
                    links=(
                        ReplacementLink("original:image", "input"),
                        ReplacementLink("result_kind.result", "cropped:image"),
                    ),
                    outputs={
                        "original:image": "original_images",
                        "result_kind.result": "cropped_images",
                        "regions": "bboxes",
                        "cropped:width": "width",
                        "cropped:height": "height",
                    },
                    slot_variants={
                        "input": "image",
                        "set_by": "mask",
                        "set_by.box": "follow",
                        "set_by.if_sizes_differ": "resize to the first",
                        "result_kind": "batch",
                    },
                    warning="With several frames, the crop box moves and sizes differently.",
                ),
            ),
        ),
        ReplacementRule(
            from_type="BatchCropFromMaskAdvanced",
            source_body=(
                Input("original_images", _IMAGE),
                Input("masks", _MASK),
                Input(
                    "crop_size_mult",
                    _FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=10.0, step=0.01),
                ),
                Input(
                    "bbox_smooth_alpha",
                    _FLOAT,
                    default=0.5,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                ),
                Output("original_images", _IMAGE),
                Output("cropped_images", _IMAGE),
                Output("cropped_masks", _MASK),
                Output("combined_crop_image", _IMAGE),
                Output("combined_crop_masks", _MASK),
                Output("bboxes", _REGIONS),
                Output("combined_bounding_box", _REGIONS),
                Output("bbox_width", _INT),
                Output("bbox_height", _INT),
            ),
            migration=ReplacementMigration(
                ("original_images", "masks", "crop_size_mult", "bbox_smooth_alpha")
            ),
            cases=tuple(
                ReplacementCase.build(
                    target,
                    when=(
                        ReplacementPredicate.any_of(
                            *(
                                ReplacementPredicate.output_connected(name)
                                for name in (
                                    "combined_crop_image",
                                    "combined_crop_masks",
                                    "combined_bounding_box",
                                )
                            )
                        )
                        if combined
                        else None
                    ),
                    nodes={
                        "original": ReplacementNode("dinkster.image.info"),
                        "cropped": ReplacementNode("dinkster.image.info"),
                    },
                    inputs={
                        "original:image": MappingSource.copy("original_images"),
                        "set_by.mask": MappingSource.copy("masks"),
                        "set_by.grow": MappingSource.copy("crop_size_mult"),
                        "set_by.box.smoothing": MappingSource.copy("bbox_smooth_alpha"),
                        "set_by.ratio": MappingSource.constant("1:1"),
                        "set_by.if_sizes_differ.method": MappingSource.constant("bilinear"),
                        "set_by.if_sizes_differ.antialias": MappingSource.constant(False),
                        "set_by.if_sizes_differ.fit": MappingSource.constant("stretch"),
                    },
                    links=(
                        ReplacementLink("original:image", "input"),
                        ReplacementLink("result_kind.result", "cropped:image"),
                    ),
                    outputs={
                        "original:image": "original_images",
                        "result_kind.result": "cropped_images",
                        "set_by.mask": "cropped_masks",
                        "regions": "bboxes",
                        "cropped:width": "bbox_width",
                        "cropped:height": "bbox_height",
                    },
                    slot_variants={
                        "input": "image",
                        "set_by": "mask",
                        "set_by.box": "follow",
                        "set_by.if_sizes_differ": "resize to the first",
                        "result_kind": "batch",
                    },
                    warning="With several frames, the crop box moves and sizes differently. "
                    "The square crop is not rounded up to a multiple of 16 pixels."
                    + (" The combined crop outputs are not kept." if combined else ""),
                )
                for combined in (True, False)
            ),
        ),
    )
    return replace(schema, replacements=rules)


__all__ = ["Crop"]
