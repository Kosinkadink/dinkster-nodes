"""Load a chosen video with optional demand-aware frame extraction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dinkster_api.v1 import (
    VIDEO_TYPE,
    Choice,
    CustomWidgetDescriptor,
    Editor,
    Formula,
    Node,
    NodeSchema,
    Note,
    Option,
    Output,
    OutputRepresents,
    Record,
    TypeExpr,
    Use,
    coerce_video,
    effective_video_facts,
)

from dinkster_media.image.crop import (
    CROP_FIELDS,
    crop_controls,
    crop_video,
    even_video_box,
    manual_crop_box,
)

from .video_edits import TRIM_FIELDS, trim_controls, trim_video
from .video_frames import (
    FRAME_PARAMS,
    SELECTION_FIELDS,
    frame_estimates,
    frame_outputs,
    window_rows,
)
from .video_load import load_frames, load_source, video_file


class LoadVideoPreview(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        outputs = frame_outputs(edited=True)
        pins = tuple(Use(row.id) for row in outputs if isinstance(row, Output))
        cut_frames = Formula(
            "min(max(1, frames(file) - unit.start_frame), "
            "unit.frame_count if unit.frame_count > 0 else frames(file)) "
            "if unit == 'frames' else "
            "frames(file) if unit.start_time == 0 and unit.duration == 0 else "
            "ceil(fps(file) * min(duration(file), "
            "-unit.start_time if unit.start_time < 0 else "
            "max(0, duration(file) - unit.start_time), "
            "unit.duration if unit.duration > 0 else duration(file)))"
        )
        schema = NodeSchema(
            node_type="dinkster.video.load_video_preview",
            display_name="Load Video (Preview)",
            category="video",
            derived={"cut_frames": cut_frames, **frame_estimates("file", "frames.", edited=True)},
            search_terms=("trim", "crop", "sampling"),
            body=(
                video_file(),
                Editor(
                    "picture",
                    CustomWidgetDescriptor(
                        "TRIM",
                        {
                            "unfolded": True,
                            "fromInputs": True,
                            "videoEdits": True,
                            "singleRange": True,
                            "editSwitches": ["crop", "frames"],
                            **FRAME_PARAMS,
                        },
                        reads={
                            "video": "file",
                            **{f"frames.{name}": f"frames.{name}" for name in SELECTION_FIELDS},
                        },
                        writes={
                            **TRIM_FIELDS,
                            **{part: f"crop.{field}" for part, field in CROP_FIELDS.items()},
                        },
                    ),
                ),
                Note(
                    "selection",
                    Formula(
                        "str(cut_frames) + ' source, ' + str(fitted_frame_count) + "
                        "' kept at ' + fixed(selected_fps, 2) + ' fps'"
                    ),
                    unknown="Kept frames and rate available after running",
                    visible=Formula("frames == 'on'"),
                ),
                *trim_controls(label="Trim"),
                Choice(
                    "crop",
                    required=False,
                    label="Crop",
                    options=(
                        Option("off"),
                        Option("on", rows=crop_controls()),
                    ),
                ),
                Choice(
                    "frames",
                    label="Frame Selection",
                    default="off",
                    shared=outputs,
                    options=(
                        # Saved whole-file graphs have no nested load_as selection.
                        Option("off", rows=(Use("load_as", required=False, default=None), *pins)),
                        Option(
                            "on",
                            rows=(
                                *window_rows("file", edited=True),
                                Use("load_as"),
                                *pins,
                            ),
                        ),
                    ),
                ),
                Output(
                    "video",
                    TypeExpr.concrete(VIDEO_TYPE),
                    preview=True,
                    represents=OutputRepresents(input="file", rendition="video"),
                ),
            ),
        )
        return schema

    @classmethod
    def execute(
        cls,
        *,
        file: object,
        frames: Record | None = None,
        unit: Record | None = None,
        strict_duration: bool = False,
        crop: Record | None = None,
    ) -> Mapping[str, object]:
        value = load_source(file)
        if unit is not None:
            by_frame = unit.key == "frames"
            start = unit.get("start_frame" if by_frame else "start_time", 0)
            length = unit.get("frame_count" if by_frame else "duration", 0)
            facts = effective_video_facts(value)
            extent = facts["frame_count" if by_frame else "duration"]
            if by_frame and facts["frame_count_kind"] == "estimated":
                extent = None
            if start or (length and (extent is None or length != float(cast(float, extent)))):
                value = trim_video(value, unit, strict_duration)
        if crop is not None and crop.key == "on":
            facts = effective_video_facts(value)
            width, height = cast(int, facts["width"]), cast(int, facts["height"])
            box = manual_crop_box(
                cast(Record, crop["set_by"]), width, height, cast(int, crop.get("multiple_of", 1))
            )
            value = coerce_video(crop_video(value, [even_video_box(box, width, height)]))
        return cls.outputs(
            **load_frames(value, frames if frames is not None else Record("off", {}), edited=True)
        )
