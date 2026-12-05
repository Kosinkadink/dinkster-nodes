"""Trim Video: keep part of a video by time or by frames."""

from __future__ import annotations

import io
import math
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from typing import cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    VIDEO_TYPE,
    BooleanWidget,
    Choice,
    ComboWidget,
    CustomWidgetDescriptor,
    Editor,
    Formula,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    Row,
    Set,
    State,
    TypeExpr,
    ValueTransform,
    bind_video_value,
    edit_video,
    effective_video_facts,
    resolver_from_env,
    save_video_stream,
    video_from_source,
)

_VIDEO = TypeExpr.concrete(VIDEO_TYPE)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_INT = TypeExpr.concrete(CORE_INT)
_BOOLEAN = TypeExpr.concrete(CORE_BOOLEAN)
_COMBO = TypeExpr.concrete(CORE_COMBO)

_ROTATE_TURNS = {"0": 0, "90": 1, "180": 2, "270": 3}
_FLIP_AXES = {
    "none": (False, False),
    "horizontal": (True, False),
    "vertical": (False, True),
    "both": (True, True),
}


def _trim_video(
    video: object, start_time: float, duration: float, strict_duration: bool
) -> dict[str, object]:
    value = bind_video_value(video, resolver_from_env())
    if duration < 0:
        raise ValueError(f"the duration must be 0 or more, got {duration}")
    if start_time == 0 and duration == 0:
        return value
    source_duration = effective_video_facts(value)["duration"]
    if "components" in value and not value["edits"]:
        # Frames held in memory refuse a window past their end even when not strict.
        if float(cast(float, source_duration)) < start_time + duration:
            raise ValueError(
                f"Failed to trim video:\nSource duration: {float(cast(float, source_duration))}"
                f"\nStart time: {start_time}\nTarget duration: {duration}"
            )
        with io.BytesIO() as encoded:
            save_video_stream(value, encoded, container="mp4", source_components=True)
            value = video_from_source(encoded.getvalue())
    # The engine resolves each trim against what the trims before it kept.
    return edit_video(
        value,
        {
            "trim": {"start_time": start_time, "duration": duration},
            "strict_duration": strict_duration,
        },
    )


def frame_window(
    start_frame: int, frame_count: int, total: int | None, fps: Fraction, strict: bool
) -> tuple[float, float]:
    """A frame window in seconds. Not strict, a start past the end keeps the
    last frame and a count past the end keeps what is there, as ComfyUI's
    Crop Video (Temporal) does."""
    if not strict and total is not None:
        start_frame = min(start_frame, max(total - 1, 0))
        if frame_count:
            frame_count = min(frame_count, total - start_frame)
    return float(start_frame / fps), float(frame_count / fps)


class TrimVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.video.trim_video",
            display_name="Trim Video",
            category="video",
            description="Keep part of a video, by time or by frames.",
            search_terms=(
                "trim video",
                "trim video duration",
                "cut video",
                "skip first frames",
                "frame load cap",
                "start time",
                "video slice",
                "crop video temporal",
                "trim video advanced",
            ),
            body=(
                Input("video", _VIDEO),
                Editor(
                    "picture",
                    CustomWidgetDescriptor(
                        "TRIM",
                        {"unfolded": True, "fromInputs": True},
                        reads={"video": "video"},
                        writes={
                            "start_time": "unit.start_time",
                            "duration": "unit.duration",
                            "start_frame": "unit.start_frame",
                            "frame_count": "unit.frame_count",
                            "last_duration": "last_duration",
                            "last_fps": "last_fps",
                        },
                    ),
                ),
                Choice(
                    "unit",
                    options=(
                        Option(
                            "time",
                            rows=(
                                Row(
                                    rows=(
                                        Input(
                                            "start_time",
                                            _FLOAT,
                                            default=0.0,
                                            widget=NumberWidget(min=-1e5, max=1e5, step=0.01),
                                            tooltip="Start time in seconds",
                                        ),
                                        Input(
                                            "duration",
                                            _FLOAT,
                                            default=0.0,
                                            widget=NumberWidget(min=0.0, step=0.01),
                                            tooltip="Duration in seconds, or 0 for the rest "
                                            "of the video",
                                        ),
                                    )
                                ),
                            ),
                        ),
                        Option(
                            "frames",
                            # One field per line: "frame count" does not fit half a node's width.
                            rows=(
                                Input(
                                    "start_frame",
                                    _INT,
                                    default=0,
                                    widget=NumberWidget(min=0, max=10_000_000, step=1),
                                    tooltip="The first frame kept, counting from 0",
                                ),
                                Input(
                                    "frame_count",
                                    _INT,
                                    default=0,
                                    widget=NumberWidget(min=0, max=10_000_000, step=1),
                                    tooltip="Frames kept, or 0 for the rest of the video",
                                ),
                            ),
                        ),
                    ),
                    default="time",
                    # Switching the unit keeps the window, counted at the rate the last run saw.
                    on_edit=tuple(
                        Set(
                            field,
                            Formula(
                                f"({value}) if previous(unit) != unit and unit == '{to}' "
                                f"else {field}"
                            ),
                        )
                        for to, field, value in (
                            (
                                "frames",
                                "unit.start_frame",
                                "max(0, round(unit.start_time * last_fps))",
                            ),
                            ("frames", "unit.frame_count", "round(unit.duration * last_fps)"),
                            ("time", "unit.start_time", "unit.start_frame / last_fps"),
                            ("time", "unit.duration", "unit.frame_count / last_fps"),
                        )
                    ),
                ),
                Input(
                    "strict_duration",
                    _BOOLEAN,
                    default=False,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                    tooltip="Stop the run when the video is too short for the window.",
                ),
                State("last_duration", _FLOAT, part_of_run=False),
                State("last_fps", _FLOAT, part_of_run=False),
                Output("video", _VIDEO, preview=True),
            ),
        )
        return _with_comfy_rules(schema)

    @classmethod
    def execute(
        cls, *, video: object, unit: Record, strict_duration: bool = False
    ) -> Mapping[str, object]:
        if unit.key != "frames":
            return cls.outputs(
                video=_trim_video(
                    video,
                    float(cast(float, unit.get("start_time", 0.0))),
                    float(cast(float, unit.get("duration", 0.0))),
                    strict_duration,
                )
            )
        value = bind_video_value(video, resolver_from_env())
        facts = effective_video_facts(value)
        fps = cast("Fraction | None", facts["fps"])
        if fps is None:
            raise ValueError("the video has no frame rate, so it cannot be trimmed by frames")
        duration = cast("Fraction | None", facts["duration"])
        total = None if duration is None else math.floor(duration * fps + Fraction(1, 2))
        start_time, length = frame_window(
            int(cast(int, unit.get("start_frame", 0))),
            int(cast(int, unit.get("frame_count", 0))),
            total,
            Fraction(fps),
            strict_duration,
        )
        return cls.outputs(video=_trim_video(value, start_time, length, strict_duration))


def _with_comfy_rules(schema: NodeSchema) -> NodeSchema:
    """ComfyUI workflows with a trim node open on Trim Video with their values."""
    target = schema.node_type

    def by_time(start: MappingSource, duration: MappingSource) -> ReplacementCase:
        return ReplacementCase.build(
            target,
            inputs={
                "video": MappingSource.copy("video"),
                "unit.start_time": start,
                "unit.duration": duration,
                "strict_duration": MappingSource.copy("strict_duration"),
            },
            outputs={"video": "video"},
            slot_variants={"unit": "time"},
        )

    def window(name: str) -> MappingSource:
        return MappingSource.from_value("trim", ValueTransform.field("trim", name))

    rules = (
        ReplacementRule(
            from_type="Video Slice",
            cases=(by_time(MappingSource.copy("start_time"), MappingSource.copy("duration")),),
            migration=ReplacementMigration(("video", "start_time", "duration", "strict_duration")),
        ),
        ReplacementRule(
            from_type="VideoTrim",
            cases=(by_time(window("start_time"), window("duration")),),
            migration=ReplacementMigration(("video", "trim", "strict_duration")),
        ),
        ReplacementRule(
            from_type="VideoTemporalCrop",
            cases=(
                ReplacementCase.build(
                    target,
                    inputs={
                        "video": MappingSource.copy("video"),
                        "unit.start_frame": MappingSource.copy("start_frame"),
                        "unit.frame_count": MappingSource.copy("length"),
                    },
                    outputs={"video": "video"},
                    slot_variants={"unit": "frames"},
                ),
            ),
            migration=ReplacementMigration(("video", "start_frame", "length")),
        ),
    )
    return replace(schema, replacements=rules)


class OrientVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.video.orient_video",
            display_name="Orient Video",
            category="video",
            description=(
                "Flip or quarter-turn a video without re-encoding or changing its timing and audio."
            ),
            search_terms=(
                "flip video",
                "rotate video",
                "orient video",
                "mirror video",
                "quarter turn",
                "transpose video",
            ),
            body=(
                Input("video", _VIDEO),
                Input(
                    "rotate",
                    _COMBO,
                    default="0",
                    widget=ComboWidget(("0", "90", "180", "270")),
                    tooltip="Clockwise quarter turn in degrees.",
                ),
                Input(
                    "flip",
                    _COMBO,
                    default="none",
                    widget=ComboWidget(("none", "horizontal", "vertical", "both")),
                    tooltip="Mirror the video horizontally, vertically, or both before rotation.",
                ),
                Output("video", _VIDEO, preview=True),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        video: object,
        rotate: str = "0",
        flip: str = "none",
    ) -> Mapping[str, object]:
        if rotate not in _ROTATE_TURNS:
            raise ValueError(f"rotate must be one of 0, 90, 180, 270; got {rotate!r}")
        if flip not in _FLIP_AXES:
            raise ValueError(f"flip must be one of none, horizontal, vertical, both; got {flip!r}")
        value = bind_video_value(video, resolver_from_env())
        horizontal, vertical = _FLIP_AXES[flip]
        if horizontal or vertical:
            value = edit_video(value, {"flip": {"horizontal": horizontal, "vertical": vertical}})
        clockwise = _ROTATE_TURNS[rotate]
        if clockwise:
            value = edit_video(value, {"rotate_90": {"clockwise": clockwise}})
        return cls.outputs(video=value)


__all__ = ["OrientVideo", "TrimVideo"]
