"""Recorded video geometry, selection, timing and audio policies."""

from __future__ import annotations

import io
import math
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from typing import cast

from dinkster_api.v1 import (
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
    Note,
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
    ValueTransform,
    bind_video_value,
    edit_video,
    effective_video_facts,
    resolver_from_env,
    save_video_stream,
    video_from_source,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import VIDEO as _VIDEO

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


def _audio_input() -> Input:
    return Input(
        "audio",
        _COMBO,
        default="follow",
        widget=ComboWidget(("follow", "drop")),
        tooltip="Follow the pictures, or remove audio from the result.",
    )


class SelectVideoFrames(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.video.select_video_frames",
            display_name="Select video frames",
            category="video",
            description="Keep a half-open frame range. Invalid bounds or steps stop the run.",
            search_terms=("every nth", "video range", "skip frames"),
            body=(
                Input("video", _VIDEO),
                Input("start", _INT, default=0, widget=NumberWidget(min=0, step=1)),
                Choice(
                    "end",
                    default="rest",
                    options=(
                        Option("rest", label="rest of video"),
                        Option(
                            "frame",
                            label="stop before frame",
                            rows=(
                                Input("stop", _INT, default=1, widget=NumberWidget(min=1, step=1)),
                            ),
                        ),
                    ),
                ),
                Input("step", _INT, default=1, widget=NumberWidget(min=1, step=1)),
                Choice(
                    "timing",
                    default="preserve",
                    options=(
                        Option(
                            "preserve",
                            label="preserve timing",
                            rows=(_audio_input(),),
                            info="Keeps the selected span and frame timestamps, rebased to zero.",
                        ),
                        Option(
                            "pack",
                            label="pack frames",
                            rows=(Note("audio_removed", "Audio is removed."),),
                            info="Shortens the video at its recorded rate. Audio is removed.",
                        ),
                    ),
                ),
                Output("video", _VIDEO, preview=True),
            ),
        )

    @classmethod
    def execute(
        cls, *, video: object, start: int, end: Record, step: int, timing: Record
    ) -> Mapping[str, object]:
        value = bind_video_value(video, resolver_from_env())
        return cls.outputs(
            video=edit_video(
                value,
                {
                    "select_range": {
                        "start": start,
                        "stop": end.get("stop") if end.key == "frame" else None,
                        "step": step,
                        "timing": timing.key,
                        "audio": timing.get(
                            "audio", "follow" if timing.key == "preserve" else "drop"
                        ),
                    }
                },
            )
        )


class ReverseVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.video.reverse_video",
            display_name="Reverse video",
            category="video",
            description=(
                "Reverse frame intervals and optionally audio. "
                "Following audio requires a known duration."
            ),
            search_terms=("reverse frames", "backwards video"),
            body=(Input("video", _VIDEO), _audio_input(), Output("video", _VIDEO, preview=True)),
        )

    @classmethod
    def execute(cls, *, video: object, audio: str = "follow") -> Mapping[str, object]:
        return cls.outputs(
            video=edit_video(
                bind_video_value(video, resolver_from_env()), {"reverse": {"audio": audio}}
            )
        )


class RepeatVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.video.repeat_video",
            display_name="Repeat video",
            category="video",
            description="Repeat the clip or each frame without duplicating source pixels.",
            search_terms=("loop video", "repeat frames"),
            body=(
                Input("video", _VIDEO),
                Input("times", _INT, default=2, widget=NumberWidget(min=1, step=1)),
                Choice(
                    "order",
                    default="whole_clip",
                    options=(
                        Option(
                            "whole_clip",
                            label="whole clip",
                            rows=(_audio_input(),),
                            info="Repeats the visual cycle and its trimmed audio together.",
                        ),
                        Option(
                            "each_frame",
                            label="each frame",
                            rows=(Note("audio_removed", "Audio is removed."),),
                            info="Holds each frame for the repeat count. Audio is removed.",
                        ),
                    ),
                ),
                Output("video", _VIDEO, preview=True),
            ),
        )

    @classmethod
    def execute(cls, *, video: object, times: int, order: Record) -> Mapping[str, object]:
        return cls.outputs(
            video=edit_video(
                bind_video_value(video, resolver_from_env()),
                {
                    "repeat": {
                        "times": times,
                        "order": order.key,
                        "audio": order.get(
                            "audio", "follow" if order.key == "whole_clip" else "drop"
                        ),
                    }
                },
            )
        )


class ChangeVideoRate(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.video.change_video_rate",
            display_name="Change video rate",
            category="video",
            description="Set an exact rational rate by resampling or changing playback speed.",
            search_terms=("video fps", "frame rate", "resample video", "reinterpret fps"),
            body=(
                Input("video", _VIDEO),
                Input("numerator", _INT, default=24, widget=NumberWidget(min=1, step=1)),
                Input("denominator", _INT, default=1, widget=NumberWidget(min=1, step=1)),
                Choice(
                    "mode",
                    default="resample",
                    options=(
                        Option(
                            "resample",
                            label="preserve duration",
                            rows=(_audio_input(),),
                            info="Samples at the new rate while keeping the visual duration.",
                        ),
                        Option(
                            "reinterpret",
                            label="change speed",
                            rows=(Note("audio_removed", "Audio is removed."),),
                            info="Keeps frame count and changes playback speed. Audio is removed.",
                        ),
                    ),
                ),
                Output("video", _VIDEO, preview=True),
            ),
        )

    @classmethod
    def execute(
        cls, *, video: object, numerator: int, denominator: int, mode: Record
    ) -> Mapping[str, object]:
        for name, value in (("numerator", numerator), ("denominator", denominator)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if mode.key not in ("resample", "reinterpret"):
            raise ValueError("mode must be resample or reinterpret")
        return cls.outputs(
            video=edit_video(
                bind_video_value(video, resolver_from_env()),
                {
                    "resample_fps" if mode.key == "resample" else "reinterpret_fps": {
                        "fps": Fraction(numerator, denominator),
                        "audio": mode.get("audio", "follow" if mode.key == "resample" else "drop"),
                    }
                },
            )
        )


__all__ = [
    "ChangeVideoRate",
    "OrientVideo",
    "RepeatVideo",
    "ReverseVideo",
    "SelectVideoFrames",
    "TrimVideo",
]
