"""Read a video's recorded size and timing without decoding pictures."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    VIDEO_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    coerce_video,
    effective_video_facts,
)


class VideoInfo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.video.video_info",
            display_name="Video Info",
            category="video",
            search_terms=("video metadata", "video size", "VHS_VideoInfo"),
            body=(
                Input("video", TypeExpr.concrete(VIDEO_TYPE)),
                Output("fps", TypeExpr.concrete(CORE_FLOAT)),
                Output("frame_count", TypeExpr.concrete(CORE_INT), label="frame count"),
                Output("duration", TypeExpr.concrete(CORE_FLOAT)),
                Output("width", TypeExpr.concrete(CORE_INT)),
                Output("height", TypeExpr.concrete(CORE_INT)),
                Output("has_audio", TypeExpr.concrete(CORE_BOOLEAN), label="has audio"),
            ),
        )

    @classmethod
    def execute(cls, *, video: object) -> Mapping[str, object]:
        value = coerce_video(video)
        facts = effective_video_facts(value)
        if facts["fps"] is None or facts["duration"] is None or facts["frame_count"] is None:
            raise ValueError("This video has no recorded frame rate, length or frame count.")
        if "timeline" in value:
            from dinkster_api.v1 import timeline_render

            _, placements, _ = timeline_render.compile_timeline(value["timeline"])
            has_audio = any(
                placement.tracks and placement.tracks[-1]["kind"] == "Audio"
                for placement in placements
            )
        else:
            probe = cast(Mapping[str, object], value["probe"])
            components = cast(Mapping[str, object], value.get("components", {}))
            has_audio = (
                bool(probe["audio"])
                or components.get("audio") is not None
                or value.get("complete_audio") is not None
            )
        return cls.outputs(
            fps=float(cast(float, facts["fps"])),
            frame_count=int(cast(int, facts["frame_count"])),
            duration=float(cast(float, facts["duration"])),
            width=int(cast(int, facts["width"])),
            height=int(cast(int, facts["height"])),
            has_audio=has_audio,
        )
