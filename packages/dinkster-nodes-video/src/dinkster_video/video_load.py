"""Load a chosen video with optional demand-aware frame extraction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    VIDEO_TYPE,
    AssetRef,
    AssetWidget,
    Choice,
    FileReader,
    Input,
    LocalAssetRef,
    MappingSource,
    Node,
    NodeSchema,
    Option,
    Output,
    OutputRepresents,
    Record,
    ReplacementCase,
    ReplacementRule,
    SourceFilenameSpec,
    TypeExpr,
    admit_video_source,
    coerce_video,
)

from .video_frames import frame_estimates, frame_outputs, window_outputs, window_rows


class LoadVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.video.load_video",
            display_name="Load Video",
            category="video",
            derived=frame_estimates("file", "frames."),
            search_terms=("video file", "VHS_LoadVideo", "VHS_LoadVideoPath", "LoadVideo"),
            body=(
                Input(
                    "file",
                    TypeExpr.union(ASSET_TYPE, VIDEO_TYPE),
                    widget=AssetWidget(kind="media/video", accept=("video/*",), allow_upload=True),
                    source_filename=SourceFilenameSpec("media/video", "input"),
                    file_reader=FileReader("dinkster.video.load_video", "file", "video"),
                ),
                Choice(
                    "frames",
                    default="off",
                    options=(
                        Option("off", rows=()),
                        Option(
                            "on",
                            rows=(
                                *window_rows("file"),
                                *frame_outputs(),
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
            replacements=(
                ReplacementRule(
                    from_type="LoadVideo",
                    cases=(
                        ReplacementCase.build(
                            "dinkster.video.load_video",
                            slot_variants={"frames": "off"},
                            inputs={"file": MappingSource.copy("file")},
                            outputs={"video": "VIDEO"},
                        ),
                    ),
                ),
            ),
        )
        return schema

    @classmethod
    def execute(cls, *, file: object, frames: Record | None = None) -> Mapping[str, object]:
        if isinstance(file, Mapping):
            value = coerce_video(cast(Mapping[str, object], file))
        elif isinstance(file, (AssetRef, LocalAssetRef)):
            value = admit_video_source(file)
        else:
            raise TypeError("file must be an AssetRef or LocalAssetRef, or a VIDEO")
        if frames is None or frames.key == "off":
            return cls.outputs(video=value)
        outputs = window_outputs(
            value,
            start_frame=cast(int, frames.get("start_frame", 0)),
            frame_count=cast(int, frames.get("frame_count", 0)),
            pick=cast(Record | None, frames.get("pick")),
            fps=cast(float, frames.get("fps", 0.0)),
            width=cast(int, frames.get("width", 0)),
            height=cast(int, frames.get("height", 0)),
            fit_to=cast(str, frames.get("fit_to", "nothing")),
            size_multiple=cast(int, frames.get("size_multiple", 8)),
            frame_step=cast(int, frames.get("frame_step", 4)),
            frame_extra=cast(int, frames.get("frame_extra", 1)),
            output_prefix="frames.",
        )
        video = outputs.pop("video", None)
        result: dict[str, object] = {"frames": outputs}
        if video is not None:
            result["video"] = video
        return cls.outputs(**result)
