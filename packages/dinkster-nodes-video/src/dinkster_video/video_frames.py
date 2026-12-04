"""One lazy frame window for selected files and videos received over a wire."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dinkster_api.v1 import (
    ABSENT,
    AUDIO_TYPE,
    CORE_FLOAT,
    CORE_INT,
    IMAGE_TYPE,
    VIDEO_TYPE,
    Choice,
    CustomWidgetDescriptor,
    Editor,
    Formula,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeExpr,
    Use,
    bind_video_value,
    coerce_video,
    disassemble_video,
    edit_video,
    effective_video_facts,
    needed_outputs,
    report_log,
    resolver_from_env,
)

_INT = TypeExpr.concrete(CORE_INT)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_VIDEO = TypeExpr.concrete(VIDEO_TYPE)


def warn_estimated_timing(facts: Mapping[str, object]) -> None:
    if facts["frame_count_kind"] == "estimated":
        report_log(
            "warning",
            "Frame count and duration are estimated and may be slightly off.",
            data={"code": "video.estimated_timing"},
        )


def window_rows(source: str) -> tuple[Section, Editor]:
    return (
        Section(
            "window",
            label="Window",
            rows=(
                Input(
                    "start_frame",
                    _INT,
                    default=0,
                    label="start frame",
                    automatic=Formula("0"),
                    widget=NumberWidget(min=0, step=1),
                ),
                Input(
                    "frame_count",
                    _INT,
                    default=0,
                    label="frame count",
                    automatic_fallback_safe=True,
                    automatic=Formula(
                        f"ceil(max(0, ceil(frames({source}) * "
                        f"(fps if fps > 0 else fps({source})) / fps({source})) - start_frame) / "
                        "(pick.nth if pick == 'every-nth' else 1))"
                    ),
                    widget=NumberWidget(min=0, step=1),
                ),
                Choice(
                    "pick",
                    shared=(Input("count", _INT, default=1, widget=NumberWidget(min=1, step=1)),),
                    options=(
                        Option(
                            "every-nth",
                            label="every nth",
                            rows=(
                                Input("nth", _INT, default=1, widget=NumberWidget(min=1, step=1)),
                            ),
                        ),
                        Option("evenly-spaced", label="evenly spaced", rows=(Use("count"),)),
                        Option(
                            "random",
                            rows=(
                                Use("count"),
                                Input(
                                    "seed",
                                    _INT,
                                    default=0,
                                    seed=True,
                                    widget=NumberWidget(min=0, max=4294967295, step=1),
                                ),
                            ),
                        ),
                    ),
                ),
                Input(
                    "fps",
                    _FLOAT,
                    default=0.0,
                    automatic=Formula(f"fps({source})"),
                    automatic_fallback_safe=True,
                    widget=NumberWidget(min=0.0, max=1000.0, step=0.01),
                ),
                Input(
                    "width",
                    _INT,
                    default=0,
                    automatic=Formula(f"width({source})"),
                    automatic_fallback_safe=True,
                    widget=NumberWidget(min=0, max=16384, step=2),
                ),
                Input(
                    "height",
                    _INT,
                    default=0,
                    automatic=Formula(f"height({source})"),
                    automatic_fallback_safe=True,
                    widget=NumberWidget(min=0, max=16384, step=2),
                ),
            ),
        ),
        Editor(
            "picture",
            CustomWidgetDescriptor(
                "VIDEO_FRAMES",
                reads={
                    "video": source,
                    **{
                        name: name
                        for name in (
                            "start_frame",
                            "frame_count",
                            "pick",
                            "pick.nth",
                            "pick.count",
                            "pick.seed",
                            "fps",
                            "width",
                            "height",
                        )
                    },
                },
            ),
        ),
    )


def frame_outputs(*, visible: bool | Formula = True) -> tuple[Output, ...]:
    return (
        Output("images", TypeExpr.concrete(IMAGE_TYPE), visible=visible),
        Output("audio", TypeExpr.concrete(AUDIO_TYPE), optional=True, visible=visible),
        Output("fps", _FLOAT, visible=visible),
        Output("frame_count", _INT, label="frame count", visible=visible),
    )


def window_outputs(
    video: object,
    *,
    start_frame: int = 0,
    frame_count: int = 0,
    pick: Record | None = None,
    fps: float = 0.0,
    width: int = 0,
    height: int = 0,
    output_prefix: str = "",
) -> dict[str, object]:
    value = coerce_video(video)
    selection = (
        {"kind": pick.key, **dict(pick)} if pick is not None else {"kind": "every-nth", "nth": 1}
    )
    source_count = frame_count
    if selection["kind"] == "every-nth":
        source_count *= cast(int, selection.get("nth", 1))
    facts = effective_video_facts(value)
    if (
        start_frame
        or (source_count and source_count != facts["frame_count"])
        or (fps and fps != facts["fps"])
        or selection != {"kind": "every-nth", "nth": 1}
    ):
        value = edit_video(
            value,
            {
                "frames": {
                    "start_frame": start_frame,
                    "frame_count": source_count,
                    "pick": selection,
                    "fps": fps,
                }
            },
        )
        facts = effective_video_facts(value)
    if (width and width != facts["width"]) or (height and height != facts["height"]):
        source_width = cast(int, facts["width"])
        source_height = cast(int, facts["height"])
        out_width = width or max(2, round(source_width * height / source_height / 2) * 2)
        out_height = height or max(2, round(source_height * width / source_width / 2) * 2)
        value = edit_video(
            value,
            {
                "scale": {
                    "width": out_width,
                    "height": out_height,
                    "fit": "crop" if width and height else "stretch",
                    "interpolation": "bilinear",
                }
            },
        )
    needed = needed_outputs()
    requested = (
        {"video", "images", "audio", "fps", "frame_count"}
        if needed is None
        else {name.removeprefix(output_prefix) for name in needed}
    )
    result: dict[str, object] = {}
    if "video" in requested:
        result["video"] = value
    if requested & {"images", "audio"}:
        bound = bind_video_value(
            value, resolver_from_env(), for_audio_extraction="audio" in requested
        )
        components = disassemble_video(bound, images="images" in requested)
        if "images" in requested:
            result["images"] = components["images"]
        if "audio" in requested:
            result["audio"] = components["audio"] if components["audio"] is not None else ABSENT
        facts = {**facts, "fps": components["fps"], "frame_count": components["frame_count"]}
    if "images" not in requested:
        warn_estimated_timing(facts)
    if "fps" in requested:
        if facts["fps"] is None:
            raise ValueError("This video has no recorded frame rate.")
        result["fps"] = float(cast(float, facts["fps"]))
    if "frame_count" in requested:
        if facts["frame_count"] is None:
            raise ValueError("This video has no recorded frame count.")
        result["frame_count"] = int(cast(int, facts["frame_count"]))
    return result


class GetVideoFrames(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.video.get_video_frames",
            display_name="Get Video Frames",
            category="video",
            search_terms=("video to images", "GetVideoComponents", "SampleVideoFrame"),
            body=(
                Input("video", _VIDEO),
                *window_rows("video"),
                Output("video", _VIDEO),
                *frame_outputs(),
            ),
            replacements=(
                ReplacementRule(
                    from_type="GetVideoComponents",
                    cases=(
                        ReplacementCase.build(
                            "dinkster.video.get_video_frames",
                            nodes={"info": ReplacementNode.build("dinkster.video.video_info")},
                            slot_variants={"pick": "every-nth"},
                            inputs={"video": MappingSource.copy("video")},
                            links=(ReplacementLink("video", "info:video"),),
                            outputs={
                                **{name: name for name in ("images", "audio", "fps")},
                                "info:bit_depth": "bit_depth",
                                "info:color_space": "color_space",
                            },
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="VideoFrameSample",
                    cases=(
                        ReplacementCase.build(
                            "dinkster.video.get_video_frames",
                            when=ReplacementPredicate.value_equals("strategy", "head"),
                            slot_variants={"pick": "every-nth"},
                            inputs={
                                "video": MappingSource.copy("video"),
                                "frame_count": MappingSource.copy("num_frames"),
                            },
                            outputs={"video": "video"},
                        ),
                        *(
                            ReplacementCase.build(
                                "dinkster.video.get_video_frames",
                                when=ReplacementPredicate.all_of(
                                    ReplacementPredicate.value_equals("strategy", "tail"),
                                    ReplacementPredicate.input_connected("num_frames"),
                                )
                                if wired
                                else ReplacementPredicate.value_equals("strategy", "tail"),
                                slot_variants={"pick": "every-nth", "window:pick": "every-nth"},
                                nodes={
                                    "window": ReplacementNode.build(
                                        "dinkster.video.get_video_frames"
                                    ),
                                    "start": ReplacementNode.build(
                                        "dinkster.utilities.math_expression"
                                    ),
                                    **(
                                        {}
                                        if wired
                                        else {
                                            "count": ReplacementNode.build(
                                                "dinkster.utilities.primitive_int"
                                            )
                                        }
                                    ),
                                },
                                inputs={
                                    "video": MappingSource.copy("video"),
                                    "start:expression": MappingSource.constant("max(0, a - b)"),
                                    **(
                                        {}
                                        if wired
                                        else {"count:value": MappingSource.from_value("num_frames")}
                                    ),
                                },
                                input_families={
                                    "start:values": InputFamilyMapping.from_members(
                                        InputFamilyMember.build("a", inputs={}),
                                        InputFamilyMember.build(
                                            "b",
                                            inputs={"value": MappingSource.link("num_frames")}
                                            if wired
                                            else {},
                                        ),
                                    )
                                },
                                links=(
                                    ReplacementLink("video", "window:video"),
                                    ReplacementLink("frame_count", "start:values.a"),
                                    ReplacementLink("start:INT", "window:start_frame"),
                                    *(
                                        ()
                                        if wired
                                        else (ReplacementLink("count:INT", "start:values.b"),)
                                    ),
                                ),
                                outputs={"window:video": "video"},
                            )
                            for wired in (True, False)
                        ),
                        *(
                            ReplacementCase.build(
                                "dinkster.video.get_video_frames",
                                when=ReplacementPredicate.value_equals("strategy", "random")
                                if strategy == "random"
                                else None,
                                slot_variants={"pick": "every-nth", "window:pick": strategy},
                                nodes={
                                    "window": ReplacementNode.build(
                                        "dinkster.video.get_video_frames"
                                    ),
                                    "assembled": ReplacementNode.build(
                                        "dinkster.video.create_video"
                                    ),
                                },
                                inputs={
                                    "video": MappingSource.copy("video"),
                                    "window:pick.count": MappingSource.copy("num_frames"),
                                    **(
                                        {"window:pick.seed": MappingSource.copy("seed")}
                                        if strategy == "random"
                                        else {}
                                    ),
                                },
                                links=(
                                    ReplacementLink("video", "window:video"),
                                    ReplacementLink("window:images", "assembled:images"),
                                    ReplacementLink("fps", "assembled:fps"),
                                ),
                                outputs={"assembled:video": "video"},
                            )
                            for strategy in ("random", "evenly-spaced")
                        ),
                    ),
                    migration=ReplacementMigration(("num_frames", "strategy", "seed")),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        video: object,
        start_frame: int = 0,
        frame_count: int = 0,
        pick: Record | None = None,
        fps: float = 0.0,
        width: int = 0,
        height: int = 0,
    ) -> Mapping[str, object]:
        return cls.outputs(
            **window_outputs(
                video,
                start_frame=start_frame,
                frame_count=frame_count,
                pick=pick,
                fps=fps,
                width=width,
                height=height,
            )
        )
