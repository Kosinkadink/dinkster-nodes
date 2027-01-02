"""One lazy frame window for selected files and videos received over a wire."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    ABSENT,
    AUDIO_TYPE,
    CORE_COMBO,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    Choice,
    ComboWidget,
    CustomWidgetDescriptor,
    Editor,
    Formula,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    Node,
    NodeSchema,
    NumberChain,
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
    Set,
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
from dinkster_pack_helpers.batch_resize import RESIZE_METHODS
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import VIDEO as _VIDEO
from dinkster_pack_helpers.latent_scale import encoded_latent
from dinkster_pack_helpers.vae_encode import encode_images

# Size multiple, frame step and frame extra; also sent to the before-run picture.
FIT_RULES = {
    "nothing": (1, 1, 0),
    "AnimateDiff": (8, 1, 0),
    "Mochi": (16, 6, 1),
    "LTXV": (32, 8, 1),
    "Hunyuan": (16, 4, 1),
    "Cosmos": (16, 8, 1),
    "Wan": (8, 4, 1),
    "MiniMax H3": (32, 17, 5),
}


def fit_rows(*, edited: bool) -> tuple[Choice, ...]:
    rows = (
        Input(
            "size_multiple",
            _INT,
            default=8,
            label="size multiple",
            widget=NumberWidget(min=1, step=1),
            tooltip="Round width and height to the nearest multiple of this number, halves up.",
        ),
        Input(
            "frame_step",
            _INT,
            default=4,
            label="frame step",
            widget=NumberWidget(min=1, step=1),
            on_edit=(Set("frame_extra", Formula("min(frame_extra, frame_step - 1)")),),
            tooltip="Keep a frame count that is a multiple of this number plus frame extra.",
        ),
        Input(
            "frame_extra",
            _INT,
            default=1,
            label="frame extra",
            widget=NumberWidget(min=0, max=Formula("frame_step - 1"), step=1),
            tooltip="Add this number to a multiple of frame step to get the kept frame count.",
        ),
    )
    return (
        Choice(
            "fit_to",
            label="model fit" if edited else "fit to",
            default="nothing",
            tooltip="Rounds size to the nearest multiple (halves up) and cuts frames from the end.",
            on_edit=tuple(
                Set(
                    f"fit_to.{row.id}",
                    Formula(
                        "".join(
                            f"{rule[index]} if fit_to == 'custom' "
                            f"and previous(fit_to) == '{name}' else "
                            for name, rule in FIT_RULES.items()
                            if name != "nothing"
                        )
                        + f"fit_to.{row.id}"
                    ),
                )
                for index, row in enumerate(rows)
            ),
            options=(
                *(
                    Option(
                        name,
                        info=(
                            "Size and frame count are left as they are."
                            if name == "nothing"
                            else f"Size to a multiple of {multiple}."
                            + (f" Frames: {step}n + {extra}." if step > 1 else "")
                        ),
                    )
                    for name, (multiple, step, extra) in FIT_RULES.items()
                ),
                Option(
                    "custom", rows=rows, info="Set the size multiple and the frame rule yourself."
                ),
            ),
        ),
    )


def warn_estimated_timing(facts: Mapping[str, object]) -> None:
    if facts["frame_count_kind"] == "estimated":
        report_log(
            "warning",
            "Frame count and duration are estimated and may be slightly off.",
            data={"code": "video.estimated_timing"},
        )


SELECTION_FIELDS = (
    "pick",
    "pick.nth",
    "pick.count",
    "pick.seed",
    "fps",
    "width",
    "height",
    "fit_to",
    "fit_to.size_multiple",
    "fit_to.frame_step",
    "fit_to.frame_extra",
)
FRAME_PARAMS: dict[str, Any] = {"fit_rules": {name: list(rule) for name, rule in FIT_RULES.items()}}


def fitted_size(source: str) -> tuple[str, str]:
    fitted_width = (
        f"floor((width if width > 0 else width({source}) * height / height({source}) "
        f"if height > 0 else width({source})) / fit_multiple + 0.5) * fit_multiple"
    )
    fitted_height = (
        f"floor((height if height > 0 else height({source}) * width / width({source}) "
        f"if width > 0 else height({source})) / fit_multiple + 0.5) * fit_multiple"
    )
    return fitted_width, fitted_height


def window_rows(
    source: str, *, edited: bool = False
) -> tuple[Section | Input | Choice | Editor, ...]:
    fitted_width, fitted_height = fitted_size(source)
    window = (
        Input(
            "start_frame",
            _INT,
            default=0,
            label="start frame",
            tooltip="First frame to consider after converting to the chosen fps. Count from 0.",
            automatic=Formula("0"),
            widget=NumberWidget(min=0, step=1),
        ),
        Input(
            "frame_count",
            _INT,
            default=0,
            label="frame count",
            tooltip=(
                "Use 0 for the rest. Every nth counts kept frames. Random and evenly spaced "
                "pick from this many frames starting at the start frame."
            ),
            automatic_fallback_safe=True,
            automatic=Formula(
                f"ceil(max(0, ceil(frames({source}) * "
                f"(fps if fps > 0 else fps({source})) / fps({source})) - start_frame) / "
                "(pick.nth if pick == 'every-nth' else 1))"
            ),
            widget=NumberWidget(min=0, step=1),
        ),
    )
    selection = (
        Choice(
            "pick",
            default="every-frame",
            shared=(Input("count", _INT, default=1, widget=NumberWidget(min=1, step=1)),),
            options=(
                Option("every-frame", label="every frame"),
                Option(
                    "every-nth",
                    label="every nth",
                    rows=(Input("nth", _INT, default=2, widget=NumberWidget(min=1, step=1)),),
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
        *(
            (
                Input(
                    "max_output_frames",
                    _INT,
                    label="Max output frames",
                    tooltip=(
                        "Limit how many frames to keep after trimming. Random and evenly spaced "
                        "still sample across the full trim. Use 0 for no limit."
                    ),
                    default=0,
                    required=False,
                    widget=NumberWidget(min=0, step=1, special={0: "unlimited"}),
                ),
            )
            if edited
            else ()
        ),
        Input(
            "fps",
            _FLOAT,
            default=0.0,
            tooltip="Resample before picking frames. Use 0 to keep the source frame rate.",
            # Match a wired edit: a positive rate requests timestamp
            # resampling even when it equals the file's nominal rate.
            automatic=Formula(
                f"fps({source}) if frames == 'window' else 0" if edited else f"fps({source})"
            ),
            automatic_fallback_safe=True,
            widget=NumberWidget(min=0.0, max=1000.0, step=0.01, special={0: "source"})
            if edited
            else NumberWidget(min=0.0, max=1000.0, step=0.01),
        ),
        *(
            Input(
                side,
                _INT,
                default=0,
                # Saved files omit a source-sized side. A wire has no file
                # facts at admission, so its omitted side already used zero.
                automatic=Formula(f"0 if linked({source}) else {side}({source})"),
                automatic_fallback_safe=True,
                widget=NumberWidget(
                    min=0,
                    max=16384,
                    step=1,
                    special={0: "auto"},
                    chain=NumberChain(("width", "height"), "follow_picture"),
                    auto_value=Formula(fitted),
                ),
            )
            for side, fitted in (("width", fitted_width), ("height", fitted_height))
        ),
    )
    return (
        *(
            window + selection
            if edited
            else (Section("window", label="Window", rows=window + selection),)
        ),
        *fit_rows(edited=edited),
        Input(
            "method",
            TypeExpr.concrete(CORE_COMBO),
            default="lanczos",
            widget=ComboWidget((*RESIZE_METHODS, "bicubic (ffmpeg)")),
            disabled=Formula(
                f"width({source}) > 0 and height({source}) > 0 and "
                f"width({source}) == {fitted_width} and "
                f"height({source}) == {fitted_height}"
            ),
            disabled_reason="The picture size is unchanged.",
        ),
        *(
            (
                Editor(
                    "picture",
                    CustomWidgetDescriptor(
                        "VIDEO_FRAMES",
                        params=FRAME_PARAMS,
                        reads={
                            "video": source,
                            **{
                                name: name
                                for name in ("start_frame", "frame_count", *SELECTION_FIELDS)
                            },
                        },
                    ),
                ),
            )
            if not edited
            else ()
        ),
    )


def frame_estimates(source: str, prefix: str = "", *, edited: bool = False) -> dict[str, Formula]:
    count = "cut_frames" if edited else f"frames({source})"
    whole_rate = f"fps({source}) if frames == 'off' else " if edited else ""
    whole_count = f"{count} if frames == 'off' else " if edited else ""
    rate = f"({prefix}fps if {prefix}fps > 0 else fps({source}))"
    window = (
        f"(min(available_frames, {prefix}frame_count) "
        f"if {prefix}frame_count > 0 else available_frames)"
    )
    remaining = (
        f"max(0, ceil({count} * "
        f"({prefix}fps if {prefix}fps > 0 else fps({source})) / fps({source})) "
        f"- {prefix}start_frame)"
    )
    selected = (
        f"(min(available_frames, {prefix}frame_count) "
        f"if {prefix}frame_count > 0 else available_frames) "
        f"if {prefix}pick == 'every-frame' else "
        f"min(ceil(available_frames / {prefix}pick.nth), {prefix}frame_count) "
        f"if {prefix}pick == 'every-nth' and {prefix}frame_count > 0 else "
        f"ceil(available_frames / {prefix}pick.nth) if {prefix}pick == 'every-nth' else "
        f"min(available_frames, {prefix}pick.count, {prefix}frame_count) "
        f"if {prefix}frame_count > 0 else "
        f"min(available_frames, {prefix}pick.count)"
    )
    if edited:
        window = f"({window} if frames == 'window' else available_frames)"
        remaining = f"{remaining} if frames == 'window' else ceil({count} * {rate} / fps({source}))"
        limit = f"{prefix}max_output_frames"
        selected = (
            f"({selected}) if frames == 'window' else "
            f"min({limit} if {limit} > 0 else available_frames, "
            f"available_frames if {prefix}pick == 'every-frame' else "
            f"ceil(available_frames / {prefix}pick.nth) if {prefix}pick == 'every-nth' else "
            f"min(available_frames, {prefix}pick.count))"
        )
    step, extra = f"{prefix}fit_to.frame_step", f"{prefix}fit_to.frame_extra"
    multiple = f"{prefix}fit_to.size_multiple"
    for name, (size, rule_step, rule_extra) in reversed(FIT_RULES.items()):
        multiple = f"({size} if {prefix}fit_to == '{name}' else {multiple})"
        step = f"({rule_step} if {prefix}fit_to == '{name}' else {step})"
        extra = f"({rule_extra} if {prefix}fit_to == '{name}' else {extra})"
    return {
        "fit_multiple": Formula(multiple),
        "available_frames": Formula(remaining),
        "selected_frames": Formula(selected),
        "selected_fps": Formula(
            f"{whole_rate}{rate} if {prefix}pick == 'every-frame' else "
            f"{rate} / {prefix}pick.nth if {prefix}pick == 'every-nth' "
            f"else {rate} * selected_frames / {window}"
        ),
        "fit_step": Formula(step),
        "fit_extra": Formula(extra),
        "fitted_frame_count": Formula(
            whole_count + "max(0, selected_frames - (selected_frames - fit_extra) % fit_step)"
        ),
    }


def frame_outputs(*, edited: bool = False) -> tuple[Choice | Output, ...]:
    return (
        Choice(
            "load_as",
            label="output format" if edited else "as",
            default="images",
            options=(
                Option("images"),
                Option(
                    "latent",
                    rows=(
                        Input("vae", TypeExpr.concrete(VAE_TYPE)),
                        Output("latent", TypeExpr.concrete(LATENT_TYPE)),
                    ),
                    info="Encode the selected pictures together, then release the pictures.",
                ),
            ),
        ),
        Output(
            "images",
            TypeExpr.concrete(IMAGE_TYPE),
            optional=True,
            visible=Formula("load_as != 'latent'" if edited else "load_as == 'images'"),
            preserve_precision=False,
        ),
        Output("audio", TypeExpr.concrete(AUDIO_TYPE), optional=True),
        Output("fps", _FLOAT, mirror=Formula("selected_fps")),
        Output(
            "frame_count",
            _INT,
            label=Formula(
                "'frame count: ' + str(fitted_frame_count) "
                "if known(fitted_frame_count) and fitted_frame_count > 0 else 'frame count'"
            ),
            mirror=Formula("fitted_frame_count"),
        ),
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
    fit_to: Record | None = None,
    method: str = "lanczos",
    load_as: Record | None = None,
    output_prefix: str = "",
) -> dict[str, object]:
    value = coerce_video(video)
    selection = (
        {"kind": pick.key, **dict(pick)} if pick is not None else {"kind": "every-nth", "nth": 1}
    )
    if selection["kind"] == "every-frame":
        selection = {"kind": "every-nth", "nth": 1}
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
    fit_key = fit_to.key if fit_to is not None else "nothing"
    if fit_key == "custom":
        assert fit_to is not None
        multiple = cast(int, fit_to.get("size_multiple", 8))
        step = cast(int, fit_to.get("frame_step", 4))
        extra = cast(int, fit_to.get("frame_extra", 1))
        if multiple < 1 or step < 1 or not 0 <= extra < step:
            raise ValueError(
                "The custom fit rule needs positive multiples and a valid frame extra."
            )
    else:
        multiple, step, extra = FIT_RULES[fit_key]
    source_width = cast(int, facts["width"])
    source_height = cast(int, facts["height"])
    out_width = width or (source_width * height / source_height if height else source_width)
    out_height = height or (source_height * width / source_width if width else source_height)
    out_width = int(out_width / multiple + 0.5) * multiple
    out_height = int(out_height / multiple + 0.5) * multiple
    if (out_width, out_height) != (source_width, source_height) or method == "bicubic (ffmpeg)":
        value = edit_video(
            value,
            {
                "resize": {
                    "width": out_width,
                    "height": out_height,
                    "fit": "crop",
                    "method": "bicubic" if method == "bicubic (ffmpeg)" else method,
                    **({"kernel": "ffmpeg"} if method == "bicubic (ffmpeg)" else {}),
                }
            },
        )
    if fit_key != "nothing":
        count = cast(int, facts["frame_count"])
        kept = count - (count - extra) % step
        if kept < max(1, extra):
            raise ValueError("The video has too few frames for this rule.")
        if kept != count:
            value = edit_video(value, {"frames": {"frame_count": kept}})
    facts = effective_video_facts(value)
    needed = needed_outputs()
    latent = load_as is not None and load_as.key == "latent"
    requested = (
        {"video", "load_as.latent" if latent else "images", "audio", "fps", "frame_count"}
        if needed is None
        else {name.removeprefix(output_prefix) for name in needed}
    )
    want_latent = latent and "load_as.latent" in requested
    want_images = not latent and "images" in requested
    result: dict[str, object] = {}
    if latent and (needed is None or "images" in requested):
        result["images"] = ABSENT
    if "video" in requested:
        result["video"] = value
    if want_images or want_latent or "audio" in requested:
        bound = bind_video_value(
            value, resolver_from_env(), for_audio_extraction="audio" in requested
        )
        components = disassemble_video(bound, images=want_images or want_latent, deferred=True)
        if want_latent:
            assert load_as is not None
            vae: Any = load_as["vae"]
            samples = encode_images(vae, components.pop("images"))
            result["load_as"] = {"latent": encoded_latent(samples, vae)}
        elif want_images:
            result["images"] = components["images"]
        if "audio" in requested:
            result["audio"] = components["audio"] if components["audio"] is not None else ABSENT
        facts = {**facts, "fps": components["fps"], "frame_count": components["frame_count"]}
    if not (want_images or want_latent):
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
            search_visibility="hidden",
            category="video",
            derived=frame_estimates("video"),
            search_terms=("video to images", "GetVideoComponents", "SampleVideoFrame"),
            body=(
                Input("video", _VIDEO),
                *window_rows("video"),
                Output("video", _VIDEO, preview=True),
                *frame_outputs(),
            ),
            replacements=(
                ReplacementRule(
                    from_type="GetVideoComponents",
                    source_body=(
                        Input("video", _VIDEO),
                        Output("images", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("audio", TypeExpr.concrete(AUDIO_TYPE)),
                        Output("fps", _FLOAT),
                        Output("bit_depth", TypeExpr.concrete(CORE_COMBO)),
                        Output("color_space", TypeExpr.concrete(CORE_COMBO)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.video.get_video_frames",
                            nodes={"info": ReplacementNode.build("dinkster.video.video_info")},
                            slot_variants={
                                "pick": "every-frame",
                                "fit_to": "nothing",
                                "load_as": "images",
                            },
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
                    source_body=(
                        Input("video", _VIDEO),
                        Input("num_frames", _INT, default=16, widget=NumberWidget(min=1, max=9999)),
                        Input(
                            "strategy",
                            TypeExpr.concrete(CORE_COMBO),
                            default="uniform",
                            widget=ComboWidget(options=("uniform", "head", "tail", "random")),
                        ),
                        Input(
                            "seed",
                            _INT,
                            default=0,
                            widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF),
                        ),
                        Output("video", _VIDEO),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.video.get_video_frames",
                            when=ReplacementPredicate.value_equals("strategy", "head"),
                            slot_variants={
                                "pick": "every-frame",
                                "fit_to": "nothing",
                                "load_as": "images",
                            },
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
                                slot_variants={
                                    "pick": "every-frame",
                                    "fit_to": "nothing",
                                    "load_as": "images",
                                    "window:pick": "every-frame",
                                    "window:fit_to": "nothing",
                                    "window:load_as": "images",
                                },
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
                                slot_variants={
                                    "pick": "every-frame",
                                    "fit_to": "nothing",
                                    "load_as": "images",
                                    "window:pick": strategy,
                                    "window:fit_to": "nothing",
                                    "window:load_as": "images",
                                },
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
        fit_to: Record | None = None,
        method: str = "lanczos",
        load_as: Record | None = None,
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
                fit_to=fit_to,
                method=method,
                load_as=load_as,
            )
        )
