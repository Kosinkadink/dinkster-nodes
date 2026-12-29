"""Load a chosen video with optional demand-aware frame extraction."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from typing import cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    AUDIO_TYPE,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    LATENT_TYPE,
    MASK_TYPE,
    VIDEO_TYPE,
    AssetRef,
    AssetWidget,
    Choice,
    CustomWidgetDescriptor,
    Editor,
    FileReader,
    Formula,
    Input,
    LocalAssetRef,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    OutputRepresents,
    Record,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    SourceFilenameSpec,
    StringWidget,
    TypeExpr,
    Use,
    admit_video_source,
    coerce_video,
    effective_video_facts,
)
from dinkster_image.crop import (
    CROP_FIELDS,
    crop_controls,
    crop_video,
    even_video_box,
    manual_crop_box,
)

from .video_edits import TRIM_FIELDS, trim_controls, trim_video
from .video_frames import (
    FIT_RULES,
    FRAME_FIELDS,
    FRAME_PARAMS,
    frame_estimates,
    frame_outputs,
    window_outputs,
    window_rows,
)


def _vhs_load_rules() -> tuple[ReplacementRule, ...]:
    rules: list[ReplacementRule] = []
    for source in (
        "VHS_LoadVideo",
        "VHS_LoadVideoPath",
        "VHS_LoadVideoFFmpeg",
        "VHS_LoadVideoFFmpegPath",
    ):
        ffmpeg = "FFmpeg" in source
        path = source.endswith("Path")
        cases: list[ReplacementCase] = []
        for trim, every, model, vae, unchanged_size in product(
            (False, True) if ffmpeg else (False,),
            (True,) if ffmpeg else (True, False),
            ("None", "AnimateDiff", "Mochi", "LTXV", "Hunyuan", "Cosmos", "Wan", "H3"),
            (False, True),
            (False, True) if ffmpeg else (False,),
        ):
            nodes: dict[str, ReplacementNode] = {}
            links: list[ReplacementLink] = []
            inputs: dict[str, MappingSource] = {}
            variants = {"frames": "off" if trim else "on"}
            window = "window:" if trim else "frames."
            inputs[window + "method"] = MappingSource.constant(
                "bicubic (ffmpeg)" if ffmpeg else "lanczos"
            )
            variants[window + "fit_to"] = {"None": "nothing", "H3": "MiniMax H3"}.get(model, model)
            if unchanged_size:
                _, step, extra = FIT_RULES[variants[window + "fit_to"]]
                variants[window + "fit_to"] = "custom"
                inputs[window + "fit_to.size_multiple"] = MappingSource.constant(1)
                inputs[window + "fit_to.frame_step"] = MappingSource.constant(step)
                inputs[window + "fit_to.frame_extra"] = MappingSource.constant(extra)
            variants[window + "pick"] = "every-frame" if every else "every-nth"
            variants[window + "load_as"] = "latent" if vae else "images"
            if vae:
                inputs[window + "load_as.vae"] = MappingSource.copy("vae")
            if not path:
                inputs["file"] = MappingSource.copy("video")
            if trim:
                nodes["trim"] = ReplacementNode.build("dinkster.video.trim_video")
                nodes["window"] = ReplacementNode.build("dinkster.video.get_video_frames")
                variants["trim:unit"] = "time"
                inputs["trim:unit.start_time"] = MappingSource.copy("start_time")
                links.extend(
                    (
                        ReplacementLink("video", "trim:video"),
                        ReplacementLink("trim:video", "window:video"),
                    )
                )
            for old, new in (
                ("force_rate", "fps"),
                ("custom_width", "width"),
                ("custom_height", "height"),
                ("frame_load_cap", "frame_count"),
            ):
                inputs[window + new] = MappingSource.copy(old)
            if not ffmpeg:
                inputs["frames.start_frame"] = MappingSource.copy("skip_first_frames")
                if not every:
                    inputs["frames.pick.nth"] = MappingSource.copy("select_every_nth")
            conditions = [
                ReplacementPredicate.input_connected("vae")
                if vae
                else ReplacementPredicate.not_(ReplacementPredicate.input_connected("vae")),
                ReplacementPredicate.not_(ReplacementPredicate.input_connected("format")),
                ReplacementPredicate.not_(
                    ReplacementPredicate.input_controlled(
                        "start_time" if ffmpeg else "select_every_nth"
                    )
                ),
                ReplacementPredicate.any_of(
                    ReplacementPredicate.value_equals("format", model),
                    *(
                        (ReplacementPredicate.not_(ReplacementPredicate.value_present("format")),)
                        if model == "AnimateDiff"
                        else ()
                    ),
                ),
            ]
            if ffmpeg:
                if model != "None":
                    # VHS rounds model dimensions only when a size is requested.
                    # A runtime size can cross zero after this static case is chosen.
                    conditions.extend(
                        ReplacementPredicate.not_(predicate(name))
                        for name in ("custom_width", "custom_height")
                        for predicate in (
                            ReplacementPredicate.input_connected,
                            ReplacementPredicate.input_controlled,
                        )
                    )
                zero_dimensions = ReplacementPredicate.all_of(
                    *(
                        ReplacementPredicate.all_of(
                            ReplacementPredicate.not_(ReplacementPredicate.input_controlled(name)),
                            ReplacementPredicate.any_of(
                                ReplacementPredicate.value_equals(name, 0),
                                ReplacementPredicate.not_(ReplacementPredicate.value_present(name)),
                            ),
                        )
                        for name in ("custom_width", "custom_height")
                    )
                )
                conditions.append(
                    zero_dimensions
                    if unchanged_size
                    else ReplacementPredicate.not_(zero_dimensions)
                )
            if not ffmpeg and every:
                conditions.extend(
                    (
                        ReplacementPredicate.not_(
                            ReplacementPredicate.input_connected("select_every_nth")
                        ),
                        ReplacementPredicate.any_of(
                            ReplacementPredicate.value_equals("select_every_nth", 1),
                            ReplacementPredicate.not_(
                                ReplacementPredicate.value_present("select_every_nth")
                            ),
                        ),
                    )
                )
            if ffmpeg and not trim:
                conditions.extend(
                    (
                        ReplacementPredicate.value_equals("start_time", 0),
                        ReplacementPredicate.not_(
                            ReplacementPredicate.input_connected("start_time")
                        ),
                    )
                )
            warning = "The file must be chosen again." if path else ""
            if ffmpeg:
                warning = (warning + " The transparency mask was not kept.").strip()
            cases.append(
                ReplacementCase.build(
                    "dinkster.video.load_video",
                    when=ReplacementPredicate.all_of(*conditions),
                    nodes=nodes,
                    slot_variants=variants,
                    inputs=inputs,
                    links=links,
                    outputs={
                        window + ("load_as.latent" if vae else "images"): "IMAGE",
                        window + "audio": "audio",
                        ("window:video" if trim else "video"): "video_info",
                        **({"frames.frame_count": "frame_count"} if not ffmpeg else {}),
                    },
                    warning=warning,
                    discard_inputs=("meta_batch", "video") if path else ("meta_batch",),
                    warning_inputs=("video",) if path else (),
                )
            )
        rules.append(
            ReplacementRule(
                from_type=source,
                cases=tuple(cases),
                source_body=(
                    Input("video", TypeExpr.concrete(CORE_STRING), widget=StringWidget()),
                    Input(
                        "force_rate",
                        TypeExpr.concrete(CORE_FLOAT),
                        default=0.0,
                        widget=NumberWidget(min=0),
                    ),
                    *(
                        Input(
                            name, TypeExpr.concrete(CORE_INT), default=0, widget=NumberWidget(min=0)
                        )
                        for name in ("custom_width", "custom_height", "frame_load_cap")
                    ),
                    *(
                        (
                            Input(
                                "start_time",
                                TypeExpr.concrete(CORE_FLOAT),
                                default=0.0,
                                widget=NumberWidget(min=0),
                            ),
                        )
                        if ffmpeg
                        else (
                            Input(
                                "skip_first_frames",
                                TypeExpr.concrete(CORE_INT),
                                default=0,
                                widget=NumberWidget(min=0),
                            ),
                            Input(
                                "select_every_nth",
                                TypeExpr.concrete(CORE_INT),
                                default=1,
                                widget=NumberWidget(min=1),
                            ),
                        )
                    ),
                    Input("meta_batch", TypeExpr.variable("manager"), required=False),
                    Input("vae", TypeExpr.concrete("VAE"), required=False),
                    Input(
                        "format",
                        TypeExpr.concrete(CORE_STRING),
                        default="AnimateDiff",
                        widget=StringWidget(),
                    ),
                    Output("IMAGE", TypeExpr.union(IMAGE_TYPE, LATENT_TYPE)),
                    Output("mask", TypeExpr.concrete(MASK_TYPE))
                    if ffmpeg
                    else Output("frame_count", TypeExpr.concrete(CORE_INT)),
                    Output("audio", TypeExpr.concrete(AUDIO_TYPE)),
                    Output("video_info", TypeExpr.concrete(VIDEO_TYPE)),
                ),
                migration=ReplacementMigration(
                    (
                        "video",
                        "force_rate",
                        "custom_width",
                        "custom_height",
                        "frame_load_cap",
                        *(("start_time",) if ffmpeg else ("skip_first_frames", "select_every_nth")),
                        "meta_batch",
                        "vae",
                        "format",
                    )
                ),
            )
        )
    return tuple(rules)


class LoadVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        outputs = frame_outputs()
        pins = tuple(Use(row.id) for row in outputs if isinstance(row, Output))
        cut_frames = Formula(
            "frames(file) if not known(trim) or trim != 'on' else "
            "min(max(1, frames(file) - trim.unit.start_frame), "
            "trim.unit.frame_count if trim.unit.frame_count > 0 else frames(file)) "
            "if trim.unit == 'frames' else "
            "ceil(fps(file) * min(duration(file), "
            "-trim.unit.start_time if trim.unit.start_time < 0 else "
            "max(0, duration(file) - trim.unit.start_time), "
            "trim.unit.duration if trim.unit.duration > 0 else duration(file)))"
        )
        schema = NodeSchema(
            node_type="dinkster.video.load_video",
            display_name="Load Video",
            category="video",
            derived={"cut_frames": cut_frames, **frame_estimates("file", "frames.")},
            search_terms=("video file", "VHS_LoadVideo", "VHS_LoadVideoPath", "LoadVideo"),
            body=(
                Input(
                    "file",
                    TypeExpr.union(ASSET_TYPE, VIDEO_TYPE),
                    label="video",
                    widget=AssetWidget(
                        kind="media/video", accept=("video/*", "image/gif"), allow_upload=True
                    ),
                    source_filename=SourceFilenameSpec("media/video", "input"),
                    file_reader=FileReader("dinkster.video.load_video", "file", "video"),
                ),
                Editor(
                    "picture",
                    CustomWidgetDescriptor(
                        "TRIM",
                        {"unfolded": True, "fromInputs": True, "videoEdits": True, **FRAME_PARAMS},
                        reads={
                            "video": "file",
                            **{f"frames.{name}": f"frames.{name}" for name in FRAME_FIELDS},
                        },
                        writes={
                            **{part: f"trim.{field}" for part, field in TRIM_FIELDS.items()},
                            **{part: f"crop.{field}" for part, field in CROP_FIELDS.items()},
                        },
                    ),
                ),
                # Older graphs omit both choices. A required choice refuses an
                # absent selection even when it declares an authoring default.
                Choice(
                    "trim",
                    required=False,
                    options=(Option("off"), Option("on", rows=trim_controls())),
                ),
                Choice(
                    "crop",
                    required=False,
                    options=(Option("off"), Option("on", rows=crop_controls())),
                ),
                Choice(
                    "frames",
                    label="sampling",
                    default="off",
                    shared=outputs,
                    options=(
                        # Saved whole-file graphs have no nested load_as selection.
                        Option("off", rows=(Use("load_as", required=False, default=None), *pins)),
                        Option(
                            "on",
                            rows=(
                                *window_rows("file", cut_frames=cut_frames),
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
            replacements=(
                *_vhs_load_rules(),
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
    def execute(
        cls,
        *,
        file: object,
        frames: Record | None = None,
        trim: Record | None = None,
        crop: Record | None = None,
    ) -> Mapping[str, object]:
        if isinstance(file, Mapping):
            value = coerce_video(cast(Mapping[str, object], file))
        elif isinstance(file, (AssetRef, LocalAssetRef)):
            value = admit_video_source(file)
        else:
            raise TypeError("file must be an AssetRef or LocalAssetRef, or a VIDEO")
        if trim is not None and trim.key == "on":
            value = trim_video(value, cast(Record, trim["unit"]), bool(trim.get("strict_duration")))
        if crop is not None and crop.key == "on":
            facts = effective_video_facts(value)
            width, height = cast(int, facts["width"]), cast(int, facts["height"])
            box = manual_crop_box(
                cast(Record, crop["set_by"]), width, height, cast(int, crop.get("multiple_of", 1))
            )
            value = coerce_video(crop_video(value, [even_video_box(box, width, height)]))
        load_as = cast(Record | None, frames.get("load_as")) if frames is not None else None
        if frames is None or frames.key == "off":
            frames = Record("off", {})
        outputs = window_outputs(
            value,
            start_frame=cast(int, frames.get("start_frame", 0)),
            frame_count=cast(int, frames.get("frame_count", 0)),
            pick=cast(Record | None, frames.get("pick")),
            fps=cast(float, frames.get("fps", 0.0)),
            width=cast(int, frames.get("width", 0)),
            height=cast(int, frames.get("height", 0)),
            fit_to=cast(Record | None, frames.get("fit_to")),
            method=cast(str, frames.get("method", "lanczos")),
            load_as=load_as,
            output_prefix="frames.",
        )
        video = outputs.pop("video", None)
        result: dict[str, object] = {"frames": outputs}
        if video is not None:
            result["video"] = video
        return cls.outputs(**result)
