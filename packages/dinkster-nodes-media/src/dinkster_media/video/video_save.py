"""Save an image sequence or a video through the canonical video encoder."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from typing import Any, BinaryIO, cast

import numpy as np
from dinkster_api.v1 import (
    AUDIO_TYPE,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    ENCODED_MEDIA_LIMIT_BYTES,
    IMAGE_TYPE,
    LATENT_TYPE,
    MOUNT_TYPE,
    AssetError,
    AssetWriter,
    BooleanWidget,
    Choice,
    ComboWidget,
    Editor,
    Formula,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    MirrorBinding,
    MountSnapshotWriter,
    MountWidget,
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
    ReplacementNotice,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    SaveTargetWidget,
    Section,
    SlotValue,
    StringWidget,
    TypeChoice,
    TypeExpr,
    Use,
    ValueTransform,
    Variant,
    assemble_video,
    attach_saved_artifact,
    bind_video_value,
    copy_media_semantics,
    current_export_snapshot,
    disassemble_video,
    effective_video_facts,
    is_edited_media,
    materialize_image,
    report_log,
    resolver_from_env,
    save_video_stream,
)
from dinkster_pack_helpers import advanced_image_encoding as encoders
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOL
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.declaration_types import VIDEO as _VIDEO
from dinkster_pack_helpers.declarations import integer_input as _integer
from dinkster_pack_helpers.image_encoding_options import avif_crf, chosen_encoding, encoding_rows
from dinkster_pack_helpers.media_dimensions import media_dimensions
from dinkster_pack_helpers.media_output import media_output

# Animated image formats: no sound, and they loop.
_ANIMATED = ("gif", "webp", "png", "avif")
_CODECS = ("auto", "h264", "h265", "av1", "vp9", "prores", "ffv1", *_ANIMATED)
_NOT_ANIMATED = " and ".join(f'format != "{key}"' for key in _ANIMATED)
_SOUND = Formula(_NOT_ANIMATED)


def _animated_import(
    source: str,
    body: tuple[Input | Choice | Output, ...],
    formats: tuple[tuple[str, dict[str, str]], ...],
    loops: bool,
) -> ReplacementRule:
    """Move an animated image saver onto Save Video with its format's settings.

    ``formats`` names each format and the source fields it renames; the last
    is the fallback. The old saver's GIF count 1 omitted its loop extension;
    larger GIF counts stored repeats, while PNG/WebP stored total plays."""
    loop_cases = (
        ((0, "forever"), (1, "once"), (None, "set number")) if loops else ((None, "forever"),)
    )
    cases: list[ReplacementCase] = []
    # The fps row exists only while images are wired, so an unwired saver keeps
    # its other settings and Save Video's own fps.
    for wired in (True, False):
        for index, (key, fields) in enumerate(formats):
            for count, loop in loop_cases:
                when = [
                    *(
                        [
                            ReplacementPredicate.not_(ReplacementPredicate.input_connected("loop")),
                            ReplacementPredicate.not_(
                                ReplacementPredicate.input_controlled("loop")
                            ),
                        ]
                        if loops
                        else []
                    ),
                    *([ReplacementPredicate.input_connected("images")] if wired else []),
                    *(
                        [ReplacementPredicate.value_equals("format", key)]
                        if index < len(formats) - 1
                        else []
                    ),
                    *(
                        [ReplacementPredicate.value_equals("loop", count)]
                        if count is not None
                        else []
                    ),
                ]
                cases.append(
                    ReplacementCase.build(
                        "dinkster.video.save_video",
                        when=ReplacementPredicate.all_of(*when) if when else None,
                        slot_variants={"video": "images", "format": key},
                        inputs={
                            "video": MappingSource.copy("images"),
                            **({"video.fps": MappingSource.copy("fps")} if wired else {}),
                            "filename_prefix": MappingSource.copy("filename_prefix"),
                            "mount": MappingSource.copy("mount"),
                            "format.loop": MappingSource.constant(loop),
                            **(
                                {
                                    "format.plays": MappingSource.from_value(
                                        "loop", ValueTransform.scale(1, 1 if key == "gif" else 0)
                                    )
                                }
                                if loop == "set number"
                                else {}
                            ),
                            **{
                                f"format.{new}": MappingSource.copy(old)
                                for old, new in fields.items()
                            },
                        },
                        outputs={"result": "images"},
                    )
                )
    return ReplacementRule(from_type=source, source_body=body, cases=tuple(cases))


def _switch(name: str, default: bool, tooltip: str = "") -> Input:
    return Input(
        name,
        _BOOL,
        default=default,
        tooltip=tooltip,
        widget=BooleanWidget(label_on="on", label_off="off"),
    )


def _expression_input(source: str | None = None) -> InputFamilyMapping:
    return InputFamilyMapping.from_members(
        InputFamilyMember.build("a", inputs={"value": MappingSource.link(source)} if source else {})
    )


def _crf_cases(
    case: ReplacementCase, source: str, nvenc: str | None, default: int, ceiling: int
) -> tuple[ReplacementCase, ...]:
    image_source = case.when
    assert image_source is not None
    software = ReplacementPredicate.value_equals("format", source)
    missing = ReplacementPredicate.not_(ReplacementPredicate.value_present("crf"))
    # NVENC already uses the selected Save Video codec's default (18 or 24).
    omitted = replace(
        case,
        when=ReplacementPredicate.all_of(image_source, software, missing),
        inputs=(*case.inputs, ("format.crf", MappingSource.constant(default))),
    )
    formats = software
    if nvenc:
        hardware = ReplacementPredicate.value_equals("format", nvenc)
        formats = ReplacementPredicate.any_of(software, hardware)
        notice = ReplacementNotice(
            when=hardware, text="The hardware encoder and the NVENC bit rate are not kept."
        )
        case = replace(case, notices=(notice, *case.notices))
    match = ReplacementPredicate.all_of(image_source, formats)
    cap = ReplacementNode.build(
        "dinkster.utilities.math_expression", values={"expression": f"min(a, {ceiling})"}
    )
    # VHS CRF has no after-run control. Changing values arrive over a wire.
    return (
        replace(
            case,
            when=ReplacementPredicate.all_of(match, ReplacementPredicate.input_connected("crf")),
            nodes=(*(case.nodes or ()), ("cap", cap)),
            links=(*case.links, ReplacementLink("cap:FLOAT", "format.crf")),
            input_families=(("cap:values", _expression_input("crf")),),
        ),
        omitted,
        # The rule language has equality but no numeric comparisons. VHS CRF is an integer 0..100.
        replace(
            case,
            when=ReplacementPredicate.all_of(
                match,
                ReplacementPredicate.any_of(
                    missing,
                    *(ReplacementPredicate.value_equals("crf", n) for n in range(ceiling + 1)),
                ),
            ),
            inputs=(*case.inputs, ("format.crf", MappingSource.from_value("crf"))),
        ),
        replace(
            case, when=match, inputs=(*case.inputs, ("format.crf", MappingSource.constant(ceiling)))
        ),
    )


def _vhs_combine_rule() -> ReplacementRule:
    crf_formats = {
        "video/h264-mp4": ("video/nvenc_h264-mp4", 19, 51),
        "video/h265-mp4": ("video/nvenc_hevc-mp4", 22, 51),
        "video/av1-webm": ("video/nvenc_av1-mp4", 23, 63),
        "video/webm": (None, 20, 63),
    }
    formats = (
        ("image/gif", "gif"),
        ("image/webp", "webp"),
        ("video/h264-mp4", "h264"),
        ("video/h265-mp4", "h265"),
        ("video/av1-webm", "av1"),
        ("video/webm", "vp9"),
        ("video/ProRes", "prores"),
        ("video/ffv1-mkv", "ffv1"),
        ("video/ffmpeg-gif", "gif"),
        ("video/gifski", "gif"),
        ("video/8bit-png", "png"),
        ("video/16bit-png", "png"),
        (None, "auto"),
    )
    cases: list[ReplacementCase] = []
    for decode in (True, False):
        decoder = {"decode": ReplacementNode.build("dinkster.latent.vae_decode")} if decode else {}
        inputs = (
            {
                "decode:samples": MappingSource.copy("images"),
                "decode:vae": MappingSource.copy("vae"),
            }
            if decode
            else {}
        )
        for preview, video_preview in ((True, True), (True, False), (False, False)):
            for source_format, codec, dither, bit_depth in (
                ((None, "", None, None),)
                if preview
                else tuple(
                    (source, target_codec, dither, bit_depth)
                    for source, target_codec in formats
                    for dither in (
                        (False, True) if source in ("video/ffmpeg-gif", "video/gifski") else (None,)
                    )
                    for bit_depth in (("16-bit", "8-bit") if target_codec == "ffv1" else (None,))
                )
            ):
                animated = codec in ("gif", "webp")
                png = source_format in ("video/8bit-png", "video/16bit-png")
                for loop in (
                    ("plain", "repeat", "live repeat")
                    if png
                    else ("forever", "once", "set number")
                    if codec == "webp"
                    else ("forever", "set number")
                    if animated
                    else ("",)
                ):
                    when: list[ReplacementPredicate] = []
                    if decode:
                        when.extend(
                            (
                                ReplacementPredicate.input_connected("vae"),
                                ReplacementPredicate.input_type_not_in("images", "IMAGE"),
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_type_not_in("images", "LATENT")
                                ),
                            )
                        )
                    else:
                        # VHS ignores VAE for IMAGE tensors. Unknown saved types
                        # cannot choose the decoder merely from a connected VAE.
                        when.extend(
                            (
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_type_not_in("images", "IMAGE")
                                ),
                                ReplacementPredicate.any_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected("vae")
                                    ),
                                    ReplacementPredicate.input_type_not_in("images", "LATENT"),
                                ),
                            )
                        )
                    if preview:
                        when.append(
                            ReplacementPredicate.any_of(
                                ReplacementPredicate.value_equals("save_output", False),
                                ReplacementPredicate.value_equals("save_image", False),
                            )
                        )
                        needs_video = ReplacementPredicate.any_of(
                            ReplacementPredicate.input_connected("audio"),
                            ReplacementPredicate.input_connected("frame_rate"),
                            ReplacementPredicate.input_controlled("frame_rate"),
                        )
                        when.append(
                            needs_video if video_preview else ReplacementPredicate.not_(needs_video)
                        )
                    if source_format is not None and source_format not in crf_formats:
                        when.append(ReplacementPredicate.value_equals("format", source_format))
                    elif source_format is None and not preview:
                        when.append(
                            ReplacementPredicate.not_(
                                ReplacementPredicate.any_of(
                                    *(
                                        ReplacementPredicate.value_equals("format", source)
                                        for source, _ in formats
                                        if source is not None
                                    ),
                                    *(
                                        ReplacementPredicate.value_equals("format", nvenc)
                                        for nvenc, _, _ in crf_formats.values()
                                        if nvenc
                                    ),
                                )
                            )
                        )
                    if animated:
                        when.extend(
                            (
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("loop_count")
                                ),
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_controlled("loop_count")
                                ),
                            )
                        )
                    if loop == "forever":
                        when.append(ReplacementPredicate.value_equals("loop_count", 0))
                    elif loop == "once":
                        when.append(ReplacementPredicate.value_equals("loop_count", 1))
                    if png:
                        when.extend(
                            (
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("pingpong")
                                ),
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_controlled("pingpong")
                                ),
                                ReplacementPredicate.any_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.value_present("pingpong")
                                    ),
                                    ReplacementPredicate.value_equals("pingpong", False),
                                ),
                            )
                        )
                        live_count = ReplacementPredicate.any_of(
                            ReplacementPredicate.input_connected("loop_count"),
                            ReplacementPredicate.input_controlled("loop_count"),
                        )
                        when.append(
                            live_count
                            if loop == "live repeat"
                            else ReplacementPredicate.not_(live_count)
                        )
                        if loop != "live repeat":
                            no_repeats = ReplacementPredicate.any_of(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.value_present("loop_count")
                                ),
                                ReplacementPredicate.value_equals("loop_count", 0),
                            )
                            when.append(
                                no_repeats
                                if loop == "plain"
                                else ReplacementPredicate.not_(no_repeats)
                            )
                    if dither is False:
                        when.append(ReplacementPredicate.value_equals("dither", "none"))
                    if codec == "ffv1":
                        for field, default in (
                            ("level", "3"),
                            ("coder", "1"),
                            ("context", "1"),
                            ("gop_size", 1),
                            ("slices", "16"),
                            ("slicecrc", "1"),
                            ("input_color_depth", "16bit"),
                            ("pix_fmt", "rgba64le" if bit_depth == "16-bit" else "bgra"),
                        ):
                            when.append(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected(field)
                                )
                            )
                            when.append(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_controlled(field)
                                )
                            )
                            accepted = ReplacementPredicate.value_equals(field, default)
                            if field != "pix_fmt" or bit_depth == "16-bit":
                                accepted = ReplacementPredicate.any_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.value_present(field)
                                    ),
                                    accepted,
                                )
                            when.append(accepted)
                    target = (
                        "dinkster.utilities.preview"
                        if preview
                        else "dinkster.image.save_image"
                        if png
                        else "dinkster.video.save_video"
                    )
                    port = (
                        "create:images"
                        if video_preview
                        else "input"
                        if preview
                        else "repeat:batch"
                        if png and loop != "plain"
                        else "images"
                        if png
                        else "video"
                    )
                    mapped = dict(inputs)
                    nodes = dict(decoder)
                    links = [ReplacementLink("decode:IMAGE", port)] if decode else []
                    if not decode:
                        mapped[port] = MappingSource.copy("images")
                    variants: dict[str, str] = {}
                    if preview:
                        if video_preview:
                            nodes["create"] = ReplacementNode.build("dinkster.video.create_video")
                            mapped["create:fps"] = MappingSource.copy("frame_rate")
                            mapped["create:audio"] = MappingSource.copy("audio")
                            links.append(ReplacementLink("create:video", "input"))
                        else:
                            mapped["frame_rate"] = MappingSource.from_value("frame_rate")
                        animated_source = ReplacementPredicate.any_of(
                            *(
                                ReplacementPredicate.value_equals("format", source)
                                for source, target_codec in formats
                                if target_codec in ("gif", "webp")
                            )
                        )
                        losses = (
                            (
                                "ping-pong",
                                ReplacementPredicate.any_of(
                                    ReplacementPredicate.input_connected("pingpong"),
                                    ReplacementPredicate.value_equals("pingpong", True),
                                ),
                            ),
                            (
                                "repeats",
                                ReplacementPredicate.any_of(
                                    ReplacementPredicate.input_connected("loop_count"),
                                    ReplacementPredicate.all_of(
                                        animated_source,
                                        ReplacementPredicate.not_(
                                            ReplacementPredicate.value_equals("loop_count", 1)
                                        ),
                                    ),
                                    ReplacementPredicate.all_of(
                                        ReplacementPredicate.not_(animated_source),
                                        ReplacementPredicate.not_(
                                            ReplacementPredicate.value_equals("loop_count", 0)
                                        ),
                                    ),
                                ),
                            ),
                        )
                        warning = ""
                    else:
                        variants["format"] = "png" if png else codec
                        mapped["filename_prefix"] = MappingSource.copy("filename_prefix")
                        warning = ""
                        losses = (
                            (
                                (
                                    "Pixel format",
                                    ReplacementPredicate.any_of(
                                        ReplacementPredicate.input_connected("pix_fmt"),
                                        ReplacementPredicate.all_of(
                                            ReplacementPredicate.value_present("pix_fmt"),
                                            ReplacementPredicate.not_(
                                                ReplacementPredicate.value_equals(
                                                    "pix_fmt", "yuv420p"
                                                )
                                            ),
                                        ),
                                    ),
                                ),
                                (
                                    "color depth",
                                    ReplacementPredicate.any_of(
                                        ReplacementPredicate.input_connected("input_color_depth"),
                                        ReplacementPredicate.all_of(
                                            ReplacementPredicate.value_present("input_color_depth"),
                                            ReplacementPredicate.not_(
                                                ReplacementPredicate.value_equals(
                                                    "input_color_depth", "8bit"
                                                )
                                            ),
                                        ),
                                    ),
                                ),
                            )
                            if not png and codec != "ffv1"
                            else ()
                        )
                        if source_format == "video/gifski":
                            warning += " The GIF quality setting is not kept."
                        if png:
                            mapped["png_bit_depth"] = MappingSource.constant(
                                "16-bit" if source_format == "video/16bit-png" else "8-bit"
                            )
                            if loop != "plain":
                                nodes["repeat"] = ReplacementNode.build("dinkster.image.edit_batch")
                                variants.update(
                                    {
                                        "repeat:do": "repeat",
                                        "repeat:insert_sizes": "stop",
                                        "repeat:replacement_sizes": "stop",
                                    }
                                )
                                mapped["repeat:do.order"] = MappingSource.constant("whole batch")
                                links.append(ReplacementLink("repeat:batch", "images"))
                                if loop == "live repeat":
                                    nodes["repeats"] = ReplacementNode.build(
                                        "dinkster.utilities.primitive_int"
                                    )
                                    nodes["plays"] = ReplacementNode.build(
                                        "dinkster.utilities.math_expression",
                                        values={"expression": "a + 1"},
                                    )
                                    mapped["repeats:value"] = MappingSource.copy("loop_count")
                                    links.extend(
                                        (
                                            ReplacementLink("repeats:INT", "plays:values.a"),
                                            ReplacementLink("plays:INT", "repeat:do.times"),
                                        )
                                    )
                                else:
                                    mapped["repeat:do.times"] = MappingSource.from_value(
                                        "loop_count", ValueTransform.scale(1, 1)
                                    )
                        else:
                            variants["video"] = "images"
                            mapped["video.fps"] = MappingSource.copy("frame_rate")
                            mapped["ping_pong"] = MappingSource.copy("pingpong")
                            if bit_depth is not None:
                                mapped["format.bit_depth"] = MappingSource.constant(bit_depth)
                            if animated:
                                mapped["format.loop"] = MappingSource.constant(loop)
                                if loop == "set number":
                                    mapped["format.plays"] = MappingSource.from_value(
                                        "loop_count",
                                        ValueTransform.scale(1, 1 if codec == "gif" else 0),
                                    )
                            else:
                                mapped.update(
                                    {
                                        "video.audio": MappingSource.copy("audio"),
                                        "loop_count": MappingSource.copy("loop_count"),
                                        "metadata": MappingSource.copy("save_metadata"),
                                        "trim_to_audio": MappingSource.copy("trim_to_audio"),
                                    }
                                )
                            if dither is not None:
                                mapped["format.dither"] = MappingSource.constant(dither)
                            if codec == "webp":
                                mapped["format.lossless"] = MappingSource.copy("lossless")
                            if codec == "prores":
                                mapped["format.profile"] = MappingSource.from_value(
                                    "profile",
                                    ValueTransform.enum_rename(
                                        {
                                            "1": "lt",
                                            "2": "standard",
                                            "3": "hq",
                                            "4": "4444",
                                            "lt": "lt",
                                            "standard": "standard",
                                            "hq": "hq",
                                            "4444": "4444",
                                            "4444xq": "4444xq",
                                        }
                                    ),
                                )
                        if source_format is None:
                            warning += " The custom format is replaced by automatic encoding."
                    notices = [
                        ReplacementNotice(
                            when=loss_predicate,
                            text=(
                                f"{name[0].upper()}{name[1:]}"
                                f"{' are not kept.' if name == 'repeats' else ' is not kept.'}"
                            ),
                        )
                        for name, loss_predicate in (
                            *losses,
                            (
                                "the file-name output",
                                ReplacementPredicate.output_connected("Filenames"),
                            ),
                        )
                    ]
                    if not decode:
                        notices.append(
                            ReplacementNotice(
                                when=ReplacementPredicate.input_connected("vae"),
                                text="The unused VAE wire is not kept.",
                                inputs=("vae",),
                            )
                        )
                    case = ReplacementCase.build(
                        target,
                        when=ReplacementPredicate.all_of(*when) if when else None,
                        nodes=nodes,
                        links=tuple(links),
                        input_families={"plays:values": _expression_input()}
                        if "plays" in nodes
                        else {},
                        slot_variants=variants,
                        inputs=mapped,
                        warning=warning.strip(),
                        discard_inputs=("vae",) if not decode else (),
                        notices=tuple(notices),
                    )
                    if source_format is not None and source_format in crf_formats:
                        cases.extend(_crf_cases(case, source_format, *crf_formats[source_format]))
                    else:
                        cases.append(case)
    return ReplacementRule(
        "VHS_VideoCombine",
        migration=ReplacementMigration(
            (
                "images",
                "frame_rate",
                "loop_count",
                "filename_prefix",
                "format",
                "pingpong",
                "save_output",
                "save_image",
                "audio",
                "meta_batch",
                "vae",
                "crf",
                "lossless",
                "profile",
                "dither",
                "save_metadata",
                "trim_to_audio",
                "pix_fmt",
                "input_color_depth",
                "quality",
                "level",
                "coder",
                "context",
                "gop_size",
                "slices",
                "slicecrc",
            )
        ),
        source_body=(
            Input("images", TypeExpr.union(IMAGE_TYPE, LATENT_TYPE)),
            Input("frame_rate", TypeExpr.union(CORE_FLOAT, CORE_INT), default=8.0),
            _integer("loop_count", 0, 0, 100),
            Input("filename_prefix", _STRING, default="AnimateDiff"),
            Input("format", _STRING, default="image/gif"),
            _switch("pingpong", False),
            _switch("save_output", True),
            _switch("save_image", True),
            Input("audio", TypeExpr.concrete(AUDIO_TYPE), required=False),
            Input("meta_batch", TypeExpr.variable("manager"), required=False),
            Input("vae", TypeExpr.concrete("VAE"), required=False),
            Input("crf", _INT, widget=NumberWidget(min=0, max=100)),
            _switch("lossless", True),
            Input("profile", _STRING, default="hq"),
            Input("dither", _STRING, default="sierra2_4a"),
            _switch("save_metadata", True),
            _switch("trim_to_audio", False),
            Input("pix_fmt", _STRING),
            Input("input_color_depth", _STRING),
            _integer("quality", 90, 1, 100),
            Input("level", _STRING),
            Input("coder", _STRING),
            Input("context", _STRING),
            Input("gop_size", _INT),
            Input("slices", _STRING),
            Input("slicecrc", _STRING),
            Output("Filenames", TypeExpr.variable("filenames")),
        ),
        cases=tuple(cases),
    )


class SaveVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        def quality(default: float, maximum: float) -> tuple[Use, ...]:
            return (
                Use(
                    "crf",
                    default=default,
                    widget=NumberWidget(min=0.0, max=maximum, step=1.0),
                ),
            )

        depth = Input(
            "bit_depth",
            _COMBO,
            default="same as the video",
            widget=ComboWidget(options=("same as the video", "8-bit", "10-bit")),
        )
        replacements = [
            _vhs_combine_rule(),
            ReplacementRule(
                from_type="SaveWEBM",
                # ComfyUI 9e7bef50 nodes_video.py defines this saved widget order.
                source_body=(
                    Input("images", _IMAGE),
                    Input("filename_prefix", _STRING, default="ComfyUI", widget=StringWidget()),
                    Input(
                        "codec", _COMBO, default="vp9", widget=ComboWidget(options=("vp9", "av1"))
                    ),
                    Input(
                        "fps",
                        _FLOAT,
                        default=24.0,
                        widget=NumberWidget(min=0.01, max=1000.0, step=0.01),
                    ),
                    Input("crf", _FLOAT, default=32.0, widget=NumberWidget(min=0, max=63, step=1)),
                    Output("images", _IMAGE),
                ),
                cases=tuple(
                    ReplacementCase.build(
                        "dinkster.video.save_video",
                        when=ReplacementPredicate.value_equals("codec", codec)
                        if codec == "av1"
                        else None,
                        slot_variants={"video": "images", "format": codec},
                        inputs={
                            "video": MappingSource.copy("images"),
                            "video.fps": MappingSource.copy("fps"),
                            "filename_prefix": MappingSource.copy("filename_prefix"),
                            "format.crf": MappingSource.copy("crf"),
                        },
                        outputs={"result": "images"},
                    )
                    for codec in ("av1", "vp9")
                ),
            ),
            ReplacementRule(
                from_type="SaveVideo",
                source_body=(
                    Input("video", _VIDEO),
                    Input("filename_prefix", _STRING, default="video/ComfyUI"),
                    Choice(
                        "format",
                        options=(
                            Option("auto", rows=(Use("codec"),)),
                            Option("mp4", rows=(Use("codec", only=("auto", "h264", "av1")),)),
                            Option("mkv", rows=(Use("codec"),)),
                            Option("webm", rows=(Use("codec", only=("auto", "av1")),)),
                            Option("mov", rows=(Use("codec", only=("prores",)),)),
                        ),
                        shared=(
                            Choice(
                                "codec",
                                options=(
                                    Option("auto"),
                                    Option("h264", rows=(Use("encoding"),)),
                                    Option(
                                        "av1",
                                        rows=(
                                            Use(
                                                "encoding",
                                                inside=(
                                                    Use(
                                                        "crf",
                                                        default=24.0,
                                                        widget=NumberWidget(min=0, max=63, step=1),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                    Option("prores"),
                                ),
                                shared=(
                                    Choice(
                                        "encoding",
                                        required=False,
                                        options=(
                                            Option("auto"),
                                            Option("re-encode", rows=quality(18.0, 51.0)),
                                        ),
                                        shared=(Input("crf", _FLOAT, default=18.0),),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    Output("video", _VIDEO),
                ),
                cases=(
                    *(
                        ReplacementCase.build(
                            "dinkster.video.save_video",
                            when=ReplacementPredicate.any_of(
                                ReplacementPredicate.value_equals(source, codec),
                                ReplacementPredicate.value_equals(
                                    "format", "mov" if codec == "prores" else codec
                                ),
                            ),
                            slot_variants={"video": "video", "format": codec},
                            inputs={
                                "video": MappingSource.copy("video"),
                                "filename_prefix": MappingSource.copy("filename_prefix"),
                                **(
                                    {"format.crf": MappingSource.copy(f"{source}.encoding.crf")}
                                    if codec in ("h264", "av1")
                                    else {}
                                ),
                            },
                            outputs={"result": "video"},
                        )
                        for codec in ("h264", "av1", "prores")
                        for source in ("format.codec", "codec")
                    ),
                    ReplacementCase.build(
                        "dinkster.video.save_video",
                        slot_variants={"video": "video", "format": "auto"},
                        inputs={
                            "video": MappingSource.copy("video"),
                            "filename_prefix": MappingSource.copy("filename_prefix"),
                        },
                        outputs={"result": "video"},
                    ),
                ),
            ),
        ]
        fps = Input("fps", _FLOAT, default=6.0, widget=NumberWidget(min=0.01, max=1000))
        prefix = Input("filename_prefix", _STRING, default="ComfyUI")
        replacements += [
            _animated_import(
                "SaveAnimatedWEBP",
                (
                    Input("images", _IMAGE),
                    prefix,
                    fps,
                    Input("lossless", _BOOL, default=True),
                    _integer("quality", 80, 0, 100),
                    Input(
                        "method",
                        _COMBO,
                        default="default",
                        widget=ComboWidget(options=("default", "fastest", "slowest")),
                    ),
                    Output("images", _IMAGE),
                ),
                (("webp", {"quality": "quality", "lossless": "lossless"}),),
                loops=False,
            ),
            _animated_import(
                "SaveAnimatedPNG",
                (
                    Input("images", _IMAGE),
                    prefix,
                    fps,
                    _integer("compress_level", 4, 0, 9),
                    Output("images", _IMAGE),
                ),
                (("png", {"compress_level": "compression"}),),
                loops=False,
            ),
            _animated_import(
                "dinkster.image.save_animated_image",
                (
                    Input("images", _IMAGE),
                    Input("filename_prefix", _STRING, default="Dinkster"),
                    Input("mount", TypeExpr.concrete(MOUNT_TYPE), required=False, default=None),
                    Choice(
                        "format",
                        options=(
                            Option(
                                "webp",
                                rows=(
                                    _integer("quality", 80, 0, 100),
                                    _switch("lossless", True),
                                    Input(
                                        "method",
                                        _COMBO,
                                        default="default",
                                        widget=ComboWidget(
                                            options=("default", "fastest", "slowest")
                                        ),
                                    ),
                                ),
                            ),
                            Option("png", rows=(_integer("compression", 4, 0, 9),)),
                            Option(
                                "gif",
                                rows=(_integer("colors", 256, 2, 256), _switch("dither", True)),
                            ),
                        ),
                    ),
                    fps,
                    _integer("loop", 0, 0, 65535),
                    Output("images", _IMAGE),
                ),
                (
                    (
                        "webp",
                        {"format.quality": "quality", "format.lossless": "lossless"},
                    ),
                    ("png", {"format.compression": "compression"}),
                    ("gif", {"format.colors": "colors", "format.dither": "dither"}),
                ),
                loops=True,
            ),
        ]
        return NodeSchema(
            node_type="dinkster.video.save_video",
            display_name="Save Video",
            category="video",
            mirror_bindings={"original": MirrorBinding("video")},
            search_terms=(
                "image",
                "video",
                "export video",
                "SaveWEBM",
                "SaveVideo",
                "animation",
                "gif",
                "Save Animated Image",
                "Save Animated PNG",
                "Save Animated WEBP",
            ),
            body=(
                TypeChoice(
                    "video",
                    variants=(
                        Variant("video", _VIDEO),
                        Variant(
                            "images",
                            TypeExpr.concrete(IMAGE_TYPE),
                            accepts_edits=True,
                            rows=(
                                Input(
                                    "audio",
                                    TypeExpr.concrete(AUDIO_TYPE),
                                    required=False,
                                    visible=_SOUND,
                                ),
                                Input(
                                    "fps",
                                    _FLOAT,
                                    default=24.0,
                                    widget=NumberWidget(min=0.01, max=1000.0, step=0.01),
                                ),
                            ),
                        ),
                    ),
                    type_variable="T",
                    default="video",
                ),
                Row(
                    rows=(
                        Input(
                            "filename_prefix",
                            _STRING,
                            default="video/Dinkster",
                            widget=StringWidget(multiline=False),
                            label="save to",
                        ),
                        Input(
                            "mount",
                            TypeExpr.concrete(MOUNT_TYPE),
                            required=False,
                            default=None,
                            widget=MountWidget(),
                        ),
                    )
                ),
                Editor(
                    "target", SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"})
                ),
                Choice(
                    "format",
                    shared=(
                        depth,
                        Input(
                            "crf",
                            _FLOAT,
                            default=18.0,
                            widget=NumberWidget(min=0.0, max=51.0, step=1.0),
                            tooltip="Lower values keep more detail and make larger files.",
                        ),
                        _integer("quality", 80, 0, 100),
                        Input(
                            "loop",
                            _COMBO,
                            default="forever",
                            widget=ComboWidget(options=("forever", "once", "set number")),
                        ),
                        Input(
                            "plays",
                            _INT,
                            default=2,
                            widget=NumberWidget(min=2, step=1),
                            visible=Formula('format.loop == "set number"'),
                        ),
                    ),
                    options=(
                        Option("auto"),
                        Option("h264", label="H.264", rows=quality(18.0, 51.0)),
                        Option(
                            "h265", label="H.265", rows=(*quality(18.0, 51.0), Use("bit_depth"))
                        ),
                        Option("av1", label="AV1", rows=(*quality(24.0, 63.0), Use("bit_depth"))),
                        Option("vp9", label="VP9 (WebM)", rows=quality(32.0, 63.0)),
                        Option(
                            "ffv1",
                            label="FFV1",
                            rows=(
                                Use(
                                    "bit_depth",
                                    default="16-bit",
                                    widget=ComboWidget(options=("8-bit", "16-bit")),
                                ),
                            ),
                        ),
                        Option(
                            "prores",
                            label="ProRes (mov)",
                            rows=(
                                Input(
                                    "profile",
                                    TypeExpr.concrete(CORE_COMBO),
                                    default="standard",
                                    tooltip=(
                                        "LT, Standard and HQ use 4:2:2 chroma subsampling. "
                                        "4444 and 4444 XQ use 4:4:4."
                                    ),
                                    widget=ComboWidget(
                                        options=("lt", "standard", "hq", "4444", "4444xq")
                                    ),
                                ),
                            ),
                        ),
                        Option(
                            "gif",
                            rows=(
                                Use("loop"),
                                Use("plays"),
                                _integer("colors", 256, 2, 256),
                                _switch(
                                    "dither",
                                    True,
                                    "On: request a pattern of dots to soften color bands. "
                                    "Off: skip the request. Some GIF encoders ignore it.",
                                ),
                            ),
                        ),
                        Option(
                            "webp",
                            rows=(
                                Use("loop"),
                                Use("plays"),
                                Use("quality"),
                                _switch(
                                    "lossless",
                                    True,
                                    "On: preserve frame detail in WebP. Off: lower quality "
                                    "to reduce file size at the cost of detail.",
                                ),
                            ),
                        ),
                        Option(
                            "png",
                            rows=(Use("loop"), Use("plays"), _integer("compression", 4, 0, 9)),
                        ),
                        Option("avif", rows=(Use("loop"), Use("plays"), Use("quality"))),
                    ),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "ping_pong",
                            _BOOL,
                            default=False,
                            label="ping-pong",
                            tooltip="Plays forward, then backward. Sound plays forward only.",
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Input(
                            "loop_count",
                            _INT,
                            default=0,
                            label="loop count",
                            tooltip="Plays the video this many extra times.",
                            widget=NumberWidget(min=0, max=100, step=1),
                            visible=Formula(_NOT_ANIMATED),
                        ),
                        Input(
                            "trim_to_audio",
                            _BOOL,
                            default=False,
                            label="trim to audio",
                            tooltip="Ends the saved video when the sound ends.",
                            widget=BooleanWidget(label_on="on", label_off="off"),
                            visible=Formula(
                                f'selected_variant(video) == "images" and {_NOT_ANIMATED}'
                            ),
                        ),
                        # Animated image formats carry no metadata, so they have no switch.
                        Input(
                            "metadata",
                            _BOOL,
                            default=True,
                            tooltip=(
                                "On: include the workflow and prompt in the video when available. "
                                "Off: leave them out of the video file."
                            ),
                            widget=BooleanWidget(label_on="on", label_off="off"),
                            visible=Formula(_NOT_ANIMATED),
                        ),
                        *encoding_rows("format", ("avif",)),
                    ),
                ),
                Output("result", TypeExpr.variable("T"), preview=True, mirror=Formula("original")),
            ),
            replacements=tuple(replacements),
            output_node=True,
            emits_previews=True,
            idempotent=False,
        )

    @classmethod
    def execute(
        cls,
        *,
        video: SlotValue,
        format: Record,
        avif_color_space: str = "sRGB",
        avif_bit_depth: str = "auto",
        metadata: bool = True,
        ping_pong: bool = False,
        loop_count: int = 0,
        trim_to_audio: bool = False,
        filename_prefix: str = "video/Dinkster",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        name = format.key
        if name not in _CODECS:
            raise ValueError(f"Unsupported video format: {name}")
        snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
        if not snapshot:
            raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
        if video.variant == "images" and media_dimensions(video.value, is_mask=False)[0] == 0:
            return cls.outputs(result=video.value)
        writer = AssetWriter(MountSnapshotWriter(snapshot))
        if name in _ANIMATED:
            if video.variant == "images":
                images = materialize_image(video.value)
                fps = float(cast(float, video.options.get("fps", 24.0)))
            else:
                parts = disassemble_video(bind_video_value(video.value, resolver_from_env()))
                images = materialize_image(parts["images"])
                fps = float(cast(float, parts["fps"]))
            loop_mode = format.get("loop", "forever")
            loop = (
                0
                if loop_mode == "forever"
                else int(cast(int, format.get("plays", 2)))
                if loop_mode == "set number"
                else 1
            )
            with media_output(ENCODED_MEDIA_LIMIT_BYTES) as encoded:
                if name == "avif":
                    color_space, bit_depth = chosen_encoding(
                        "avif",
                        {"avif_color_space": avif_color_space, "avif_bit_depth": avif_bit_depth},
                    )
                    encoders.write_avif(
                        encoded,
                        images,
                        f"{bit_depth} YUV420",
                        color_space,
                        avif_crf(cast(int, format.get("quality", 80))),
                        fps=fps,
                        loop_count=loop,
                        ping_pong=ping_pong,
                    )
                else:
                    rows = {"gif": ("colors", "dither"), "webp": ("quality", "lossless")}
                    encoders.write_animation(
                        encoded,
                        images,
                        name,
                        fps,
                        loop,
                        {
                            row: format[row]
                            for row in rows.get(name, ("compression",))
                            if format.get(row) is not None
                        },
                        ping_pong=ping_pong,
                    )
                ref = writer.save_stream(
                    writer.output_target(
                        filename_prefix,
                        mount,
                        image_width=int(images.shape[2]),
                        image_height=int(images.shape[1]),
                    ),
                    encoded,
                    suffix=f".{name}",
                    media_type=f"image/{name}",
                    limit=ENCODED_MEDIA_LIMIT_BYTES,
                )
            attach_saved_artifact(ref.to_wire())
            return cls.outputs(result=video.value)
        if video.variant == "images":
            if is_edited_media(video.value):
                value = assemble_video(
                    video.value,
                    fps=Fraction(str(video.options.get("fps", 24.0))),
                    audio=video.options.get("audio"),
                )
            else:
                images = materialize_image(video.value)
                value = assemble_video(
                    copy_media_semantics(images, np.asarray(images.detach().cpu().numpy())),
                    fps=Fraction(str(video.options.get("fps", 24.0))),
                    audio=video.options.get("audio"),
                )
        else:
            value = bind_video_value(video.value, resolver_from_env())
        facts = effective_video_facts(value)
        target = writer.output_target(
            filename_prefix,
            mount,
            image_width=cast(int, facts["width"]),
            image_height=cast(int, facts["height"]),
        )
        submitted = current_export_snapshot() if metadata else None
        embedded = (
            {**(submitted.extra_pnginfo or {}), "prompt": submitted.prompt}
            if submitted is not None
            else None
        )
        container = {"vp9": "webm", "av1": "webm", "prores": "mov", "ffv1": "mkv"}.get(name, "mp4")
        diagnostics: list[Mapping[str, object]] = []
        bit_depth_arg = (
            "16"
            if name == "ffv1" and format.get("bit_depth", "16-bit") == "16-bit"
            else "8"
            if name == "ffv1"
            else {"8-bit": "8", "10-bit": "10"}.get(str(format.get("bit_depth")), "auto")
        )

        def _encode_to(stream: BinaryIO) -> tuple[str, str]:
            return save_video_stream(
                value,
                stream,
                container=container,
                codec=name,
                crf=cast(float | None, format.get("crf")),
                profile=str(format.get("profile", "auto")),
                bit_depth=bit_depth_arg,
                on_diagnostic=diagnostics.append,
                metadata=embedded,
                ping_pong=ping_pong,
                loop_count=loop_count,
                trim_to_audio=trim_to_audio and video.variant == "images",
            )

        save_direct = getattr(writer, "save_direct", None)
        if callable(save_direct):
            ref = cast(
                Any,
                save_direct(
                    target,
                    _encode_to,
                    limit=ENCODED_MEDIA_LIMIT_BYTES,
                ),
            )
            attach_saved_artifact(ref.to_wire())
        else:
            with media_output(ENCODED_MEDIA_LIMIT_BYTES) as encoded:
                suffix, mime = _encode_to(encoded)
                encoded.seek(0)
                ref = writer.save_stream(
                    target,
                    encoded,
                    suffix=suffix,
                    media_type=mime,
                    limit=ENCODED_MEDIA_LIMIT_BYTES,
                )
                attach_saved_artifact(ref.to_wire())
        for diagnostic in diagnostics:
            if diagnostic["code"] == "transparency_over_black":
                report_log("info", str(diagnostic["message"]), data={"code": diagnostic["code"]})
        return cls.outputs(result=video.value)
