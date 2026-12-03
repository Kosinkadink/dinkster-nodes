"""Save an image sequence or a video through the canonical video encoder."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from fractions import Fraction
from typing import BinaryIO, cast

import numpy as np
from dinkster_api.v1 import (
    AUDIO_TYPE,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_STRING,
    ENCODED_MEDIA_LIMIT_BYTES,
    IMAGE_TYPE,
    MOUNT_TYPE,
    VIDEO_TYPE,
    AssetError,
    AssetWriter,
    Choice,
    ComboWidget,
    Editor,
    Input,
    MappingSource,
    MountSnapshotWriter,
    MountWidget,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    SaveTargetWidget,
    SlotValue,
    StringWidget,
    TypeChoice,
    TypeExpr,
    Use,
    Variant,
    assemble_video,
    attach_saved_artifact,
    bind_video_value,
    copy_media_semantics,
    current_export_snapshot,
    effective_video_facts,
    materialize_image,
    resolver_from_env,
    save_video_stream,
)

_VIDEO = TypeExpr.concrete(VIDEO_TYPE)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_STRING = TypeExpr.concrete(CORE_STRING)
_CODECS = ("auto", "h264", "h265", "av1", "vp9", "prores")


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

        replacements = [
            ReplacementRule(
                from_type="SaveWEBM",
                cases=tuple(
                    ReplacementCase.build(
                        "dinkster.video.save_video",
                        when=ReplacementPredicate.value_equals("codec", codec)
                        if codec == "av1"
                        else None,
                        slot_variants={"video": "images", "codec": codec},
                        inputs={
                            "video": MappingSource.copy("images"),
                            "video.fps": MappingSource.copy("fps"),
                            "filename_prefix": MappingSource.copy("filename_prefix"),
                            "codec.crf": MappingSource.copy("crf"),
                        },
                        outputs={"result": "images"},
                    )
                    for codec in ("av1", "vp9")
                ),
            ),
            ReplacementRule(
                from_type="SaveVideo",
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
                            slot_variants={"video": "video", "codec": codec},
                            inputs={
                                "video": MappingSource.copy("video"),
                                "filename_prefix": MappingSource.copy("filename_prefix"),
                                **(
                                    {"codec.crf": MappingSource.copy(f"{source}.encoding.crf")}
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
                        slot_variants={"video": "video", "codec": "auto"},
                        inputs={
                            "video": MappingSource.copy("video"),
                            "filename_prefix": MappingSource.copy("filename_prefix"),
                        },
                        outputs={"result": "video"},
                    ),
                ),
            ),
        ]
        return NodeSchema(
            node_type="dinkster.video.save_video",
            display_name="Save Video",
            category="video",
            search_terms=("image", "video", "export video", "SaveWEBM", "SaveVideo"),
            body=(
                TypeChoice(
                    "video",
                    variants=(
                        Variant("video", _VIDEO),
                        Variant(
                            "images",
                            TypeExpr.concrete(IMAGE_TYPE),
                            rows=(
                                Input("audio", TypeExpr.concrete(AUDIO_TYPE), required=False),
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
                    "codec",
                    shared=(
                        Input(
                            "crf",
                            _FLOAT,
                            default=18.0,
                            widget=NumberWidget(min=0.0, max=51.0, step=1.0),
                            tooltip="Lower values keep more detail and make larger files.",
                        ),
                    ),
                    options=(
                        Option("auto"),
                        Option("h264", label="H.264", rows=quality(18.0, 51.0)),
                        Option("h265", label="H.265", rows=quality(18.0, 51.0)),
                        Option("av1", label="AV1", rows=quality(24.0, 63.0)),
                        Option("vp9", label="VP9 (WebM)", rows=quality(32.0, 63.0)),
                        Option(
                            "prores",
                            label="ProRes (mov)",
                            rows=(
                                Input(
                                    "profile",
                                    TypeExpr.concrete(CORE_COMBO),
                                    default="standard",
                                    widget=ComboWidget(
                                        options=("lt", "standard", "hq", "4444", "4444xq")
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                Output("result", TypeExpr.variable("T"), preview=True),
            ),
            replacements=tuple(replacements),
            output_node=True,
            idempotent=False,
        )

    @classmethod
    def execute(
        cls,
        *,
        video: SlotValue,
        codec: Record,
        filename_prefix: str = "video/Dinkster",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        name = codec.key
        if name not in _CODECS:
            raise ValueError(f"Unsupported video codec: {name}")
        if video.variant == "images":
            images = materialize_image(video.value)
            value = assemble_video(
                copy_media_semantics(images, np.asarray(images.detach().cpu().numpy())),
                fps=Fraction(str(video.options.get("fps", 24.0))),
                audio=video.options.get("audio"),
            )
        else:
            value = bind_video_value(video.value, resolver_from_env())
        facts = effective_video_facts(value)
        snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
        if not snapshot:
            raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
        writer = AssetWriter(MountSnapshotWriter(snapshot))
        target = writer.output_target(
            filename_prefix,
            mount,
            image_width=cast(int, facts["width"]),
            image_height=cast(int, facts["height"]),
        )
        submitted = current_export_snapshot()
        metadata = (
            {**(submitted.extra_pnginfo or {}), "prompt": submitted.prompt}
            if submitted is not None
            else None
        )
        container = {"vp9": "webm", "av1": "webm", "prores": "mov"}.get(name, "mp4")
        with tempfile.SpooledTemporaryFile(max_size=512 * 1024, mode="w+b") as encoded:
            suffix, mime = save_video_stream(
                value,
                cast(BinaryIO, encoded),
                container=container,
                codec=name,
                crf=cast(float | None, codec.get("crf")),
                profile=str(codec.get("profile", "auto")),
                metadata=metadata,
            )
            encoded.seek(0)
            ref = writer.save_stream(
                target,
                cast(BinaryIO, encoded),
                suffix=suffix,
                media_type=mime,
                limit=ENCODED_MEDIA_LIMIT_BYTES,
            )
            attach_saved_artifact(ref.to_wire())
        return cls.outputs(result=video.value)
