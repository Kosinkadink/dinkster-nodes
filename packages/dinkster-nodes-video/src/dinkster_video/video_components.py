"""Native video assembly and concatenation."""

from __future__ import annotations

import importlib
import io
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from typing import Any, cast

from dinkster_api.v1 import (
    ComboOption,
    ComboWidget,
    Formula,
    Group,
    Input,
    Item,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeChoice,
    TypeExpr,
    Variant,
    assemble_video,
    bind_video_value,
    concatenate_video,
    copy_media_semantics,
    is_edited_media,
    resolver_from_env,
    save_video_stream,
    video_from_source,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import AUDIO as _AUDIO
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import VIDEO as _VIDEO


class CreateVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.video.create_video",
            display_name="Create Video",
            category="video",
            description="Create a video from images.",
            search_terms=("images to video",),
            body=(
                Input(
                    "images",
                    _IMAGE,
                    accepts_edits=True,
                    tooltip="The images to create a video from.",
                    allow_rounding_when={"bit_depth": ("auto", 8), "color_space": ("sRGB",)},
                ),
                Input(
                    "fps",
                    _FLOAT,
                    default=30.0,
                    widget=NumberWidget(min=0.01, max=1000.0, step=0.01),
                    after_run="fixed",
                ),
                Input("audio", _AUDIO, required=False, tooltip="The audio to add to the video."),
                Input(
                    "bit_depth",
                    _COMBO,
                    default="auto",
                    required=False,
                    widget=ComboWidget((ComboOption("auto"), ComboOption(8), ComboOption(10))),
                    tooltip=(
                        "Auto uses 8-bit for sRGB and 10-bit for HDR. Explicit 8-bit and "
                        "10-bit choices are independent of colorspace."
                    ),
                ),
                Input(
                    "color_space",
                    _COMBO,
                    default="sRGB",
                    required=False,
                    widget=ComboWidget(options=("sRGB", "HDR", "HDR PQ")),
                    tooltip=(
                        "Colorspace of the input images. HDR selects BT.2020/HLG and "
                        "HDR PQ selects BT.2020/PQ."
                    ),
                ),
                Input(
                    "chroma_subsampling",
                    _COMBO,
                    default="auto",
                    required=False,
                    widget=ComboWidget(options=("auto", "444", "422", "420", "none")),
                    tooltip=(
                        "444 keeps full color resolution; 422 halves horizontal resolution; "
                        "420 halves both axes. Auto uses the codec default. Unsupported "
                        "choices use the closest supported mode."
                    ),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "codec",
                            _COMBO,
                            default="none",
                            required=False,
                            widget=ComboWidget(options=("none", "auto", "h264", "av1", "prores")),
                            tooltip=(
                                "Optionally encode the video immediately. None keeps the images "
                                "in tensor form; Auto uses H.264."
                            ),
                        ),
                    ),
                ),
                Output(
                    "video",
                    _VIDEO,
                    media_facts={
                        "width": Formula("width(images)"),
                        "height": Formula("height(images)"),
                        "frames": Formula("frames(images)"),
                        "fps": Formula("fps"),
                        "duration": Formula("frames(images) / fps"),
                    },
                ),
            ),
        )
        schema = with_identity_replacement(schema, "CreateVideo")
        return replace(schema, replacements=(*schema.replacements, _preview_video_replacement()))

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        fps: float,
        audio: object | None = None,
        bit_depth: int | str = "auto",
        color_space: str = "sRGB",
        codec: str = "none",
        chroma_subsampling: str = "auto",
    ) -> Mapping[str, object]:
        if is_edited_media(images):
            pixels: object = images
        else:
            np = importlib.import_module("numpy")
            pixels = copy_media_semantics(
                images,
                np.asarray(images.detach().cpu().numpy() if hasattr(images, "detach") else images),
            )
        if bit_depth == "auto":
            bit_depth = 10 if color_space in ("HDR", "HDR PQ") else 8
        video = assemble_video(
            pixels,
            fps=Fraction(fps),
            audio=audio,
            bit_depth=str(bit_depth),
            color_space=color_space,
            **(
                {"chroma_subsampling": chroma_subsampling}
                if chroma_subsampling in ("444", "422", "420")
                else {}
            ),
        )
        if codec != "none":
            if codec not in ("auto", "h264", "av1", "prores"):
                raise ValueError(f"Unsupported video codec: {codec}")
            with io.BytesIO() as encoded:
                save_video_stream(
                    video, encoded, container="mkv", codec=codec, source_components=True
                )
                video = video_from_source(encoded.getvalue())
        return cls.outputs(video=video)


def _preview_video_replacement() -> ReplacementRule:
    preview = "dinkster.utilities.preview"
    return ReplacementRule(
        "dinkster.video.preview_video",
        migration=ReplacementMigration(("video", "video.fps")),
        source_body=(
            TypeChoice(
                "video",
                variants=(
                    Variant("video", _VIDEO),
                    Variant(
                        "images",
                        _IMAGE,
                        accepts_edits=True,
                        rows=(
                            Input(
                                "fps",
                                _FLOAT,
                                default=24.0,
                                widget=NumberWidget(min=0.01, max=1000.0, step=0.01),
                            ),
                        ),
                    ),
                ),
                default="video",
            ),
            Output("video", _VIDEO, preview=True),
        ),
        cases=(
            *(
                ReplacementCase.build(
                    "dinkster.video.create_video",
                    when=ReplacementPredicate.all_of(
                        ReplacementPredicate.value_equals("video", "images"),
                        *predicates,
                    ),
                    nodes={"preview": ReplacementNode(preview)},
                    inputs={"images": MappingSource.copy("video"), "fps": fps},
                    links=(ReplacementLink("video", "preview:input"),),
                    outputs={"video": "video"},
                )
                for predicates, fps in (
                    (
                        (ReplacementPredicate.input_connected("video.fps"),),
                        MappingSource.copy("video.fps"),
                    ),
                    (
                        (ReplacementPredicate.value_present("video.fps"),),
                        MappingSource.copy("video.fps"),
                    ),
                    ((), MappingSource.constant(24.0)),
                )
            ),
            ReplacementCase.build(
                preview,
                inputs={"input": MappingSource.copy("video")},
                outputs={"output": "video"},
            ),
        ),
    )


class ConcatenateVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.video.concatenate_video",
            display_name="Concatenate Video",
            category="video",
            description="Concatenates videos in order without decoding compatible encoded inputs.",
            body=(
                Output("video", _VIDEO, own_row=True),
                Group(
                    "videos",
                    value=Input(
                        "video",
                        TypeExpr.list_of(_VIDEO),
                        tooltip="VIDEO lists to concatenate in input order.",
                    ),
                    min_members=1,
                    max_members=100,
                    optional_after_minimum=True,
                    keys=Numbered("video", start=0),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "codec",
                            _COMBO,
                            default="auto",
                            widget=ComboWidget(options=("auto", "h264", "av1", "prores")),
                        ),
                        Input(
                            "complete_audio",
                            _AUDIO,
                            required=False,
                        ),
                    ),
                ),
            ),
        )
        return with_identity_replacement(schema, "ConcatenateVideo")

    @classmethod
    def execute(
        cls,
        *,
        videos: Members[Item],
        codec: str = "auto",
        complete_audio: object | None = None,
    ) -> Mapping[str, object]:
        resolver = resolver_from_env()
        bound = [
            bind_video_value(video, resolver)
            for member in videos
            for video in cast(list[object], member.value)
        ]
        return cls.outputs(
            video=concatenate_video(bound, codec=codec, complete_audio=complete_audio)
        )
