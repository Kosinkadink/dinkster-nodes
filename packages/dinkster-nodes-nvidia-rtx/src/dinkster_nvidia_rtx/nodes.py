"""Dinkster declarations and ComfyUI importer rules for NVIDIA RTX effects."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    BooleanWidget,
    Choice,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementPredicate,
    ReplacementRule,
    materialize_image,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as BOOL
from dinkster_pack_helpers.declaration_types import COMBO as COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as IMAGE
from dinkster_pack_helpers.declaration_types import INT as INT

ENCODINGS = ("8-bit RGB", "10-bit RGB (RGB10A2)")
QUALITY = (
    "BICUBIC",
    "LOW",
    "MEDIUM",
    "HIGH",
    "ULTRA",
    "DENOISE_LOW",
    "DENOISE_MEDIUM",
    "DENOISE_HIGH",
    "DENOISE_ULTRA",
    "DEBLUR_LOW",
    "DEBLUR_MEDIUM",
    "DEBLUR_HIGH",
    "DEBLUR_ULTRA",
    "HIGHBITRATE_LOW",
    "HIGHBITRATE_MEDIUM",
    "HIGHBITRATE_HIGH",
    "HIGHBITRATE_ULTRA",
    "STREAMING_MEDIUM",
    "STREAMING_ULTRA",
)


def _encoding() -> Input:
    return Input(
        "image_encoding",
        COMBO,
        label="encoding",
        default=ENCODINGS[0],
        widget=ComboWidget(options=ENCODINGS),
        tooltip="10-bit preserves more precision but does not convert SDR content to HDR.",
    )


def _dynamic_rule(
    source: str,
    target: str,
    choice: str,
    options: tuple[tuple[str, tuple[str, ...]], ...],
    common: tuple[str, ...],
    output: str,
) -> ReplacementRule:
    cases: list[ReplacementCase] = []
    # ComfyUI dynamic-combo workflows store the children under dotted paths.
    for key, children in reversed(options):
        cases.append(
            ReplacementCase.build(
                target,
                when=ReplacementPredicate.value_equals(choice, key)
                if key != options[0][0]
                else None,
                inputs={
                    **{name: MappingSource.copy(name) for name in common},
                    **{
                        f"{choice}.{name}": MappingSource.copy(f"{choice}.{name}")
                        for name in children
                    },
                },
                slot_variants={choice: key},
                outputs={output: output},
            )
        )
    return ReplacementRule(source, tuple(cases))


class RTXVideoSuperResolution(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.nvidia.rtx.super_resolution"
        return NodeSchema(
            target,
            display_name="RTX Video Super Resolution",
            category="image/upscaling",
            description="Upscale, denoise, or deblur images with NVIDIA Video Effects.",
            search_terms=("rtx", "nvidia", "upscale", "vsr", "denoise", "deblur"),
            body=(
                Input("images", IMAGE),
                Choice(
                    "resize_type",
                    label="resize",
                    default="scale by multiplier",
                    options=(
                        Option(
                            "scale by multiplier",
                            rows=(
                                Input(
                                    "scale",
                                    FLOAT,
                                    default=2.0,
                                    widget=NumberWidget(min=1.0, max=4.0, step=0.01),
                                ),
                            ),
                        ),
                        Option(
                            "target dimensions",
                            rows=(
                                Input(
                                    "width",
                                    INT,
                                    default=1920,
                                    widget=NumberWidget(min=64, max=8192, step=8),
                                ),
                                Input(
                                    "height",
                                    INT,
                                    default=1080,
                                    widget=NumberWidget(min=64, max=8192, step=8),
                                ),
                            ),
                        ),
                    ),
                ),
                Input(
                    "quality",
                    COMBO,
                    default="ULTRA",
                    widget=ComboWidget(options=QUALITY),
                    tooltip="Denoise and deblur keep the original dimensions.",
                ),
                Input(
                    "strength", FLOAT, default=1.0, widget=NumberWidget(min=0.0, max=1.0, step=0.01)
                ),
                _encoding(),
                Output("upscaled_images", IMAGE, label="upscaled images"),
            ),
            replacements=(
                _dynamic_rule(
                    "RTXVideoSuperResolution",
                    target,
                    "resize_type",
                    (
                        ("scale by multiplier", ("scale",)),
                        ("target dimensions", ("width", "height")),
                    ),
                    ("images", "quality", "strength", "image_encoding"),
                    "upscaled_images",
                ),
            ),
            occupies=("gpu",),
        )

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        resize_type: Record,
        quality: str,
        strength: float = 1.0,
        image_encoding: str = ENCODINGS[0],
    ) -> Mapping[str, object]:
        runtime = importlib.import_module(".effects", __package__)
        return cls.outputs(
            upscaled_images=runtime.super_resolution(
                materialize_image(images),
                resize_type,
                quality,
                strength,
                image_encoding,
            )
        )


class RTXTrueHDR(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.nvidia.rtx.hdr"
        names = (
            "images",
            "contrast",
            "saturation",
            "middle_gray",
            "luminance",
            "debanding",
            "output_colorspace",
        )
        return NodeSchema(
            target,
            display_name="RTX Video HDR",
            category="image/enhancement",
            description="Convert SDR images to HLG or PQ HDR image data with NVIDIA RTX Video HDR.",
            search_terms=("rtx", "nvidia", "true hdr", "hdr10", "hlg", "pq", "sdr to hdr"),
            body=(
                Input("images", IMAGE),
                Input("contrast", INT, default=100, widget=NumberWidget(min=0, max=200)),
                Input("saturation", INT, default=100, widget=NumberWidget(min=0, max=200)),
                Input(
                    "middle_gray",
                    INT,
                    label="middle gray",
                    default=50,
                    widget=NumberWidget(min=10, max=100),
                ),
                Input("luminance", INT, default=650, widget=NumberWidget(min=400, max=2000)),
                Input(
                    "debanding",
                    BOOL,
                    default=True,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Input(
                    "output_colorspace",
                    COMBO,
                    label="output color space",
                    default="HDR",
                    widget=ComboWidget(options=("HDR", "HDR PQ")),
                    tooltip="HDR is BT.2020/HLG. HDR PQ keeps the BT.2020/PQ signal. "
                    "Saving tools must encode or mark the selected HDR transfer function.",
                ),
                Output("hdr_images", IMAGE, label="hdr images"),
            ),
            replacements=(
                ReplacementRule(
                    "RTXTrueHDR",
                    (
                        ReplacementCase.build(
                            target,
                            inputs={name: MappingSource.copy(name) for name in names},
                            outputs={"hdr_images": "hdr_images"},
                        ),
                    ),
                ),
            ),
            occupies=("gpu",),
        )

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        contrast: int,
        saturation: int,
        middle_gray: int,
        luminance: int,
        debanding: bool,
        output_colorspace: str = "HDR",
    ) -> Mapping[str, object]:
        runtime = importlib.import_module(".effects", __package__)
        return cls.outputs(
            hdr_images=runtime.hdr(
                materialize_image(images),
                contrast,
                saturation,
                middle_gray,
                luminance,
                debanding,
                output_colorspace,
            )
        )


class RTXVideoFrameGeneration(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.nvidia.rtx.frame_generation"
        return NodeSchema(
            target,
            display_name="RTX Video Frame Generation",
            category="video",
            description="Generate intermediate video frames with NVIDIA Video Effects.",
            search_terms=("rtx", "nvidia", "interpolation", "slow motion", "vfi"),
            body=(
                Input("images", IMAGE),
                Choice(
                    "generation_type",
                    label="generate",
                    default="frame rate multiplier",
                    options=(
                        Option(
                            "frame rate multiplier",
                            rows=(
                                Input(
                                    "multiplier",
                                    INT,
                                    default=2,
                                    widget=NumberWidget(min=2, max=16),
                                ),
                            ),
                        ),
                        Option(
                            "specific timestep",
                            rows=(
                                Input(
                                    "timestep",
                                    FLOAT,
                                    label="time between frames",
                                    default=0.5,
                                    widget=NumberWidget(min=0.01, max=0.99, step=0.01),
                                ),
                            ),
                        ),
                    ),
                ),
                Input(
                    "mode",
                    COMBO,
                    label="quality",
                    default="MEDIUM",
                    widget=ComboWidget(options=("LOW", "MEDIUM", "HIGH")),
                ),
                Input(
                    "automatic_shot_change_detection",
                    BOOL,
                    label="detect shot changes",
                    default=True,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Input(
                    "shot_change",
                    BOOL,
                    label="mark every pair as a shot change",
                    default=False,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                _encoding(),
                Output("interpolated_images", IMAGE, label="interpolated images"),
            ),
            replacements=(
                _dynamic_rule(
                    "RTXVideoFrameGeneration",
                    target,
                    "generation_type",
                    (
                        ("frame rate multiplier", ("multiplier",)),
                        ("specific timestep", ("timestep",)),
                    ),
                    (
                        "images",
                        "mode",
                        "automatic_shot_change_detection",
                        "shot_change",
                        "image_encoding",
                    ),
                    "interpolated_images",
                ),
            ),
            occupies=("gpu",),
        )

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        generation_type: Record,
        mode: str,
        automatic_shot_change_detection: bool,
        shot_change: bool,
        image_encoding: str = ENCODINGS[0],
    ) -> Mapping[str, object]:
        runtime = importlib.import_module(".effects", __package__)
        return cls.outputs(
            interpolated_images=runtime.frame_generation(
                materialize_image(images),
                generation_type,
                mode,
                automatic_shot_change_detection,
                shot_change,
                image_encoding,
            )
        )
