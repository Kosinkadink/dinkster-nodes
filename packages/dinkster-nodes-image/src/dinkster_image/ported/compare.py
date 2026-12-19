"""Paired image previews with independent optional sides."""

from collections.abc import Mapping
from dataclasses import replace
from io import BytesIO
from itertools import product
from typing import Any, cast

import numpy as np
from dinkster_api.v1 import (
    ABSENT,
    CORE_FLOAT,
    IMAGE_TYPE,
    MASK_TYPE,
    VIDEO_TYPE,
    CustomWidgetDescriptor,
    Editor,
    Group,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementPredicate,
    ReplacementRule,
    TypeExpr,
    copy_media_semantics,
    report_preview,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import IMAGE as IMAGE
from PIL import Image

from .native_support import image_array


def _compare_images(*, image_a: object = None, image_b: object = None) -> Mapping[str, object]:
    previews: dict[str, object] = {}
    for name, value in (("image_a", image_a), ("image_b", image_b)):
        array = cast("np.ndarray[Any, Any]", value) if isinstance(value, np.ndarray) else None
        empty = array is not None and array.ndim == 4 and array.shape[0] == 0
        previews[name] = (
            ABSENT
            if value is None or empty
            else copy_media_semantics(
                cast("object", value), image_array(cast("object", value), subject=name)
            )
        )
    return previews


class NativeImageCompare(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.image_compare",
            display_name="Compare Images",
            category="image",
            replacements=(
                ReplacementRule(
                    "ImageCompareKJ",
                    source_body=(
                        Group(
                            "images",
                            value=Input(
                                "image",
                                TypeExpr.union(IMAGE_TYPE, VIDEO_TYPE),
                                pin_first=True,
                            ),
                            keys=Numbered(prefix="image", start=0),
                            min_members=2,
                            max_members=4,
                            optional_after_minimum=True,
                        ),
                        Input("mask", TypeExpr.concrete(MASK_TYPE), required=False),
                        Input(
                            "fps",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=24.0,
                            widget=NumberWidget(min=1, max=120, step=0.1),
                        ),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            "dinkster.image.image_compare",
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.input_connected("mask")
                                if mask
                                else ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("mask")
                                ),
                                ReplacementPredicate.any_of(
                                    ReplacementPredicate.input_connected("images.image2"),
                                    ReplacementPredicate.input_connected("images.image3"),
                                )
                                if extra
                                else ReplacementPredicate.not_(
                                    ReplacementPredicate.any_of(
                                        ReplacementPredicate.input_connected("images.image2"),
                                        ReplacementPredicate.input_connected("images.image3"),
                                    )
                                ),
                            )
                            if mask or extra
                            else None,
                            inputs={
                                "image_a": MappingSource.link("images.image0"),
                                "image_b": MappingSource.link("images.image1"),
                            },
                            discard_inputs=("mask", "fps", "images.image2", "images.image3"),
                            warning_inputs=(
                                "fps",
                                *(("images.image2", "images.image3") if extra else ()),
                                *(("mask",) if mask else ()),
                            ),
                            warning=" ".join(
                                (
                                    "The playback rate is not kept.",
                                    *(("Only the first two images are kept.",) if extra else ()),
                                    *(("The mask is not kept.",) if mask else ()),
                                )
                            ),
                        )
                        for mask, extra in product((True, False), repeat=2)
                    ),
                ),
            ),
            body=(
                Input("image_a", IMAGE, required=False, default=None),
                Output("image_a", IMAGE, optional=True),
                Input("image_b", IMAGE, required=False, default=None),
                Output("image_b", IMAGE, optional=True),
                Editor(
                    "comparison",
                    CustomWidgetDescriptor(
                        "IMAGECOMPARE",
                        params={"unfolded": True, "preview": True, "fromInputs": True},
                        reads={"image_a": "image_a", "image_b": "image_b"},
                    ),
                ),
            ),
            output_node=True,
            emits_previews=True,
            idempotent=False,
        )
        identity = with_identity_replacement(schema, "ImageCompare")
        return replace(identity, replacements=(*schema.replacements, *identity.replacements))

    @classmethod
    def execute(cls, *, image_a: object = None, image_b: object = None) -> Mapping[str, object]:
        images = _compare_images(image_a=image_a, image_b=image_b)
        for name, value in images.items():
            if value is ABSENT:
                continue
            batch = image_array(value, subject=name)
            for index in range(batch.shape[0]):
                raster = np.clip(batch[index] * 255.0, 0, 255).astype(np.uint8)
                if raster.shape[-1] == 1:
                    raster = raster[..., 0]
                encoded = BytesIO()
                Image.fromarray(raster).save(encoded, format="PNG")
                report_preview(
                    encoded.getvalue(),
                    mime="image/png",
                    width=int(batch.shape[2]),
                    height=int(batch.shape[1]),
                    stream=name,
                    frame_index=index,
                    frame_count=int(batch.shape[0]),
                )
        return cls.outputs(
            image_a=image_a if image_a is not None else ABSENT,
            image_b=image_b if image_b is not None else ABSENT,
        )


__all__ = ["NativeImageCompare"]
