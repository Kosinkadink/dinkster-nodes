"""Paired image previews with independent optional sides."""

from collections.abc import Mapping
from io import BytesIO
from typing import Any, cast

import numpy as np
from dinkster_api.v1 import (
    ABSENT,
    IMAGE_TYPE,
    CustomWidgetDescriptor,
    Editor,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    copy_media_semantics,
    report_preview,
    with_identity_replacement,
)
from PIL import Image

from .native_support import image_array

IMAGE = TypeExpr.concrete(IMAGE_TYPE)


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
            body=(
                Input("image_a", IMAGE, required=False, default=None, label="Image A"),
                Output("image_a", IMAGE, optional=True, label="Image A"),
                Input("image_b", IMAGE, required=False, default=None, label="Image B"),
                Output("image_b", IMAGE, optional=True, label="Image B"),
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
        return with_identity_replacement(schema, "ImageCompare")

    @classmethod
    def execute(cls, *, image_a: object = None, image_b: object = None) -> Mapping[str, object]:
        images = _compare_images(image_a=image_a, image_b=image_b)
        for name, value in images.items():
            if value is ABSENT:
                continue
            batch = image_array(value, subject=name)
            for index in range(batch.shape[0]):
                raster = np.clip(batch[index] * 255.0, 0, 255).astype(np.uint8)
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
