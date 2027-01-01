"""Paired media previews with independent typed pass-throughs."""

from collections.abc import Mapping
from dataclasses import replace
from io import BytesIO
from itertools import product

import numpy as np
from dinkster_api.v1 import (
    ABSENT,
    AUDIO_TYPE,
    CORE_FLOAT,
    IMAGE_TYPE,
    MASK_TYPE,
    VIDEO_TYPE,
    CustomWidgetDescriptor,
    Editor,
    Formula,
    Group,
    Input,
    MappingSource,
    MirrorBinding,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementPredicate,
    ReplacementRule,
    TypeExpr,
    Value,
    materialize_image,
    report_preview,
    with_identity_replacement,
)
from PIL import Image

_MEDIA = (IMAGE_TYPE, MASK_TYPE, VIDEO_TYPE, AUDIO_TYPE)


class NativeImageCompare(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.image_compare",
            display_name="Compare",
            mirror_bindings={"left": MirrorBinding("image_a"), "right": MirrorBinding("image_b")},
            search_terms=("Compare Images", "compare masks", "compare audio", "compare video"),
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
                Input("image_a", TypeExpr.variable("a", _MEDIA), required=False),
                Output(
                    "image_a", TypeExpr.variable("a", _MEDIA), optional=True, mirror=Formula("left")
                ),
                Input("image_b", TypeExpr.variable("b", _MEDIA), required=False),
                Output(
                    "image_b",
                    TypeExpr.variable("b", _MEDIA),
                    optional=True,
                    mirror=Formula("right"),
                ),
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
            input_values=True,
            emits_previews=True,
            idempotent=False,
        )
        identity = with_identity_replacement(schema, "ImageCompare")
        return replace(identity, replacements=(*schema.replacements, *identity.replacements))

    @classmethod
    def execute(cls, *, input_values: Mapping[str, Value]) -> Mapping[str, object]:
        for name, value in input_values.items():
            if value.type_id not in (IMAGE_TYPE, MASK_TYPE):
                continue
            batch = materialize_image(value.resolve()).detach().cpu().float().numpy()
            if value.type_id == MASK_TYPE:
                batch = batch[..., None]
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
                    stream=name.replace("image_", "mask_") if value.type_id == MASK_TYPE else name,
                    frame_index=index,
                    frame_count=int(batch.shape[0]),
                )
        return cls.outputs(
            image_a=input_values.get("image_a", ABSENT),
            image_b=input_values.get("image_b", ABSENT),
        )


__all__ = ["NativeImageCompare"]
