"""Mochi video latent creation."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    CORE_INT,
    LATENT_TYPE,
    Formula,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.video_latent import empty_video_latent, video_length_note


class EmptyMochiLatentVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.empty_mochi_latent_video",
            category="model/latent/mochi",
            body=(
                Input(
                    "width",
                    TypeExpr.concrete(CORE_INT),
                    default=848,
                    widget=NumberWidget(min=16, max=16384, step=16),
                ),
                Input(
                    "height",
                    TypeExpr.concrete(CORE_INT),
                    default=480,
                    widget=NumberWidget(min=16, max=16384, step=16),
                ),
                Input(
                    "length",
                    TypeExpr.concrete(CORE_INT),
                    default=25,
                    widget=NumberWidget(min=7, max=16384, step=6),
                    value_note=video_length_note(6),
                ),
                Input(
                    "batch_size",
                    TypeExpr.concrete(CORE_INT),
                    default=1,
                    widget=NumberWidget(min=1, max=4096),
                ),
                Output(
                    "LATENT",
                    TypeExpr.concrete(LATENT_TYPE),
                    declared_facts={"latent_kind": Formula('"video"')},
                ),
            ),
        )
        return with_identity_replacement(schema, "EmptyMochiLatentVideo")

    @classmethod
    def execute(
        cls, *, width: int, height: int, length: int, batch_size: int = 1
    ) -> Mapping[str, object]:
        initialize_inference_process()
        return cls.outputs(LATENT=empty_video_latent(batch_size, 12, length, 6, height, width, 8))
