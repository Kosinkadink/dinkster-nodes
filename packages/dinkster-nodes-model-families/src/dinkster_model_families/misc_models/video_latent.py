"""Video latent creation nodes."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    Node,
    NodeSchema,
    Output,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declarations import integer_input as _integer
from dinkster_pack_helpers.video_latent import empty_video_latent


def _schema(
    node_type: str,
    display_name: str,
    category: str,
    *,
    width: int,
    height: int,
    length: int,
    maximum: int = 16384,
    temporal_maximum: int | None = None,
    batch_maximum: int = 4096,
    spatial_minimum: int = 16,
    spatial_step: int = 16,
    temporal_step: int = 4,
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        body=(
            _integer("width", width, spatial_minimum, maximum, spatial_step),
            _integer("height", height, spatial_minimum, maximum, spatial_step),
            _integer("length", length, 1, temporal_maximum or maximum, temporal_step),
            _integer("batch_size", 1, 1, batch_maximum),
            Output("LATENT", _LATENT),
        ),
    )


class EmptyARVideoLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.misc.models.empty_ar_video_latent",
            "Empty AR Video Latent",
            "model/latent/autoregressive",
            width=832,
            height=480,
            length=81,
            maximum=8192,
            temporal_maximum=1024,
            batch_maximum=64,
        )
        return with_identity_replacement(schema, "EmptyARVideoLatent")

    @classmethod
    def execute(
        cls, *, width: int, height: int, length: int, batch_size: int = 1
    ) -> Mapping[str, object]:
        from dinkster_api.v1 import (
            initialize_inference_process,
        )

        initialize_inference_process()
        return cls.outputs(LATENT=empty_video_latent(batch_size, 16, length, 4, height, width, 8))
