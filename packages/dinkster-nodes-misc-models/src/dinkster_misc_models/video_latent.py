"""Video latent creation nodes."""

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
    with_identity_replacement,
)
from dinkster_pack_helpers.video_latent import empty_video_latent, video_length_note

_LATENT = TypeExpr.concrete(LATENT_TYPE)


def _integer(name: str, default: int, minimum: int, maximum: int, step: int | None = None) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_INT),
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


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
            Input(
                "length",
                TypeExpr.concrete(CORE_INT),
                default=length,
                widget=NumberWidget(min=1, max=temporal_maximum or maximum, step=temporal_step),
                value_note=video_length_note(temporal_step),
            ),
            _integer("batch_size", 1, 1, batch_maximum),
            Output("LATENT", _LATENT, declared_facts={"latent_kind": Formula('"video"')}),
        ),
    )


class EmptyARVideoLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.misc.models.empty_ar_video_latent",
            "",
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
