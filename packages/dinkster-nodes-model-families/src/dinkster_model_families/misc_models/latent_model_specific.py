"""Empty latent layouts for image and 3D model families."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    Node,
    NodeSchema,
    with_identity_replacement,
)
from dinkster_pack_helpers.declarations import image_latent_inputs as _image_inputs
from dinkster_pack_helpers.declarations import latent_runtime as _runtime
from dinkster_pack_helpers.declarations import latent_schema as _schema


class EmptyChromaRadianceLatentImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.misc.models.empty_chroma_radiance_latent_image",
            "model/latent/chroma radiance",
            _image_inputs(),
            display="Empty Chroma Radiance Latent Image",
        )
        return with_identity_replacement(schema, "EmptyChromaRadianceLatentImage")

    @classmethod
    def execute(cls, *, width: int, height: int, batch_size: int = 1) -> Mapping[str, object]:
        torch, management = _runtime()
        samples = torch.zeros(
            (batch_size, 3, height, width), device=management.intermediate_device()
        )
        return cls.outputs(LATENT={"samples": samples, "description": {"kind": "picture"}})
