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


class EmptyFlux2LatentImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.flux.empty_flux2_latent_image",
            "model/latent/flux",
            _image_inputs(),
            "Empty Flux 2 Latent",
        )
        return with_identity_replacement(schema, "EmptyFlux2LatentImage")

    @classmethod
    def execute(cls, *, width: int, height: int, batch_size: int = 1) -> Mapping[str, object]:
        torch, management = _runtime()
        samples = torch.zeros(
            [batch_size, 128, height // 16, width // 16], device=management.intermediate_device()
        )
        return cls.outputs(LATENT={"samples": samples, "description": {"kind": "picture"}})
