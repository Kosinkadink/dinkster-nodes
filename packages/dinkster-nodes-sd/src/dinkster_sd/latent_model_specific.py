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


class EmptySD3LatentImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.sd.empty_sd3_latent_image",
            "model/latent/stable diffusion",
            _image_inputs(),
            display="Empty SD3 Latent Image",
        )
        return with_identity_replacement(schema, "EmptySD3LatentImage")

    @classmethod
    def execute(cls, *, width: int, height: int, batch_size: int = 1) -> Mapping[str, object]:
        torch, management = _runtime()
        samples = torch.zeros(
            [batch_size, 16, height // 8, width // 8],
            device=management.intermediate_device(),
            dtype=management.intermediate_dtype(),
        )
        return cls.outputs(
            LATENT={
                "samples": samples,
                "downscale_ratio_spacial": 8,
                "description": {"kind": "picture"},
            }
        )
