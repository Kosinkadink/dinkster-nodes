"""Empty latent layouts for image and 3D model families."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    Node,
    NodeSchema,
    with_identity_replacement,
)
from dinkster_pack_helpers.declarations import integer_input as _integer
from dinkster_pack_helpers.declarations import latent_runtime as _runtime
from dinkster_pack_helpers.declarations import latent_schema as _schema


class EmptyHiDreamO1LatentImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.hidream.empty_hi_dream_o1_latent_image",
            "model/latent/hidream",
            (
                _integer("width", 2048, 64, 4096, step=32),
                _integer("height", 2048, 64, 4096, step=32),
                _integer("batch_size", 1, 1, 64, step=None),
            ),
            "Empty HiDream-O1 Latent Image",
            "Empty pixel-space latent for HiDream-O1-Image. The model was "
            "trained at ~4 megapixels; lower resolutions go off-distribution "
            "and quality regresses noticeably. Trained resolutions: "
            "2048x2048, 2304x1728, 1728x2304, 2560x1440, 1440x2560, "
            "2496x1664, 1664x2496, 3104x1312, 1312x3104, 2304x1792, 1792x2304.",
        )
        return with_identity_replacement(schema, "EmptyHiDreamO1LatentImage")

    @classmethod
    def execute(cls, *, width: int, height: int, batch_size: int = 1) -> Mapping[str, object]:
        torch, management = _runtime()
        samples = torch.zeros(
            (batch_size, 3, height, width), device=management.intermediate_device()
        )
        return cls.outputs(LATENT={"samples": samples, "description": {"kind": "picture"}})
