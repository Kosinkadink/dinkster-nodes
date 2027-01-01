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


class EmptyQwenImageLayeredLatentImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.qwen.empty_qwen_image_layered_latent_image",
            "model/latent/qwen",
            (
                _integer("width", 640, 16, 16384, step=16),
                _integer("height", 640, 16, 16384, step=16),
                _integer("layers", 3, 0, 16384, step=1),
                _integer("batch_size", 1, 1, 4096, step=None),
            ),
            "Empty Qwen Image Layered Latent",
        )
        return with_identity_replacement(schema, "EmptyQwenImageLayeredLatentImage")

    @classmethod
    def execute(
        cls, *, width: int, height: int, layers: int, batch_size: int = 1
    ) -> Mapping[str, object]:
        torch, management = _runtime()
        samples = torch.zeros(
            [batch_size, 16, layers + 1, height // 8, width // 8],
            device=management.intermediate_device(),
        )
        return cls.outputs(LATENT={"samples": samples, "description": {"kind": "layers"}})
