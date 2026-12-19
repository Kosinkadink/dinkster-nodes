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


class EmptyLatentHunyuan3Dv2(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.hunyuan.empty_latent_hunyuan3_dv2",
            "model/latent/hunyuan 3d",
            (
                _integer("resolution", 3072, 1, 8192, step=None),
                _integer("batch_size", 1, 1, 4096, step=None),
            ),
            "Empty Hunyuan 3D v2 Latent",
        )
        return with_identity_replacement(schema, "EmptyLatentHunyuan3Dv2")

    @classmethod
    def execute(cls, *, resolution: int, batch_size: int) -> Mapping[str, object]:
        torch, management = _runtime()
        samples = torch.zeros([batch_size, 64, resolution], device=management.intermediate_device())
        return cls.outputs(
            LATENT={"samples": samples, "type": "hunyuan3dv2", "description": {"kind": "volume"}}
        )
