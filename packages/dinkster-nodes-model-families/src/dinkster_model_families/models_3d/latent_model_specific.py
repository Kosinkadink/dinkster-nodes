"""Empty latent layouts for image and 3D model families."""

from __future__ import annotations

import importlib
from collections.abc import Mapping

from dinkster_api.v1 import (
    Node,
    NodeSchema,
    with_identity_replacement,
)
from dinkster_pack_helpers.declarations import integer_input as _integer
from dinkster_pack_helpers.declarations import latent_schema as _schema


class EmptyTrellis2LatentStructure(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.3d.models.empty_trellis2_latent_structure",
            "model/latent/trellis",
            (_integer("batch_size", 1, 1, 4096, step=None),),
            "Empty Trellis2 Latent Structure",
        )
        return with_identity_replacement(schema, "EmptyTrellis2LatentStructure")

    @classmethod
    def execute(cls, *, batch_size: int) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        samples = torch.zeros(batch_size, 32, 16, 16, 16)
        return cls.outputs(
            LATENT={"samples": samples, "type": "trellis2", "description": {"kind": "volume"}}
        )
