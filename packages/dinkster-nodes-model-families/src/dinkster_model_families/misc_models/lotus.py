"""Frozen Lotus null conditioning."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    with_identity_replacement,
)
from dinkster_pack_helpers.lotus_embedding import lotus_conditioning


class LotusConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.lotus_conditioning",
            category="model/conditioning/lotus",
            body=(Output("conditioning", TypeExpr.concrete(CONDITIONING_TYPE)),),
            occupies=("gpu",),
            display_name="Lotus Conditioning",
        )
        return with_identity_replacement(schema, "LotusConditioning")

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(conditioning=lotus_conditioning())
