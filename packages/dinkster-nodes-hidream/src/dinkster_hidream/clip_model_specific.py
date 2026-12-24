"""Model-specific text encoding and tokenizer options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CLIP_TYPE,
    CONDITIONING_TYPE,
    CORE_STRING,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    with_identity_replacement,
)
from dinkster_pack_helpers.prompt_widget import EMBEDDING_PROMPT


class CLIPTextEncodeHiDream(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.hidream.clip_text_encode_hi_dream",
            display_name="CLIP Text Encode (HiDream)",
            category="model/conditioning/hidream",
            search_terms=("hidream prompt",),
            body=(
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                *(
                    Input(
                        name,
                        TypeExpr.concrete(CORE_STRING),
                        widget=EMBEDDING_PROMPT,
                    )
                    for name in ("clip_l", "clip_g", "t5xxl", "llama")
                ),
                Output("CONDITIONING", TypeExpr.concrete(CONDITIONING_TYPE)),
            ),
        )
        return with_identity_replacement(schema, "CLIPTextEncodeHiDream")

    @classmethod
    def execute(
        cls, *, clip: Any, clip_l: str, clip_g: str, t5xxl: str, llama: str
    ) -> Mapping[str, object]:
        tokens = clip.tokenize(clip_g)
        tokens["l"] = clip.tokenize(clip_l)["l"]
        tokens["t5xxl"] = clip.tokenize(t5xxl)["t5xxl"]
        tokens["llama"] = clip.tokenize(llama)["llama"]
        return cls.outputs(CONDITIONING=clip.encode_from_tokens_scheduled(tokens))
