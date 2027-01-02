"""SD3 triple-encoder text conditioning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    Section,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.prompt_widget import EMBEDDING_PROMPT


class CLIPTextEncodeSD3(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.clip_text_encode_sd3",
            display_name="CLIP Text Encode (SD3)",
            category="model/conditioning/stable diffusion",
            search_terms=("sd3 prompt",),
            body=(
                Input("clip", _CLIP),
                *(
                    Input(
                        name,
                        _STRING,
                        widget=EMBEDDING_PROMPT,
                    )
                    for name in ("clip_l", "clip_g", "t5xxl")
                ),
                Section(
                    "advanced",
                    label="Prompt Padding",
                    collapsed=True,
                    rows=(
                        Input(
                            "empty_padding",
                            _COMBO,
                            widget=ComboWidget(("none", "empty_prompt")),
                        ),
                    ),
                ),
                Output("CONDITIONING", _CONDITIONING),
            ),
        )
        return with_identity_replacement(schema, "CLIPTextEncodeSD3")

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        clip_l: str,
        clip_g: str,
        t5xxl: str,
        empty_padding: str,
    ) -> Mapping[str, object]:
        no_padding = empty_padding == "none"
        tokens = clip.tokenize(clip_g)
        if not clip_g and no_padding:
            tokens["g"] = []

        if not clip_l and no_padding:
            tokens["l"] = []
        else:
            tokens["l"] = clip.tokenize(clip_l)["l"]

        if not t5xxl and no_padding:
            tokens["t5xxl"] = []
        else:
            tokens["t5xxl"] = clip.tokenize(t5xxl)["t5xxl"]

        if len(tokens["l"]) != len(tokens["g"]):
            empty = clip.tokenize("")
            while len(tokens["l"]) < len(tokens["g"]):
                tokens["l"] += empty["l"]
            while len(tokens["l"]) > len(tokens["g"]):
                tokens["g"] += empty["g"]
        return cls.outputs(CONDITIONING=clip.encode_from_tokens_scheduled(tokens))
