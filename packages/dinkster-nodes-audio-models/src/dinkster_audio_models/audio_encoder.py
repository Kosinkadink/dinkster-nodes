"""Bound audio encoder checkpoints and native music conditioning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_STRING,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_audio,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import AUDIO as _AUDIO
from dinkster_pack_helpers.declaration_types import AUDIO_ENCODER as _AUDIO_ENCODER


class SheetSage2AudioToABC(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.models.sheet_sage2_audio_to_abc",
            display_name="SheetSage2 Audio to ABC",
            category="model/conditioning/yue2",
            description=(
                "Transcribes vocal and instrumental melodies from music into ABC notation. "
                "Connect abc output to YuE2 Generate Music node and use the matching mode."
            ),
            body=(
                Input("audio_encoder", _AUDIO_ENCODER),
                Input("audio", _AUDIO),
                Input(
                    "mode",
                    TypeExpr.concrete(CORE_COMBO),
                    widget=ComboWidget(options=("melody", "full")),
                    tooltip=(
                        "full: generates melody and chords; melody: generates melody only, "
                        "recommended for covers."
                    ),
                ),
                Output("abc", TypeExpr.list_of(TypeExpr.concrete(CORE_STRING))),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "SheetSage2AudioToABC")

    @classmethod
    def execute(cls, *, audio_encoder: Any, audio: object, mode: str) -> Mapping[str, object]:
        initialize_inference_process()
        source = materialize_audio(audio)
        return cls.outputs(
            abc=audio_encoder.generate_abc(
                source["waveform"], source["sample_rate"], melody_only=mode == "melody"
            )
        )
