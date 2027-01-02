"""Native ACE Step audio text conditioning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    BooleanWidget,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    StringWidget,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import STRING as _STRING

_CATEGORY = "model/conditioning/ace"


_LANGUAGES = (
    "ar",
    "az",
    "bg",
    "bn",
    "ca",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fa",
    "fi",
    "fr",
    "he",
    "hi",
    "hr",
    "ht",
    "hu",
    "id",
    "is",
    "it",
    "ja",
    "ko",
    "la",
    "lt",
    "ms",
    "ne",
    "nl",
    "no",
    "pa",
    "pl",
    "pt",
    "ro",
    "ru",
    "sa",
    "sk",
    "sr",
    "sv",
    "sw",
    "ta",
    "te",
    "th",
    "tl",
    "tr",
    "uk",
    "ur",
    "vi",
    "yue",
    "zh",
    "unknown",
)

_KEYS = (
    "C",
    "C#",
    "Db",
    "D",
    "D#",
    "Eb",
    "E",
    "F",
    "F#",
    "Gb",
    "G",
    "G#",
    "Ab",
    "A",
    "A#",
    "Bb",
    "B",
)

_KEYSCALES = tuple(f"{root} {quality}" for quality in ("major", "minor") for root in _KEYS)


def _text(name: str) -> Input:
    return Input(name, _STRING, widget=StringWidget(multiline=True, dynamic_prompts=True))


class TextEncodeAceStepAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.models.text_encode_ace_step_audio",
            category=_CATEGORY,
            body=(
                Input("clip", _CLIP),
                _text("tags"),
                _text("lyrics"),
                Input(
                    "lyrics_strength",
                    _FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=10.0, step=0.01),
                ),
                Output("CONDITIONING", _CONDITIONING),
            ),
            occupies=("gpu",),
            display_name="Text Encode ACE-Step Audio",
        )
        return with_identity_replacement(schema, "TextEncodeAceStepAudio")

    @classmethod
    def execute(
        cls, *, clip: Any, tags: str, lyrics: str, lyrics_strength: float = 1.0
    ) -> Mapping[str, object]:
        initialize_inference_process()
        conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(tags, lyrics=lyrics))
        return cls.outputs(
            CONDITIONING=conditioning_set_values(conditioning, {"lyrics_strength": lyrics_strength})
        )


class TextEncodeAceStepAudio15(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.models.text_encode_ace_step_audio1_5",
            category=_CATEGORY,
            body=(
                Input("clip", _CLIP),
                _text("tags"),
                _text("lyrics"),
                Input(
                    "seed",
                    _INT,
                    default=0,
                    widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF),
                    after_run="fixed",
                    seed=True,
                ),
                Input("bpm", _INT, default=120, widget=NumberWidget(min=10, max=300)),
                Input(
                    "duration",
                    _FLOAT,
                    default=120.0,
                    widget=NumberWidget(min=0.0, max=2000.0, step=0.1),
                ),
                Input(
                    "timesignature",
                    _COMBO,
                    default="2",
                    widget=ComboWidget(("2", "3", "4", "6")),
                ),
                Input("language", _COMBO, default="en", widget=ComboWidget(_LANGUAGES)),
                Input(
                    "keyscale",
                    _COMBO,
                    default="C major",
                    widget=ComboWidget(_KEYSCALES),
                ),
                Section(
                    "advanced",
                    label="Audio Codes",
                    collapsed=True,
                    rows=(
                        Input(
                            "generate_audio_codes",
                            _BOOLEAN,
                            default=True,
                            tooltip=(
                                "Enable the LLM that generates audio codes. This can be slow but "
                                "will "
                                "increase the quality of the generated audio. Turn this off if you "
                                "are "
                                "giving the model an audio reference."
                            ),
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Input(
                            "cfg_scale",
                            _FLOAT,
                            default=2.0,
                            widget=NumberWidget(min=0.0, max=100.0, step=0.1),
                        ),
                        Input(
                            "temperature",
                            _FLOAT,
                            default=0.85,
                            widget=NumberWidget(min=0.0, max=2.0, step=0.01),
                        ),
                        Input(
                            "top_p",
                            _FLOAT,
                            default=0.9,
                            widget=NumberWidget(min=0.0, max=2000.0, step=0.01),
                        ),
                        Input(
                            "top_k",
                            _INT,
                            default=0,
                            widget=NumberWidget(min=0, max=100),
                        ),
                        Input(
                            "min_p",
                            _FLOAT,
                            default=0.0,
                            widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                        ),
                    ),
                ),
                Output("CONDITIONING", _CONDITIONING),
            ),
            occupies=("gpu",),
            display_name="Text Encode ACE-Step Audio 1.5",
        )
        return with_identity_replacement(schema, "TextEncodeAceStepAudio1.5")

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        tags: str,
        lyrics: str,
        seed: int = 0,
        bpm: int = 120,
        duration: float = 120.0,
        timesignature: str = "2",
        language: str = "en",
        keyscale: str = "C major",
        generate_audio_codes: bool = True,
        cfg_scale: float = 2.0,
        temperature: float = 0.85,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        tokens = clip.tokenize(
            tags,
            lyrics=lyrics,
            bpm=bpm,
            duration=duration,
            timesignature=int(timesignature),
            language=language,
            keyscale=keyscale,
            seed=seed,
            generate_audio_codes=generate_audio_codes,
            cfg_scale=cfg_scale,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        )
        return cls.outputs(CONDITIONING=clip.encode_from_tokens_scheduled(tokens))
