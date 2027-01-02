"""Audio measurements and length editing."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    Choice,
    ComboWidget,
    CustomWidgetDescriptor,
    Editor,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    TypeExpr,
    materialize_audio,
)
from dinkster_pack_helpers.declaration_types import AUDIO as _AUDIO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT


def _number(name: str, default: float, *, minimum: float = 0) -> Input:
    return Input(name, _FLOAT, default=default, widget=NumberWidget(min=minimum, step=0.01))


def _units(*, trim: bool = False) -> Choice:
    seconds = [_number("length", 1)]
    frames = [
        Input("frame_count", _INT, label="length", default=1, widget=NumberWidget(min=0, step=1)),
        _number("fps", 24, minimum=0.001),
    ]
    if trim:
        seconds.insert(0, _number("start", 0, minimum=-1e12))
        frames.insert(
            0, Input("start_frame", _INT, label="start", default=0, widget=NumberWidget(step=1))
        )
    return Choice(
        "unit",
        options=(
            Option("seconds", rows=tuple(seconds)),
            Option("frames", rows=tuple(frames)),
        ),
    )


def _seconds(unit: Record, name: str = "length") -> float:
    field = ("frame_count" if name == "length" else "start_frame") if unit.key == "frames" else name
    value = cast(float, unit[field])
    if unit.key == "frames":
        fps = cast(float, unit["fps"])
        if fps <= 0:
            raise ValueError("fps must be positive")
        value /= fps
    if not math.isfinite(value):
        raise ValueError("time must be finite")
    return value


class AudioInfo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.audio.audio_info",
            display_name="Audio Info",
            category="audio",
            body=(
                Input("audio", _AUDIO),
                _number("fps", 24, minimum=0.001),
                Output("duration", _FLOAT),
                Output("sample_rate", _INT, label="sample rate"),
                Output("channels", _INT),
                Output("peak", _FLOAT),
                Output("silent", TypeExpr.concrete(CORE_BOOLEAN)),
                Output("frames", _INT),
            ),
        )

    @classmethod
    def execute(cls, *, audio: object, fps: float = 24) -> Mapping[str, object]:
        value = materialize_audio(audio)
        waveform: Any = value["waveform"]
        rate = cast(int, value["sample_rate"])
        if fps <= 0 or not math.isfinite(fps):
            raise ValueError("fps must be positive and finite")
        duration = waveform.shape[-1] / rate
        peak = float(waveform.abs().max()) if waveform.numel() else 0.0
        return cls.outputs(
            duration=duration,
            sample_rate=rate,
            channels=waveform.shape[1],
            peak=peak,
            silent=peak == 0,
            frames=math.ceil(duration * fps),
        )


class FitAudioToLength(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.audio.fit_audio_to_length",
            display_name="Fit Audio to Length",
            category="audio",
            body=(
                Input("audio", _AUDIO),
                Choice("by", options=(Option("pad"), Option("loop"), Option("trim"))),
                _units(),
                Output("audio", _AUDIO),
            ),
        )

    @classmethod
    def execute(cls, *, audio: object, by: Record, unit: Record) -> Mapping[str, object]:
        value = materialize_audio(audio)
        waveform: Any = value["waveform"]
        rate = cast(int, value["sample_rate"])
        length = round(_seconds(unit) * rate)
        if length < 0:
            raise ValueError("length must be nonnegative")
        current = waveform.shape[-1]
        if by.key == "trim":
            result = waveform[..., :length]
        elif by.key == "pad":
            result = importlib.import_module("torch.nn.functional").pad(
                waveform, (0, max(0, length - current))
            )
        elif by.key == "loop":
            if not current and length:
                raise ValueError("cannot loop empty audio")
            result = (
                waveform.repeat(1, 1, math.ceil(length / current))[..., :length]
                if current
                else waveform
            )
        else:
            raise ValueError("unknown fit method")
        return cls.outputs(audio={"waveform": result, "sample_rate": rate})


class TrimAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.trim_audio",
            display_name="Trim Audio",
            category="audio",
            search_terms=("Trim Audio Duration",),
            body=(
                Input("audio", _AUDIO),
                Editor(
                    "waveform",
                    CustomWidgetDescriptor(
                        "TRIM",
                        {"unfolded": True, "fromInputs": True, "audio": True},
                        reads={"audio": "audio", "fps": "unit.fps"},
                        writes={
                            "start": "unit.start",
                            "length": "unit.length",
                            "start_frame": "unit.start_frame",
                            "frame_count": "unit.frame_count",
                        },
                    ),
                ),
                _units(trim=True),
                Output("audio", _AUDIO),
            ),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    from_type="TrimAudioDuration",
                    migration=ReplacementMigration(("audio", "start_index", "duration")),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"unit": "seconds"},
                            inputs={
                                "audio": MappingSource.copy("audio"),
                                "unit.start": MappingSource.copy("start_index"),
                                "unit.length": MappingSource.copy("duration"),
                            },
                            outputs={"audio": "AUDIO"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, audio: object, unit: Record) -> Mapping[str, object]:
        value = materialize_audio(audio)
        waveform: Any = value["waveform"]
        rate = cast(int, value["sample_rate"])
        start = round(_seconds(unit, "start") * rate)
        if start < 0:
            start += waveform.shape[-1]
        start = max(0, min(start, waveform.shape[-1]))
        length = round(_seconds(unit) * rate)
        if length < 0:
            raise ValueError("length must be nonnegative")
        return cls.outputs(
            audio={"waveform": waveform[..., start : start + length], "sample_rate": rate}
        )


class JoinAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.join_audio",
            display_name="Join Audio",
            category="audio",
            search_terms=("Concatenate Audio",),
            body=(
                Output("audio", _AUDIO, own_row=True),
                Group(
                    "clips",
                    value=Input("audio", _AUDIO),
                    min_members=1,
                    keys=Numbered("audio", start=1),
                ),
                _number("gap", 0),
                _number("crossfade", 0),
            ),
        )
        rules: list[ReplacementRule] = []
        for source, reverse in (("AudioConcat", "before"), ("AudioConcatenate", "left")):
            cases: list[ReplacementCase] = []
            for direction, names in ((reverse, ("audio2", "audio1")), (None, ("audio1", "audio2"))):
                cases.append(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.value_equals("direction", direction)
                        if direction is not None
                        else None,
                        input_families={
                            "clips": InputFamilyMapping.from_members(
                                *(
                                    InputFamilyMember.build(
                                        f"audio{i}", inputs={"audio": MappingSource.copy(name)}
                                    )
                                    for i, name in enumerate(names, 1)
                                )
                            )
                        },
                        outputs={"audio": "AUDIO"},
                    )
                )
            rules.append(
                ReplacementRule(
                    from_type=source,
                    migration=ReplacementMigration(("audio1", "audio2", "direction")),
                    source_body=(
                        Input("audio1", _AUDIO),
                        Input("audio2", _AUDIO),
                        Input(
                            "direction",
                            TypeExpr.concrete(CORE_COMBO),
                            default="right" if source == "AudioConcatenate" else "after",
                            widget=ComboWidget(
                                options=("right", "left")
                                if source == "AudioConcatenate"
                                else ("after", "before")
                            ),
                        ),
                        Output("AUDIO", _AUDIO),
                    ),
                    cases=tuple(cases),
                )
            )
        return replace(schema, replacements=tuple(rules))

    @classmethod
    def execute(
        cls, *, clips: Members[Item], gap: float = 0, crossfade: float = 0
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        values: list[Any] = [materialize_audio(member.value) for member in clips]
        if not values:
            raise ValueError("at least one audio input is required")
        if min(gap, crossfade) < 0 or not all(map(math.isfinite, (gap, crossfade))):
            raise ValueError("gap and crossfade must be finite and nonnegative")
        rate = max(int(value["sample_rate"]) for value in values)
        channels = max(value["waveform"].shape[1] for value in values)
        waveforms: list[Any] = []
        for value in values:
            waveform = value["waveform"]
            if value["sample_rate"] != rate:
                waveform = importlib.import_module("dinkster_inference.audio").resample(
                    waveform, value["sample_rate"], rate
                )
            if waveform.shape[1] == 1:
                waveform = waveform.expand(-1, channels, -1)
            if waveform.shape[1] != channels:
                raise ValueError("audio channel counts must match or be mono")
            waveforms.append(waveform)
        result = waveforms[0]
        for waveform in waveforms[1:]:
            if gap:
                result = torch.cat(
                    (result, result.new_zeros((*result.shape[:-1], round(gap * rate)))), dim=-1
                )
            overlap = min(round(crossfade * rate), result.shape[-1], waveform.shape[-1])
            if overlap:
                weight = torch.linspace(
                    0, 1, overlap + 2, device=result.device, dtype=result.dtype
                )[1:-1]
                blend = result[..., -overlap:] * (1 - weight) + waveform[..., :overlap] * weight
                result = torch.cat((result[..., :-overlap], blend, waveform[..., overlap:]), dim=-1)
            else:
                result = torch.cat((result, waveform), dim=-1)
        return cls.outputs(audio={"waveform": result, "sample_rate": rate})
