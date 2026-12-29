"""Save audio in the selected format to a mounted place."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_STRING,
    MOUNT_TYPE,
    AssetError,
    AssetWriter,
    Choice,
    ComboWidget,
    Editor,
    Formula,
    Input,
    MappingSource,
    MirrorBinding,
    MountSnapshotWriter,
    MountWidget,
    Node,
    NodeSchema,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    SaveTargetWidget,
    StringWidget,
    TypeExpr,
    Use,
    attach_saved_artifact,
    materialize_audio,
)
from dinkster_pack_helpers.declaration_types import AUDIO as _AUDIO
from dinkster_pack_helpers.media_output import media_output

_AUDIO_LIMIT = 256 * 1024 * 1024
_MP3 = ("V0", "128k", "320k")
_OPUS = ("64k", "96k", "128k", "192k", "320k")


class SaveAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        def quality(options: tuple[str, ...], default: str) -> Input:
            return Input(
                "quality",
                TypeExpr.concrete(CORE_COMBO),
                default=default,
                widget=ComboWidget(options=options),
            )

        schema = NodeSchema(
            node_type="dinkster.audio.save_audio",
            display_name="Save Audio",
            mirror_bindings={"original": MirrorBinding("audio")},
            category="audio",
            search_terms=(
                "Save Audio (Advanced)",
                "Save Audio (FLAC)",
                "Save Audio (MP3)",
                "Save Audio (Opus)",
                "export wav",
            ),
            body=(
                Input("audio", _AUDIO),
                Row(
                    rows=(
                        Input(
                            "filename_prefix",
                            TypeExpr.concrete(CORE_STRING),
                            default="audio/Dinkster",
                            widget=StringWidget(multiline=False),
                        ),
                        Input(
                            "mount",
                            TypeExpr.concrete(MOUNT_TYPE),
                            required=False,
                            default=None,
                            widget=MountWidget(),
                        ),
                    )
                ),
                Editor(
                    "target", SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"})
                ),
                Choice(
                    "format",
                    shared=(quality(_MP3, "V0"),),
                    options=(
                        Option("flac"),
                        Option("mp3", rows=(Use("quality"),)),
                        Option(
                            "opus",
                            rows=(
                                Use("quality", default="128k", widget=ComboWidget(options=_OPUS)),
                            ),
                        ),
                        Option(
                            "wav",
                            rows=(
                                Input(
                                    "bit_depth",
                                    TypeExpr.concrete(CORE_COMBO),
                                    label="bit depth",
                                    default="16",
                                    widget=ComboWidget(options=("16", "24", "32 float")),
                                ),
                            ),
                        ),
                    ),
                ),
                Output("audio", _AUDIO, preview=True, mirror=Formula("original")),
            ),
            output_node=True,
            idempotent=False,
        )
        rules: list[ReplacementRule] = []
        for source, formats in (
            ("SaveAudio", ("flac",)),
            ("SaveAudioMP3", ("mp3",)),
            ("SaveAudioOpus", ("opus",)),
            ("SaveAudioAdvanced", ("mp3", "opus", "flac")),
        ):
            cases: list[ReplacementCase] = []
            for kind in formats:
                inputs = {
                    "audio": MappingSource.copy("audio"),
                    "filename_prefix": MappingSource.copy("filename_prefix"),
                }
                if kind != "flac":
                    inputs["format.quality"] = MappingSource.copy("quality")
                cases.append(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.value_equals("format", kind)
                        if len(formats) > 1 and kind != "flac"
                        else None,
                        slot_variants={"format": kind},
                        inputs=inputs,
                        outputs={"audio": "audio"},
                    )
                )
            historical = ("audio", "filename_prefix")
            if source == "SaveAudioAdvanced":
                historical += ("format", "quality")
            elif source != "SaveAudio":
                historical += ("quality",)
            rules.append(
                ReplacementRule(
                    from_type=source,
                    migration=ReplacementMigration(historical),
                    cases=tuple(cases),
                )
            )
        return replace(schema, replacements=tuple(rules))

    @classmethod
    def execute(
        cls,
        *,
        audio: object,
        format: Record,
        filename_prefix: str = "audio/Dinkster",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        kind = format.key
        if kind not in ("flac", "mp3", "opus", "wav"):
            raise ValueError("unsupported audio format")
        quality = format.get("quality")
        if kind == "mp3" and quality not in _MP3 or kind == "opus" and quality not in _OPUS:
            raise ValueError("unsupported audio quality")
        bits = format.get("bit_depth", "16")
        if kind == "wav" and bits not in ("16", "24", "32 float"):
            raise ValueError("unsupported WAV bit depth")
        value = materialize_audio(audio)
        waveform: Any = value["waveform"]
        rate = cast(int, value["sample_rate"])
        if waveform.ndim != 3 or not waveform.shape[0] or not waveform.shape[-1]:
            raise ValueError("audio must contain a nonempty [batch, channels, samples] waveform")
        if waveform.shape[1] not in (1, 2) or rate <= 0 or not bool(waveform.isfinite().all()):
            raise ValueError(
                "audio must have one or two finite channels and a positive sample rate"
            )
        if kind == "opus":
            encoded_rate = next((r for r in (8000, 12000, 16000, 24000, 48000) if rate <= r), 48000)
            if rate != encoded_rate:
                waveform = importlib.import_module("dinkster_inference.audio").resample(
                    waveform, rate, encoded_rate
                )
                rate = encoded_rate
        snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT")
        if not snapshot:
            raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
        writer = AssetWriter(MountSnapshotWriter(snapshot))
        av = importlib.import_module("av")
        codec = {
            "flac": "flac",
            "mp3": "libmp3lame",
            "opus": "libopus",
            "wav": {"16": "pcm_s16le", "24": "pcm_s24le", "32 float": "pcm_f32le"}[str(bits)],
        }[kind]
        for index, clip in enumerate(waveform):
            target = writer.output_target(
                filename_prefix.replace("%batch_num%", str(index)), mount=mount
            )
            layout = "mono" if clip.shape[0] == 1 else "stereo"
            if kind == "wav":
                sample_bytes = {"16": 2, "24": 3, "32 float": 4}[str(bits)]
                if clip.numel() * sample_bytes > _AUDIO_LIMIT:
                    raise ValueError(f"WAV samples exceed output limit of {_AUDIO_LIMIT} bytes")
            with media_output(_AUDIO_LIMIT) as output:
                with av.open(output, "w", format="ogg" if kind == "opus" else kind) as container:
                    stream = container.add_stream(codec, rate=rate, layout=layout)
                    if quality == "V0":
                        stream.codec_context.qscale = 1
                    elif quality:
                        stream.bit_rate = int(str(quality)[:-1]) * 1000
                    for start in range(0, clip.shape[-1], 16384):
                        samples = clip[:, start : start + 16384].detach().cpu().movedim(0, 1)
                        frame = av.AudioFrame.from_ndarray(
                            samples.reshape(1, -1).float().numpy(), format="flt", layout=layout
                        )
                        frame.sample_rate = rate
                        frame.pts = start
                        container.mux(stream.encode(frame))
                    container.mux(stream.encode(None))
                output.seek(0)
                ref = writer.save_stream(
                    target,
                    output,
                    suffix=f".{kind}",
                    media_type={
                        "flac": "audio/flac",
                        "mp3": "audio/mpeg",
                        "opus": "audio/ogg",
                        "wav": "audio/wav",
                    }[kind],
                    limit=_AUDIO_LIMIT,
                )
                attach_saved_artifact(ref.to_wire())
        return cls.outputs(audio=audio)
