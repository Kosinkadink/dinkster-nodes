"""Native audio file input and waveform preview."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    AUDIO_TYPE,
    CORE_FLOAT,
    CORE_STRING,
    AssetRef,
    AssetWidget,
    CustomWidgetDescriptor,
    FileReader,
    Input,
    LocalAssetRef,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    Section,
    SourceFilenameSpec,
    StringWidget,
    TypeExpr,
    with_identity_replacement,
)

_AUDIO = TypeExpr.concrete(AUDIO_TYPE)


class LoadAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.load_audio",
            display_name="Load Audio",
            category="audio",
            search_terms=("import audio", "open audio", "audio file"),
            body=(
                Input(
                    "audio",
                    TypeExpr.union(ASSET_TYPE, AUDIO_TYPE),
                    widget=AssetWidget(
                        kind="media/audio", accept=("audio/*", "video/*"), allow_upload=True
                    ),
                    source_filename=SourceFilenameSpec("media/audio", "input"),
                    file_reader=FileReader("dinkster.audio.load_audio", "audio", "AUDIO"),
                ),
                Section(
                    "part",
                    label="Part",
                    collapsed=True,
                    rows=(
                        Input(
                            "start",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.0,
                            widget=NumberWidget(min=0, step=0.01),
                        ),
                        Input(
                            "duration",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.0,
                            widget=NumberWidget(min=0, step=0.01),
                            tooltip="Seconds to load; 0 loads to the end.",
                        ),
                    ),
                ),
                Output("AUDIO", _AUDIO, label="audio", preview=True),
                Output("duration", TypeExpr.concrete(CORE_FLOAT)),
            ),
            replacements=tuple(
                ReplacementRule(
                    from_type=source,
                    source_body=(
                        Input(
                            "audio" if upload else "audio_file",
                            TypeExpr.concrete(CORE_STRING),
                            widget=StringWidget(),
                        ),
                        Input(
                            "start_time" if upload else "seek_seconds",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.0,
                            widget=NumberWidget(min=0),
                        ),
                        Input(
                            "duration",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.0,
                            widget=NumberWidget(min=0),
                        ),
                        Output("audio", _AUDIO),
                        Output("duration", TypeExpr.concrete(CORE_FLOAT)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.audio.load_audio",
                            inputs={
                                **({"audio": MappingSource.copy("audio")} if upload else {}),
                                "start": MappingSource.copy(
                                    "start_time" if upload else "seek_seconds"
                                ),
                                "duration": MappingSource.copy("duration"),
                            },
                            outputs={"AUDIO": "audio", "duration": "duration"},
                            warning="" if upload else "The file must be chosen again.",
                            discard_inputs=() if upload else ("audio_file",),
                        ),
                    ),
                    migration=ReplacementMigration(
                        (
                            "audio" if upload else "audio_file",
                            "start_time" if upload else "seek_seconds",
                            "duration",
                        )
                    ),
                )
                for source, upload in (("VHS_LoadAudioUpload", True), ("VHS_LoadAudio", False))
            ),
        )
        identity = with_identity_replacement(schema, "LoadAudio")
        return replace(identity, replacements=(*identity.replacements, *schema.replacements))

    @classmethod
    def execute(
        cls, *, audio: object, start: float = 0, duration: float = 0
    ) -> Mapping[str, object]:
        if min(start, duration) < 0 or not all(map(math.isfinite, (start, duration))):
            raise ValueError("start and duration must be finite and nonnegative")
        if isinstance(audio, Mapping):
            value = cast(dict[str, Any], audio)
            waveform = value["waveform"]
            rate = int(value["sample_rate"])
            first = round(start * rate)
            last = first + round(duration * rate) if duration else None
            if not start and not duration:
                return cls.outputs(AUDIO=value, duration=waveform.shape[-1] / rate)
            waveform = waveform[..., first:last]
            return cls.outputs(
                AUDIO={"waveform": waveform, "sample_rate": rate},
                duration=waveform.shape[-1] / rate,
            )
        if not isinstance(audio, (AssetRef, LocalAssetRef)):
            raise TypeError("audio must be an AssetRef or LocalAssetRef")
        av: Any = importlib.import_module("av")
        np: Any = importlib.import_module("numpy")
        with audio.open() as source, av.open(source) as container:
            if not container.streams.audio:
                raise ValueError("No audio stream found in the file.")
            stream = container.streams.audio[0]
            sample_rate = stream.codec_context.sample_rate
            channels = stream.channels
            frames: list[Any] = []
            first = round(start * sample_rate)
            last = first + round(duration * sample_rate) if duration else None
            position = 0
            origin = (stream.start_time or 0) * (stream.time_base or 0)
            # Compressed streams need decoder preroll before the selected samples.
            seek_start = max(0, start - 1)
            if seek_start and stream.time_base is not None:
                try:
                    container.seek(
                        int((origin + seek_start) / stream.time_base), stream=stream, backward=True
                    )
                except av.error.FFmpegError:
                    container.seek(0)
            for frame in container.decode(streams=stream.index):
                position = (
                    round((frame.pts * frame.time_base - origin) * sample_rate)
                    if frame.pts is not None and frame.time_base is not None
                    else position
                )
                end = position + frame.samples
                if last is not None and position >= last:
                    break
                if end <= first:
                    position = end
                    continue
                samples = frame.to_ndarray()
                if samples.shape[0] != channels:
                    samples = samples.reshape(-1, channels).T
                frames.append(
                    samples[
                        :,
                        max(0, first - position) : min(frame.samples, last - position)
                        if last is not None
                        else None,
                    ]
                )
                position = end
                if last is not None and end >= last:
                    break
            if not frames:
                raise ValueError("No audio frames decoded.")
            waveform = np.concatenate(frames, axis=1)
            if waveform.dtype == np.int16:
                waveform = waveform.astype(np.float32) / (2**15)
            elif waveform.dtype == np.int32:
                waveform = waveform.astype(np.float32) / (2**31)
            elif not np.issubdtype(waveform.dtype, np.floating):
                raise ValueError(f"Unsupported wav dtype: {waveform.dtype}")
        return cls.outputs(
            AUDIO={"waveform": waveform[None], "sample_rate": sample_rate},
            duration=waveform.shape[-1] / sample_rate,
        )


class RecordAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.record_audio",
            display_name="Record Audio",
            category="audio",
            search_terms=("microphone input", "audio capture", "voice input"),
            body=(
                Input(
                    "audio",
                    _AUDIO,
                    pin=False,
                    accepts_storage=True,
                    widget=CustomWidgetDescriptor("AUDIO_RECORD", params={"unfolded": True}),
                ),
                Output("AUDIO", _AUDIO),
            ),
        )
        return with_identity_replacement(schema, "RecordAudio")

    @classmethod
    def execute(cls, *, audio: object) -> Mapping[str, object]:
        return cls.outputs(AUDIO=audio)


class PreviewAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.preview_audio",
            display_name="Preview Audio",
            category="audio",
            description="Preview the audio without saving it to the ComfyUI output directory.",
            search_terms=("preview", "preview audio", "play audio"),
            body=(
                Input("audio", _AUDIO),
                Output("audio", _AUDIO, preview=True),
            ),
            output_node=True,
        )
        return with_identity_replacement(schema, "PreviewAudio")

    @classmethod
    def execute(cls, *, audio: object) -> Mapping[str, object]:
        if audio is None:
            raise ValueError(
                "PreviewAudio: input audio is None (source video may have no audio track)."
            )
        return cls.outputs(audio=audio)
