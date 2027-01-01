from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    CLIP_TYPE,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    LATENT_TYPE,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    StringWidget,
    TypeExpr,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING


class MiniMaxMusic3TextEncode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.minimax.mini_max_music3_text_encode",
            display_name="MiniMax Music3 Text Encode",
            category="model/conditioning/minimax music",
            description=(
                "Uses a MiniMax Music3 CLIP model to generate the acoustic conditioning sequence."
            ),
            body=(
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                Input(
                    "caption",
                    TypeExpr.concrete(CORE_STRING),
                    widget=StringWidget(multiline=True, dynamic_prompts=True),
                ),
                Input(
                    "lyrics",
                    TypeExpr.concrete(CORE_STRING),
                    widget=StringWidget(multiline=True, dynamic_prompts=True),
                ),
                Input(
                    "seed",
                    TypeExpr.concrete(CORE_INT),
                    default=0,
                    widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF),
                    after_run="fixed",
                    seed=True,
                ),
                Input(
                    "max_duration",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=120.0,
                    widget=NumberWidget(min=0.04, max=360.0, step=0.04),
                    tooltip="Maximum duration in seconds; the model can end the song earlier.",
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "cfg_scale",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=1.5,
                            widget=NumberWidget(min=0.0, max=100.0, step=0.1, precision=2),
                        ),
                        Input(
                            "top_k",
                            TypeExpr.concrete(CORE_INT),
                            default=50,
                            widget=NumberWidget(min=1, max=16384),
                        ),
                    ),
                ),
                Output("CONDITIONING", _CONDITIONING),
                Output("seconds", TypeExpr.concrete(CORE_FLOAT), label="seconds"),
            ),
        )
        return with_identity_replacement(schema, "MiniMaxMusic3TextEncode")

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        caption: str,
        lyrics: str,
        seed: int,
        max_duration: float,
        cfg_scale: float,
        top_k: int,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        ar = importlib.import_module("dinkster_inference.ldm.minimax_music.ar")
        frames = min(ar.MAX_AUDIO_FRAMES, max(1, round(max_duration * ar.AUDIO_FRAMES_PER_SECOND)))
        tokens = clip.tokenize(
            caption,
            lyrics=lyrics,
            seed=seed,
            max_audio_frames=frames,
            cfg_scale=cfg_scale,
            top_k=top_k,
        )
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        for hidden, metadata in conditioning:
            metadata["conditioning_scale"] = torch.ones(
                (hidden.shape[0], 1, 1), device=hidden.device, dtype=hidden.dtype
            )
        return cls.outputs(
            CONDITIONING=conditioning,
            seconds=conditioning[0][0].shape[1] / ar.AUDIO_FRAMES_PER_SECOND,
        )


class ReferenceTimbreAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.minimax.reference_timbre_audio",
            display_name="Set Reference Audio",
            category="model/conditioning",
            description="This node sets the reference audio for ace step 1.5",
            body=(
                Input("conditioning", _CONDITIONING),
                Input("latent", TypeExpr.concrete(LATENT_TYPE), required=False),
                Output("CONDITIONING", _CONDITIONING),
            ),
        )
        return with_identity_replacement(schema, "ReferenceTimbreAudio")

    @classmethod
    def execute(
        cls, *, conditioning: Sequence[Sequence[Any]], latent: object = None
    ) -> Mapping[str, object]:
        if latent is None:
            return cls.outputs(CONDITIONING=conditioning)
        initialize_inference_process()
        samples = materialize_latent(latent)["samples"]
        result: list[list[Any]] = []
        for hidden, metadata in conditioning:
            references = metadata.get("reference_audio_timbre_latents")
            values = [samples] if references is None else references + [samples]
            result.append([hidden, {**metadata, "reference_audio_timbre_latents": values}])
        return cls.outputs(CONDITIONING=result)
