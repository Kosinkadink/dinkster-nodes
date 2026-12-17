"""Asset-backed MiniMax H3 text and empty AV sampling with the native runtime."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any

from dinkster_api.v1 import (
    AssetRef,
    AssetWidget,
    Input,
    LocalAssetRef,
    Node,
    NodeSchema,
    Output,
    obtain_resident,
)
from dinkster_inference_wire.conditioning import (
    ConditioningChannel,
    ConditioningRecord,
    ConditioningSet,
    PayloadDescriptor,
    PayloadReference,
)
from dinkster_inference_wire.conditioning_wire import (
    ConditioningCarrier,
    PayloadBinding,
    make_conditioning_carrier,
)
from dinkster_pack_helpers.declaration_types import ASSET, CLIP, MODEL
from dinkster_pack_helpers.declarations import integer_input
from dinkster_pack_helpers.native_memory import native_pool
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent

type Asset = AssetRef | LocalAssetRef
_SPACE = "minimax_h3.qwen3_vl"


def _key(purpose: str, asset: Asset, devices: int = 1) -> str:
    asset.local_path()
    identity = (
        ("verified", asset.digest) if isinstance(asset, AssetRef) else ("local", asset.binding)
    )
    return json.dumps(["minimax_h3", purpose, identity, os.getenv("DK_BACKEND"), devices])


def _engine(asset: Asset, *, encoder: bool, devices: int = 1) -> Any:
    key = _key("encoder" if encoder else "diffusion", asset, devices)

    def load() -> Any:
        runtime = import_module("dinkster_runtime")
        backends = tuple(runtime.DinksterBackend(device_ordinal=i) for i in range(devices))
        for backend in backends:
            native_pool.track(backend)
        if encoder:
            return runtime.DinksterQwen3VlEncoder(backends[0], asset.local_path())
        return runtime.DinksterDiffusionSampler(asset.local_path(), backends=backends)

    # The physical pools charge weights. The resident owns only their lifetime.
    return obtain_resident(key, load, ram_bytes=lambda _: 0)


def _text_record(binding: PayloadBinding) -> ConditioningSet:
    descriptor = PayloadDescriptor(
        PayloadReference(binding.reference_id), binding.shape, "F32", _SPACE
    )
    return ConditioningSet((ConditioningRecord(((ConditioningChannel.TEXT, descriptor),)),))


def _text(value: object) -> memoryview[float]:
    if not isinstance(value, ConditioningCarrier) or len(value.bindings) != 1:
        raise ValueError("Expected one MiniMax H3 text conditioning")
    binding = value.bindings[0]
    if (
        not isinstance(binding, PayloadBinding)
        or binding.dtype != "F32"
        or binding.space != _SPACE
        or len(binding.shape) != 3
        or binding.shape[0] != 1
        or value.conditioning != _text_record(binding)
    ):
        raise ValueError("Expected plain MiniMax H3 text without guides, masks or schedules")
    return memoryview(binding.data).cast("f", binding.shape[1:])


def _empty_stream(value: object, prefix: tuple[int, ...], rank: int) -> EncodedLatentTensor:
    if (
        not isinstance(value, EncodedLatentTensor)
        or value.dtype != "float32"
        or len(value.shape) != rank
        or value.shape[: len(prefix)] != prefix
        or min(value.shape) < 1
        or len(value.data) != 4 * math.prod(value.shape)
        or value.data.count(0) != len(value.data)
    ):
        raise ValueError("Native MiniMax H3 sampling requires empty float32 AV latents")
    return value


@dataclass(frozen=True)
class _Clip:
    weights: Asset
    tokenizer: Asset

    def tokenize(self, prompt: str) -> list[int]:
        tokenizer = obtain_resident(
            _key("tokenizer", self.tokenizer),
            lambda: import_module("tokenizers").Tokenizer.from_buffer(self.tokenizer.read_bytes()),
            ram_bytes=lambda _: self.tokenizer.size,
        )
        return tokenizer.encode(prompt, add_special_tokens=False).ids or [151643]

    def encode_from_tokens_scheduled(self, tokens: list[int]) -> ConditioningCarrier:
        encoded = _engine(self.weights, encoder=True).encode_buffer(tokens)
        binding = PayloadBinding("text", (1, *encoded.shape), "F32", _SPACE, encoded.tobytes())
        return make_conditioning_carrier(_text_record(binding), (binding,))


@dataclass(frozen=True)
class _Model:
    weights: Asset
    devices: int
    windows: dict[str, object] | None = None

    def with_native_context(self, **temporal: object) -> _Model:
        return replace(self, windows={"temporal": temporal})

    def sample_native(
        self,
        *,
        latent: Mapping[str, Any],
        positive: ConditioningCarrier,
        negative: ConditioningCarrier,
        seed: int,
        steps: int,
        cfg: float,
        sampler: str,
    ) -> Mapping[str, object]:
        samples = latent["samples"]
        if (
            not isinstance(samples, EncodedMultiStreamLatent)
            or samples.roles != ("video", "audio")
            or latent.keys() - {"samples", "stream_metadata"}
        ):
            raise ValueError(
                "Expected empty MiniMax H3 video and audio without masks or batch indices"
            )
        video = _empty_stream(samples.streams[0][1], (1, 24), 5)
        audio = _empty_stream(samples.streams[1][1], (1, 32, 2), 4)
        pos, neg = _text(positive), _text(negative)
        engine = _engine(self.weights, encoder=False, devices=self.devices)
        outputs = engine.sample_empty_av(
            pos,
            neg if cfg != 1 else None,
            frames=video.shape[2],
            height=video.shape[3],
            width=video.shape[4],
            audio_frames=audio.shape[3],
            seed=seed,
            steps=steps,
            cfg=cfg,
            sampler=sampler,
            windows=self.windows,
        )
        streams = tuple(
            (role, EncodedLatentTensor("float32", view.shape, view.tobytes()))
            for role, view in zip(samples.roles, outputs, strict=True)
        )
        return {**latent, "samples": EncodedMultiStreamLatent(streams)}


class LoadNativeMiniMaxH3(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.minimax.load_native_h3",
            display_name="Load Native MiniMax H3",
            category="model/loaders",
            description=(
                "Use an empty AV latent, simple schedule and full denoise. "
                "Disable FreeNoise for context windows."
            ),
            body=(
                Input(
                    "model",
                    ASSET,
                    widget=AssetWidget(kind="model/diffusion", accept=(".safetensors",)),
                ),
                Input(
                    "encoder",
                    ASSET,
                    widget=AssetWidget(kind="model/text-encoder", accept=(".safetensors",)),
                ),
                Input("tokenizer", ASSET, widget=AssetWidget(accept=(".json",))),
                integer_input("devices", 1, 1, 2),
                Output("MODEL", MODEL),
                Output("CLIP", CLIP),
            ),
        )

    @classmethod
    def execute(
        cls, *, model: Asset, encoder: Asset, tokenizer: Asset, devices: int = 1
    ) -> Mapping[str, object]:
        if devices not in (1, 2):
            raise ValueError("Expected one or two assigned CUDA devices")
        for asset in (model, encoder, tokenizer):
            asset.local_path()
        return cls.outputs(MODEL=_Model(model, devices), CLIP=_Clip(encoder, tokenizer))
