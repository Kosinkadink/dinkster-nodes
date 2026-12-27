"""Wan text encoding, sampling and decoding with the native runtime, for the Wan models
that sample a video from text alone: Wan 2.1 T2V and Wan 2.2 TI2V 5B.

`load_wan` gives the ordinary loader nodes handles that CLIP Text Encode, Model Sampling
SD3, KSampler and VAE Decode run in the runtime. The handles name their weight files and
the sampling shift, and nothing else: the runtime's memory pool decides what stays
loaded and where.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any

from dinkster_api.v1 import (
    AssetRef,
    LocalAssetRef,
    current_execution_context,
    materialize_latent,
    report_log,
)
from dinkster_pack_helpers.conditioning import (
    element_type,
    float32_copy_bytes,
    single_text_conditioning,
    worker_conditioning,
)
from dinkster_pack_helpers.native_memory import HostPlan, TextStream, native_pool
from dinkster_pack_helpers.native_ranks import (
    EncoderExecution,
    allowed_devices,
    attention_arguments,
    describe_dispatch,
    report_weight_ranges,
    sampling_devices,
)
from dinkster_pack_helpers.native_stages import (
    Asset,
    NativeWanVae,
    floats,
    model_key,
    resident,
    safetensors_header,
    tensor,
)

# ComfyUI samples a Wan model at this shift when no Model Sampling SD3 node sets one.
_DEFAULT_SHIFT = 8.0
_TEXT_WIDTH = 4096


def _prompt_tensor(value: object) -> Any:
    """The `[1, rows, 4096]` text tensor of one plain prompt."""
    text, metadata = single_text_conditioning(value)
    if (
        metadata.keys() - {"pooled_output"}
        or metadata.get("pooled_output") is not None
        or text.ndim != 3
        or text.shape[0] != 1
        or text.shape[2] != _TEXT_WIDTH
    ):
        raise ValueError(
            "Native Wan sampling requires one plain text prompt, without masks, schedules, "
            "images or controls"
        )
    return text


def _text_stream(value: object) -> TextStream:
    """What the sampler is handed of one prompt. The copy `floats` makes is Python's."""
    text = _prompt_tensor(worker_conditioning(value))
    return TextStream(
        {"shape": list(text.shape), "dtype": element_type(text)}, float32_copy_bytes(text)
    )


@dataclass(frozen=True)
class NativeWanClip:
    umt5: Asset
    execution: EncoderExecution = EncoderExecution()

    # Tells the engine that this handle plans its own invocations.
    _dinkster_reservation_plan = "native"

    def with_execution_preferences(
        self, *, max_gpus: int | None, strategy: str | None, device: int | None = None
    ) -> NativeWanClip:
        return replace(self, execution=self.execution.prefer(max_gpus, strategy, device))

    def native_host_plan(self) -> HostPlan:
        return self.execution.plan(
            model_key("wan", "text", self.umt5),
            ({"kind": "t5.text", "path": self.umt5.local_path()},),
        )

    def tokenize(self, text: str) -> str:
        # The runtime tokenizes when it encodes, with the tokenizer the file carries.
        return text

    def encode_from_tokens_scheduled(self, tokens: str) -> list[list[Any]]:
        path = self.umt5.local_path()
        plan = self.native_host_plan()
        with native_pool.use_devices(plan.encoder.devices):
            encoder, grant = self.execution.resident(
                plan,
                f"Text encoder: {self.umt5.name}",
                lambda runtime, backend, grant, _: runtime.DinksterWanTextEncoder(
                    backend, path, grant=grant
                ),
            )
            text = encoder.encode(tokens, grant=grant)
        return [[tensor(text)[None], {}]]


@dataclass(frozen=True)
class NativeWanModel:
    weights: Asset
    shift: float = _DEFAULT_SHIFT
    devices: int = 1
    strategy: str = "auto"
    attention_schedule: str | None = None

    _dinkster_reservation_plan = "native"

    def with_native_sampling_shift(self, shift: float) -> NativeWanModel:
        """The model sampled at `shift`, as Model Sampling SD3 patches it."""
        return replace(self, shift=float(shift))

    def with_execution_preferences(
        self, *, max_gpus: int | None, attention: str | None, strategy: str | None
    ) -> NativeWanModel:
        # Resolve once so the reservation plan and sampler see the same ceiling.
        devices = allowed_devices(self.devices, max_gpus, unlimited=strategy is not None)
        return replace(self, devices=devices, strategy=strategy or self.strategy)

    def native_host_plan(self) -> HostPlan:
        return HostPlan(
            model_key("wan", "diffusion", self.weights),
            ({"kind": "wan.diffusion", "path": self.weights.local_path()},),
            devices=self.devices,
            sampling={"strategy": self.strategy},
            text=_text_stream,
        )

    def sample_native(
        self,
        *,
        latent: object,
        positive: object,
        negative: object,
        seed: int,
        steps: int,
        cfg: float,
        sampler: str,
        progress: Callable[[int, int], None] | None = None,
    ) -> Mapping[str, object]:
        source = materialize_latent(latent)
        shape = tuple(source["samples"].shape)
        if "noise_mask" in source or len(shape) != 5 or shape[0] != 1:
            raise ValueError(
                "Native Wan sampling requires one video latent without a start image or mask"
            )
        # Full denoise from the first sigma of 1 replaces the latent, so only its size is read.
        _, channels, frames, height, width = shape
        text = floats(_prompt_tensor(positive)[0])
        unconditional = None if cfg == 1 else floats(_prompt_tensor(negative)[0])
        path = self.weights.local_path()
        plan = self.native_host_plan()
        chosen = sampling_devices(plan, steps, cfg, (shape,))
        with native_pool.use_devices(chosen.devices):
            engine, backends, grant = resident(
                plan.key,
                f"Diffusion: {self.weights.name}",
                lambda runtime, backend, grant: runtime.DinksterWanSampler(
                    path, backends=(backend,), grant=grant
                ),
                devices=chosen.devices,
            )
            context = current_execution_context()

            def dispatched(actual: Any) -> None:
                where, reason = describe_dispatch(self.devices, self.strategy, chosen, actual)
                report_log(
                    "info",
                    f"Rust Wan: {sampler}, shift {self.shift:g}, {where}, CFG {cfg:g}.",
                    data={
                        "deviceOrdinals": list(chosen.devices[: actual.ranks]),
                        "preferredSplit": self.strategy,
                        "actualSplit": actual.split,
                        "reason": reason,
                    },
                )

            samples = engine.sample(
                text,
                unconditional,
                channels=channels,
                frames=frames,
                height=height,
                width=width,
                seed=seed,
                steps=steps,
                cfg=cfg,
                shift=self.shift,
                sampler=sampler,
                backends=backends,
                strategy=self.strategy,
                **attention_arguments(self.attention_schedule),
                progress=progress,
                dispatch=dispatched,
                cancelled=context.cancelled if context is not None else None,
                grant=grant,
            )
            report_weight_ranges(engine, self.strategy)
        return {**source, "samples": tensor(samples)}


_UMT5 = "encoder.block.23.layer.0.SelfAttention.q.weight"
# UMT5 gives every block its own position bias; T5 shares the first block's.
_UMT5_BIAS = "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight"
_TOKENIZER = "spiece_model"


def load_wan(kind: str, asset: object) -> object | None:
    """Return a native handle for a Wan file the runtime runs, else None."""
    if not isinstance(asset, (AssetRef, LocalAssetRef)):
        return None
    if kind == "text-encoder/wan":
        header = safetensors_header(asset, (_UMT5, _UMT5_BIAS, _TOKENIZER))
        if (
            header is not None
            and header.get(_UMT5, ("", []))[1] == [4096, 4096]
            and _UMT5_BIAS in header
            and _TOKENIZER in header
        ):
            return NativeWanClip(asset)
    elif kind == "vae":
        return NativeWanVae.probe(asset)
    elif kind == "diffusion" and asset.local_path().suffix.lower() == ".safetensors":
        if import_module("dinkster_runtime").wan_route_supports(asset.local_path()):
            return NativeWanModel(asset)
    return None
