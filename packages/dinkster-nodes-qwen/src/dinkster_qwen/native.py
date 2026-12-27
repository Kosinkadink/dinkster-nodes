"""Qwen-Image text encoding, sampling and decoding with the native runtime.

`load_qwen_image` gives the ordinary loader nodes handles that CLIP Text Encode, Model
Sampling AuraFlow, KSampler and VAE Decode run in the runtime. The handles name their weight
files and the sampling shift, and nothing else: the runtime's memory pool decides what stays
loaded and where. The VAE is the Wan 2.1 VAE, decoded with the handle Wan uses.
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

_FAMILY = "qwen_image"
_TEXT_WIDTH = 3584
_LATENT_CHANNELS = 16


def _prompt_tensor(value: object) -> Any:
    """The text states of one plain prompt."""
    text, metadata = single_text_conditioning(value)
    if (
        any(item is not None for item in metadata.values())
        or text.ndim != 3
        or text.shape[0] != 1
        or not text.shape[1]
        or text.shape[2] != _TEXT_WIDTH
    ):
        raise ValueError(
            "Native Qwen-Image sampling requires one plain text prompt, without masks, "
            "schedules, reference latents or controls"
        )
    return text


def _text_stream(value: object) -> TextStream:
    """What the sampler is handed of one prompt; the copy `floats` makes is Python's."""
    text = _prompt_tensor(worker_conditioning(value))
    return TextStream(
        {"shape": list(text.shape), "dtype": element_type(text)}, float32_copy_bytes(text)
    )


@dataclass(frozen=True)
class NativeQwenImageClip:
    """The Qwen2.5-VL language model as Qwen-Image's text encoder."""

    weights: Asset
    execution: EncoderExecution = EncoderExecution()

    # Tells the engine that this handle plans its own invocations.
    _dinkster_reservation_plan = "native"

    def with_execution_preferences(
        self, *, max_gpus: int | None, strategy: str | None, device: int | None = None
    ) -> NativeQwenImageClip:
        return replace(self, execution=self.execution.prefer(max_gpus, strategy, device))

    def native_host_plan(self) -> HostPlan:
        return self.execution.plan(
            model_key(_FAMILY, "text", self.weights),
            ({"kind": "qwen25_vl.text", "path": self.weights.local_path()},),
        )

    def tokenize(self, text: str, **options: object) -> str:
        if any(option is not None for option in options.values()):
            raise ValueError("The native Qwen-Image text encoder encodes text alone")
        # The runtime tokenizes when it encodes.
        return text

    def encode_from_tokens_scheduled(self, tokens: str) -> list[list[Any]]:
        path = self.weights.local_path()
        plan = self.native_host_plan()
        with native_pool.use_devices(plan.encoder.devices):
            encoder, grant = self.execution.resident(
                plan,
                f"Text encoder: {self.weights.name}",
                lambda runtime, where, grant, method: runtime.DinksterQwenImageTextEncoder(
                    where, path, grant=grant, **method
                ),
            )
            states = encoder.encode(tokens, grant=grant)
        return [[tensor(states)[None], {}]]


@dataclass(frozen=True)
class NativeQwenImageModel:
    weights: Asset
    devices: int = 1
    strategy: str = "auto"
    # The shift Model Sampling AuraFlow set. Without one the model samples with its own.
    shift: float | None = None
    attention_schedule: str | None = None

    _dinkster_reservation_plan = "native"

    def with_execution_preferences(
        self, *, max_gpus: int | None, attention: str | None, strategy: str | None
    ) -> NativeQwenImageModel:
        # Resolve once so the reservation plan and sampler see the same ceiling.
        devices = allowed_devices(self.devices, max_gpus, unlimited=strategy is not None)
        if strategy is None:
            strategy = self.strategy
        if (devices, strategy) == (self.devices, self.strategy):
            return self
        return replace(self, devices=devices, strategy=strategy)

    def with_native_sampling_shift(self, shift: float) -> NativeQwenImageModel:
        """The model sampled at `shift`, as Model Sampling AuraFlow patches it."""
        return replace(self, shift=float(shift))

    def native_host_plan(self) -> HostPlan:
        return HostPlan(
            model_key(_FAMILY, "diffusion", self.weights),
            ({"kind": "qwen_image.diffusion", "path": self.weights.local_path()},),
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
        if (
            "noise_mask" in source
            or len(shape) != 4
            or shape[:2] != (1, _LATENT_CHANNELS)
            or min(shape[2:]) < 1
        ):
            raise ValueError(
                "Native Qwen-Image sampling requires one unmasked 16-channel image latent"
            )
        # Full denoise from the first sigma of 1 replaces the latent, so only its size is read.
        height, width = shape[2:]
        text = floats(_prompt_tensor(positive)[0])
        unconditional = None if cfg == 1 else floats(_prompt_tensor(negative)[0])
        path = self.weights.local_path()
        plan = self.native_host_plan()
        chosen = sampling_devices(plan, steps, cfg, (shape,))
        with native_pool.use_devices(chosen.devices):
            engine, backends, grant = resident(
                plan.key,
                f"Diffusion: {self.weights.name}",
                lambda runtime, backend, grant: runtime.DinksterQwenImageSampler(
                    path, backends=(backend,), grant=grant
                ),
                devices=chosen.devices,
            )
            context = current_execution_context()

            def dispatched(actual: Any) -> None:
                where, reason = describe_dispatch(self.devices, self.strategy, chosen, actual)
                shift = "its own shift" if self.shift is None else f"shift {self.shift:g}"
                report_log(
                    "info",
                    f"Rust Qwen-Image: {sampler}, {where}, CFG {cfg:g}, {shift}.",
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
                height=height,
                width=width,
                seed=seed,
                steps=steps,
                cfg=cfg,
                sampler=sampler,
                shift=self.shift,
                backends=backends,
                strategy=self.strategy,
                **attention_arguments(self.attention_schedule),
                progress=progress,
                dispatch=dispatched,
                cancelled=context.cancelled if context is not None else None,
                grant=grant,
            )
            report_weight_ranges(engine, self.strategy)
        # Qwen-Image latents carry a frame axis of one, as the standard sampler leaves them.
        return {**source, "samples": tensor(samples)[:, :, None]}


_LANGUAGE_MODEL = "model.layers.27.mlp.gate_proj.weight"
_BEYOND_7B = "model.layers.28.mlp.gate_proj.weight"


def load_qwen_image(kind: str, asset: object) -> object | None:
    """Return a native handle for a Qwen-Image file, else None."""
    if not isinstance(asset, (AssetRef, LocalAssetRef)):
        return None
    if kind == "text-encoder/qwen_image":
        header = safetensors_header(asset, (_LANGUAGE_MODEL, _BEYOND_7B))
        if (
            header is not None
            and header.get(_LANGUAGE_MODEL, ("", []))[1] == [18944, _TEXT_WIDTH]
            and _BEYOND_7B not in header
        ):
            return NativeQwenImageClip(asset)
    elif kind == "vae":
        vae = NativeWanVae.probe(asset)
        # Qwen-Image decodes with the Wan 2.1 VAE, which has 16 latent channels.
        return vae if vae is not None and vae.latent_channels == _LATENT_CHANNELS else None
    elif kind == "diffusion" and asset.local_path().suffix.lower() == ".safetensors":
        if import_module("dinkster_runtime").qwen_image_route_supports(asset.local_path()):
            return NativeQwenImageModel(asset)
    return None
