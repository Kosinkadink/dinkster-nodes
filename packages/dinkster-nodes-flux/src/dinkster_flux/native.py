"""Flux.1 dev text encoding, sampling and decoding with the native runtime.

`load_flux` gives the ordinary loader nodes handles that CLIP Text Encode, KSampler and
VAE Decode run in the runtime. The handles name their weight files and nothing else: the
runtime's memory pool decides what stays loaded and where.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any, cast

from dinkster_api.v1 import (
    AssetRef,
    InvocationView,
    LocalAssetRef,
    ReservationRequest,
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
from dinkster_pack_helpers.model_file_loaders import local_model_revision
from dinkster_pack_helpers.native_memory import HostPlan, TextStream, native_pool
from dinkster_pack_helpers.native_ranks import (
    allowed_devices,
    describe_dispatch,
    sampling_devices,
)

type Asset = AssetRef | LocalAssetRef

# ComfyUI gives a Flux.1 dev prompt this guidance when no node sets one.
_DEFAULT_GUIDANCE = 3.5
_TEXT_WIDTH = 4096
_POOLED_WIDTH = 768


def _key(purpose: str, *assets: Asset) -> str:
    identities = [
        ("verified", a.digest) if isinstance(a, AssetRef) else ("local", local_model_revision(a)[1])
        for a in assets
    ]
    return json.dumps(["flux1", purpose, identities, os.getenv("DK_BACKEND")])


def _resident(
    key: str,
    name: str,
    load: Callable[[Any, Any, Any], Any],
    *,
    devices: tuple[int, ...] | None = None,
) -> tuple[Any, tuple[Any, ...], Any]:
    """Return the engine under `key`, loading it once, the backends it runs on for this
    invocation (the first device, or those of the ordinals in `devices`) and the grant
    this call runs it under.

    An engine given `devices` is a sampler: it loads on the first of them, and adds a
    replica on each of them it has no rank on yet. In a worker that manages memory the
    engine loads under the call's grant, and every call on it passes that grant: an
    engine an earlier call loaded runs for this one only under this call's own. A direct
    caller has none.
    """
    runtime = import_module("dinkster_runtime")
    backends, grant = native_pool.backends(1 if devices is None else devices)
    engine = native_pool.obtain_model(key, lambda: load(runtime, backends[0], grant), grant)
    if devices is not None:
        # The primary packs each block once, and replicas copy what it kept on the host.
        engine.ensure_backends(backends, grant)
    native_pool.model_loaded(engine)
    native_pool.label_model(engine, name)
    return engine, backends, grant


def _floats(tensor: Any) -> memoryview[float]:
    numpy = import_module("numpy")
    return memoryview(numpy.ascontiguousarray(tensor.detach().cpu().float().numpy()))


def _tensor(view: memoryview[float]) -> Any:
    return import_module("torch").from_numpy(import_module("numpy").asarray(view))


def _prompt_tensors(value: object) -> tuple[Any, Any, float]:
    """The text and pooled tensors of one plain prompt, and its guidance."""
    text, metadata = single_text_conditioning(value)
    pooled = metadata.get("pooled_output")
    guidance = metadata.get("guidance", _DEFAULT_GUIDANCE)
    if (
        metadata.keys() - {"pooled_output", "guidance"}
        or not isinstance(guidance, (int, float))
        or text.ndim != 3
        or text.shape[0] != 1
        or text.shape[2] != _TEXT_WIDTH
        or pooled is None
        or tuple(pooled.shape) != (1, _POOLED_WIDTH)
    ):
        raise ValueError(
            "Native Flux sampling requires one plain text prompt with a guidance value, "
            "without masks, schedules, references or controls"
        )
    return text, pooled, float(guidance)


def _prompt(value: object) -> tuple[memoryview[float], memoryview[float], float]:
    text, pooled, guidance = _prompt_tensors(value)
    return _floats(text[0]), _floats(pooled[0]), guidance


def _text_stream(value: object) -> TextStream:
    """What the sampler is handed of one prompt. The runtime counts its copy of the
    pooled vector with the text; the copies `_floats` makes of either are Python's."""
    text, pooled, _ = _prompt_tensors(worker_conditioning(value))
    return TextStream(
        {"shape": list(text.shape), "dtype": element_type(text)},
        float32_copy_bytes(text) + float32_copy_bytes(pooled),
    )


@dataclass(frozen=True)
class NativeFluxClip:
    clip_l: Asset
    t5xxl: Asset

    # Tells the engine that this handle plans its own invocations.
    _dinkster_reservation_plan = "native"

    def native_host_plan(self) -> HostPlan:
        return HostPlan(
            _key("text", self.clip_l, self.t5xxl),
            (
                {"kind": "clip.text", "path": self.clip_l.local_path()},
                {"kind": "t5.text", "path": self.t5xxl.local_path()},
            ),
        )

    def tokenize(self, text: str) -> str:
        # The runtime tokenizes for both encoders when it encodes.
        return text

    def encode_from_tokens_scheduled(self, tokens: str) -> list[list[Any]]:
        clip_l, t5xxl = self.clip_l.local_path(), self.t5xxl.local_path()
        with native_pool.use_devices(1):
            encoder, _, grant = _resident(
                self.native_host_plan().key,
                f"Text encoders: {self.clip_l.name}, {self.t5xxl.name}",
                lambda runtime, backend, grant: runtime.DinksterFluxTextEncoder(
                    backend, clip_l, t5xxl, grant=grant
                ),
            )
            text, pooled = encoder.encode(tokens, grant=grant)
        return [[_tensor(text)[None], {"pooled_output": _tensor(pooled)[None]}]]


@dataclass(frozen=True)
class NativeFluxModel:
    weights: Asset
    devices: int = 1
    strategy: str = "auto"

    _dinkster_reservation_plan = "native"

    def with_execution_preferences(
        self, *, max_gpus: int | None, attention: str | None, strategy: str | None
    ) -> NativeFluxModel:
        # Resolve once so the reservation plan and sampler see the same ceiling.
        devices = allowed_devices(self.devices, max_gpus, unlimited=strategy is not None)
        if strategy is None:
            strategy = self.strategy
        if (devices, strategy) == (self.devices, self.strategy):
            return self
        return replace(self, devices=devices, strategy=strategy)

    def native_host_plan(self) -> HostPlan:
        return HostPlan(
            _key("diffusion", self.weights),
            ({"kind": "flux1.diffusion", "path": self.weights.local_path()},),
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
        if "noise_mask" in source or len(shape) != 4 or shape[0] != 1:
            raise ValueError("Native Flux sampling requires one unmasked image latent")
        # Full denoise from the first sigma of 1 replaces the latent, so only its size is read.
        _, _, height, width = shape
        prompt = _prompt(positive)
        unconditional = None if cfg == 1 else _prompt(negative)
        path = self.weights.local_path()
        plan = self.native_host_plan()
        chosen = sampling_devices(plan, steps, cfg, (shape,))
        with native_pool.use_devices(chosen.devices):
            engine, backends, grant = _resident(
                plan.key,
                f"Diffusion: {self.weights.name}",
                lambda runtime, backend, grant: runtime.DinksterFluxSampler(
                    path, backends=(backend,), grant=grant
                ),
                devices=chosen.devices,
            )
            context = current_execution_context()

            def dispatched(actual: Any) -> None:
                where, reason = describe_dispatch(self.devices, self.strategy, chosen, actual)
                report_log(
                    "info",
                    f"Rust Flux: {sampler}, {where}, CFG {cfg:g}.",
                    data={
                        "deviceOrdinals": list(chosen.devices[: actual.ranks]),
                        "preferredSplit": self.strategy,
                        "actualSplit": actual.split,
                        "reason": reason,
                    },
                )

            samples = engine.sample(
                prompt,
                unconditional,
                height=height,
                width=width,
                seed=seed,
                steps=steps,
                cfg=cfg,
                sampler=sampler,
                backends=backends,
                strategy=self.strategy,
                progress=progress,
                dispatch=dispatched,
                cancelled=context.cancelled if context is not None else None,
                grant=grant,
            )
        return {**source, "samples": _tensor(samples)}


@dataclass(frozen=True)
class NativeFluxVae:
    asset: Asset

    def plan_native_decode(
        self, invocation: InvocationView, role: str
    ) -> tuple[ReservationRequest, ...]:
        found = invocation.inputs["samples"].meta.get("shape")
        if role != "video" or not isinstance(found, list):
            raise ValueError("The native Flux VAE decodes image latents")
        shape = cast("list[int]", found)
        if len(shape) != 4 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("The native Flux VAE decodes image latents")
        batch, _, height, width = shape
        decoder: dict[str, object] = {
            "kind": "autoencoder_kl.decoder",
            "path": self.asset.local_path(),
            "latent": [batch, height, width],
        }
        return native_pool.requests(_key("vae", self.asset), [decoder])

    def decode_native(self, samples: object, role: str) -> Any:
        latent = materialize_latent(samples)["samples"]
        if role != "video" or not hasattr(latent, "ndim") or latent.ndim != 4:
            raise ValueError("The native Flux VAE decodes image latents")
        path = self.asset.local_path()
        with native_pool.use_devices(1):
            vae, _, grant = _resident(
                _key("vae", self.asset),
                f"VAE: {self.asset.name}",
                lambda runtime, backend, grant: runtime.DinksterFluxVae(backend, path, grant=grant),
            )
            pixels = _tensor(vae.decode(_floats(latent), grant=grant))
        return ((pixels + 1) / 2).clamp_(0, 1).movedim(1, -1)


def _header(asset: Asset) -> dict[str, tuple[str, list[int]]] | None:
    """Dtype and shape of each probed tensor the file has, or None for an unreadable format."""
    path = asset.local_path()
    if path.suffix.lower() != ".safetensors":
        return None
    with import_module("safetensors").safe_open(path, framework="numpy") as weights:
        slices = [(name, weights.get_slice(name)) for name in _PROBED if name in weights.keys()]
        return {name: (tensor.get_dtype(), tensor.get_shape()) for name, tensor in slices}


_CLIP_L = "text_model.encoder.layers.11.mlp.fc1.weight"
_CLIP_BEYOND_L = "text_model.encoder.layers.12.mlp.fc1.weight"
_T5_XXL = "encoder.block.23.layer.0.SelfAttention.q.weight"
_VAE = "decoder.conv_in.weight"
_PROBED = (_CLIP_L, _CLIP_BEYOND_L, _T5_XXL, _VAE)


def _is_clip_l(header: Mapping[str, tuple[str, list[int]]]) -> bool:
    return header.get(_CLIP_L, ("", []))[1] == [3072, 768] and _CLIP_BEYOND_L not in header


def _is_t5_xxl(header: Mapping[str, tuple[str, list[int]]]) -> bool:
    # The runtime reads plain float weights. Scaled 8-bit checkpoints stay on the standard path.
    dtype, shape = header.get(_T5_XXL, ("", []))
    return shape == [4096, 4096] and dtype in ("F16", "BF16", "F32")


def load_flux(kind: str, asset: object) -> object | None:
    """Return a native handle for a Flux.1 dev file or pair of files, else None."""
    if kind == "text-encoder-pair/flux" and isinstance(asset, tuple):
        # A loader node passes the files it selects as assets in the node's order.
        selected = cast("tuple[Asset, ...]", asset)
        if len(selected) != 2:
            return None
        one, other = selected
        first, second = _header(one), _header(other)
        if first is None or second is None:
            return None
        if _is_clip_l(first) and _is_t5_xxl(second):
            return NativeFluxClip(one, other)
        if _is_t5_xxl(first) and _is_clip_l(second):
            return NativeFluxClip(other, one)
        return None
    if not isinstance(asset, (AssetRef, LocalAssetRef)):
        return None
    if kind == "vae":
        header = _header(asset)
        if header is not None and header.get(_VAE, ("", []))[1] == [512, 16, 3, 3]:
            return NativeFluxVae(asset)
    elif kind == "diffusion" and asset.local_path().suffix.lower() == ".safetensors":
        if import_module("dinkster_runtime").flux_route_supports(asset.local_path()):
            return NativeFluxModel(asset)
    return None
