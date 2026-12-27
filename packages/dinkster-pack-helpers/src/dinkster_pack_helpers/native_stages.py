"""What the native handles of every model family share: the engine a call runs, loaded
once and kept by the runtime's pool, the buffers that pass between Torch and the runtime,
and the Wan VAE, which more than one family decodes with.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any, cast

from dinkster_api.v1 import (
    AssetRef,
    InvocationView,
    LocalAssetRef,
    ReservationRequest,
    materialize_latent,
    report_log,
)

from .model_file_loaders import local_model_revision
from .native_memory import native_pool
from .native_ranks import VaePlacement

type Asset = AssetRef | LocalAssetRef


def model_key(family: str, purpose: str, *assets: Asset) -> str:
    """The key the pool keeps the engine of `family` under that runs `assets` for `purpose`."""
    identities = [
        ("verified", a.digest) if isinstance(a, AssetRef) else ("local", local_model_revision(a)[1])
        for a in assets
    ]
    return json.dumps([family, purpose, identities, os.getenv("DK_BACKEND")])


def resident(
    key: str,
    name: str,
    load: Callable[[Any, Any, Any], Any],
    *,
    devices: tuple[int, ...] | None = None,
    ordinal: int = 0,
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
    if ordinal:
        key = f"{key}:cuda:{ordinal}"
    backends, grant = native_pool.backends((ordinal,) if devices is None else devices)
    engine = native_pool.obtain_model(key, lambda: load(runtime, backends[0], grant), grant)
    if devices is not None:
        # The primary packs each block once, and replicas copy what it kept on the host.
        engine.ensure_backends(backends, grant)
    native_pool.model_loaded(engine)
    native_pool.label_model(engine, name)
    return engine, backends, grant


def floats(tensor: Any) -> memoryview[float]:
    """`tensor` as contiguous float32 in host memory, which the runtime reads."""
    numpy = import_module("numpy")
    return memoryview(numpy.ascontiguousarray(tensor.detach().cpu().float().numpy()))


def tensor(view: memoryview[float]) -> Any:
    """A Torch tensor over the buffer the runtime returned, without a copy."""
    return import_module("torch").from_numpy(import_module("numpy").asarray(view))


def safetensors_header(
    asset: Asset, probed: Sequence[str]
) -> dict[str, tuple[str, list[int]]] | None:
    """Dtype and shape of each of the `probed` tensors the file has, or None for a file
    that is not safetensors."""
    path = asset.local_path()
    if path.suffix.lower() != ".safetensors":
        return None
    with import_module("safetensors").safe_open(path, framework="numpy") as weights:
        slices = [(name, weights.get_slice(name)) for name in probed if name in weights.keys()]
        return {name: (tensor.get_dtype(), tensor.get_shape()) for name, tensor in slices}


_WAN_VAE = "decoder.conv1.weight"
# Latent channels of the Wan 2.1 and Wan 2.2 VAEs by the shape of their first decoder
# convolution, with the pixels a latent row or column decodes to.
_WAN_VAE_LAYOUTS: dict[tuple[int, ...], tuple[int, int]] = {
    (384, 16, 3, 3, 3): (16, 8),
    (1024, 48, 3, 3, 3): (48, 16),
}


def decode_image_batch(
    devices: tuple[int, ...], count: int, load: Callable[[int], Callable[[int, int], Any]]
) -> Any:
    """Load on the worker thread under its grant, then decode disjoint image ranges."""
    from concurrent.futures import ThreadPoolExecutor

    if count < len(devices):
        raise ValueError("The VAE batch has fewer images than reserved devices")
    decoders = [load(device) for device in devices]

    def run(rank: int) -> Any:
        start = count * rank // len(devices)
        end = count * (rank + 1) // len(devices)
        # Inference mode is thread-local, including for writes to the parent's output.
        with import_module("torch").inference_mode():
            return decoders[rank](start, end)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        images = list(pool.map(run, range(len(devices))))
    report_log(
        "info", f"Decoded {count} images on GPUs {devices}.", data={"deviceOrdinals": list(devices)}
    )
    return images


@dataclass(frozen=True)
class NativeWanVae:
    """A Wan 2.1 or Wan 2.2 VAE the runtime decodes with: one video latent
    `[1, z, frames, height, width]`, or image latents `[n, z, height, width]`, each as a
    latent of one frame. Every family that decodes with the file shares its engine."""

    asset: Asset
    latent_channels: int
    spatial_scale: int
    vae_strategy = "batch"
    vae_placement: VaePlacement = VaePlacement()

    @classmethod
    def probe(cls, asset: Asset) -> NativeWanVae | None:
        """The handle for `asset` when it is a Wan VAE the runtime reads, else None."""
        header = safetensors_header(asset, (_WAN_VAE,))
        layout = _WAN_VAE_LAYOUTS.get(tuple((header or {}).get(_WAN_VAE, ("", []))[1]))
        return None if layout is None else cls(asset, *layout)

    @property
    def _key(self) -> str:
        return model_key("wan", "vae", self.asset)

    def _decoded(self, shape: object, role: str) -> tuple[int, list[int]]:
        """How many latents `shape` holds for a decode, and the `[frames, height, width]`
        of each."""
        sizes = cast("list[int]", shape) if isinstance(shape, (list, tuple)) else []
        valid = (
            role == "video"
            and len(sizes) in (4, 5)
            and all(type(n) is int and n > 0 for n in sizes)
            and sizes[1] == self.latent_channels
            and (len(sizes) == 4 or sizes[0] == 1)
        )
        if not valid:
            raise ValueError(
                f"The native Wan VAE decodes one [1, {self.latent_channels}, frames, height, "
                f"width] video latent or [n, {self.latent_channels}, height, width] image latents"
            )
        return (sizes[0], [1, *sizes[2:]]) if len(sizes) == 4 else (1, sizes[2:])

    def plan_native_decode(
        self, invocation: InvocationView, role: str
    ) -> tuple[ReservationRequest, ...]:
        count, latent = self._decoded(invocation.inputs["samples"].meta.get("shape"), role)
        decoder: Mapping[str, object] = {
            "kind": "wan.video_decoder",
            "path": self.asset.local_path(),
            "latent": latent,
        }
        # The runtime counts the pixels of one latent, which it writes once. Images of a
        # batch are gathered in a tensor of their own.
        frames, height, width = latent
        pixels = 4 * 3 * (1 + 4 * (frames - 1)) * height * width * self.spatial_scale**2
        devices = self.vae_placement.reserve(count)
        return native_pool.requests(
            self._key,
            [decoder],
            devices=devices,
            extra_ram=(count + len(devices) - 1) * pixels if count > 1 else 0,
        )

    def decode_native(self, samples: object, role: str) -> Any:
        latent = materialize_latent(samples)["samples"]
        count, _ = self._decoded(list(getattr(latent, "shape", ())), role)
        latents = latent.unsqueeze(2) if latent.ndim == 4 else latent
        path = self.asset.local_path()
        devices = self.vae_placement.granted()
        with native_pool.use_devices(devices):

            def load(ordinal: int) -> Callable[[int], Any]:
                vae, _, grant = resident(
                    self._key,
                    f"VAE: {self.asset.name}",
                    lambda runtime, backend, grant: runtime.DinksterWanVideoVae(
                        backend, path, grant=grant
                    ),
                    ordinal=ordinal,
                )

                def decode(index: int) -> Any:
                    pixels = tensor(vae.decode(floats(latents[index]), grant=grant))
                    return pixels.add_(1).div_(2).clamp_(0, 1).movedim(0, -1)

                return decode

            if count == 1:
                return load(devices[0])(0)
            height, width = latent.shape[-2:]
            torch = import_module("torch")
            images = torch.empty(
                (count, height * self.spatial_scale, width * self.spatial_scale, 3),
                dtype=torch.float32,
                device="cpu",
            )

            def writer(ordinal: int) -> Callable[[int, int], None]:
                decode = load(ordinal)

                def write(start: int, end: int) -> None:
                    for index in range(start, end):
                        images[index] = decode(index)[0]

                return write

            if len(devices) == 1:
                writer(devices[0])(0, count)
            else:
                decode_image_batch(devices, count, writer)
        return images
