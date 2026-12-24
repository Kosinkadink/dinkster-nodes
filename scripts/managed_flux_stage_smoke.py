"""Run the native Flux.1 text encoders and VAE the way a worker that manages memory runs
them, against the installed runtime and the device it sees.

Each call is planned by the handle, granted memory and executed, as the worker does it.
The script checks that planned calls load, run and reuse the models under their grants
within the device budget, and that the runtime and the native pool refuse a call that
did not plan, a load that carries no grant, a model whose grant has closed, and a call
from a thread that bound no grant while another caller's grant is open.

It prints one JSON object and exits nonzero when a check fails. It needs `dinkster_runtime`
with its FFI library, and the three checkpoints:

    python scripts/managed_flux_stage_smoke.py CLIP_L T5XXL VAE --device-mib 6144

With `--diffusion FLUX1_DEV` it also samples a 512x512 image from the prompt the same
way, and with `--image PNG` saves the decoded sample to look at.

With `--direct` it runs the same prompt and latent as a direct caller, with no grants
and the whole device, and prints the same output digests to compare. A process is one
or the other: a model loaded without a grant cannot run under one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from dinkster_api.v1 import InvocationView, LocalAssetRef, ReservationRequest
from dinkster_flux.native import NativeFluxClip, NativeFluxModel, NativeFluxVae
from dinkster_memory.reservations import invocation_grants, plan_for_invocation
from dinkster_pack_helpers import native_memory
from dinkster_pack_helpers.native_memory import native_pool

type Planner = Callable[[InvocationView], tuple[ReservationRequest, ...]]


class _Files:
    """Grants the script's own files, as the host grants a local model file."""

    def resolve_local(self, binding: str) -> tuple[Path, Any]:
        status = os.stat(binding)
        return Path(binding), (status.st_size, status.st_mtime_ns)

    def reconcile_local(self, binding: str) -> None:
        return None


def _asset(path: Path) -> LocalAssetRef:
    resolver = cast(Any, _Files())
    return LocalAssetRef(str(path), path.name, path.stat().st_size, path.name, resolver=resolver)


@contextmanager
def _call(
    planner: Planner | None, invocation: object, device_bytes: int
) -> Iterator[dict[str, int]]:
    """One call as the worker runs it. An unplanned call is granted nothing."""
    with ExitStack() as holds, invocation_grants() as granted:
        requests = (
            plan_for_invocation(planner, cast(InvocationView, invocation), holds)
            if planner is not None
            else ()
        )
        for request in requests:
            # The device grant is room to grow: the budget less what the pool holds.
            granted[request.residency] = (
                request.nbytes
                if request.residency == "ram"
                else max(0, device_bytes - (request.reusable_bytes or 0))
            )
        yield {request.residency: request.nbytes for request in requests}


def _refused(error: type[Exception], text: str, run: Callable[[], object]) -> str:
    try:
        run()
    except error as refused:
        if text not in str(refused):
            raise
        return str(refused)
    raise AssertionError(f"Expected a refusal mentioning: {text}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip_l", type=Path)
    parser.add_argument("t5xxl", type=Path)
    parser.add_argument("vae", type=Path)
    parser.add_argument("--device-mib", type=int, default=6144)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--diffusion", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    runtime = import_module("dinkster_runtime")
    torch = import_module("torch")
    device_bytes = args.device_mib << 20
    report: dict[str, Any] = {
        "device_capacity_mib": runtime.cuda_device_capacity(0) >> 20,
        "device_grant_mib": args.device_mib,
    }

    clip = NativeFluxClip(_asset(args.clip_l), _asset(args.t5xxl))
    text_call = SimpleNamespace(
        node_type="dinkster.conditioning.clip_text_encode",
        inputs={"clip": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: clip)},
    )
    vae = NativeFluxVae(_asset(args.vae))
    latent = torch.randn(1, 16, 64, 64, generator=torch.Generator().manual_seed(7))
    decode_call = SimpleNamespace(
        node_type="decode",
        inputs={"samples": SimpleNamespace(meta={"shape": list(latent.shape)})},
    )

    def plan_decode(view: InvocationView) -> tuple[ReservationRequest, ...]:
        return vae.plan_native_decode(view, "video")

    def encode(prompt: str) -> tuple[Any, Any, float]:
        started = time.perf_counter()
        ((text, extra),) = clip.encode_from_tokens_scheduled(prompt)
        return text, extra["pooled_output"], time.perf_counter() - started

    model = NativeFluxModel(_asset(args.diffusion)) if args.diffusion is not None else None

    def sample_call(text: Any, pooled: Any) -> SimpleNamespace:
        prompt = [[text, {"pooled_output": pooled}]]
        return SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: model),
                "steps": SimpleNamespace(resolve=lambda: args.steps),
                "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
                "positive": SimpleNamespace(meta={}, resolve=lambda: prompt),
                "latent_image": SimpleNamespace(meta={"shape": [1, 16, 64, 64]}),
            },
        )

    def sample(text: Any, pooled: Any) -> tuple[Any, float]:
        assert model is not None
        started = time.perf_counter()
        sampled: Any = model.sample_native(
            latent={"samples": torch.zeros(1, 16, 64, 64)},
            positive=[[text, {"pooled_output": pooled}]],
            negative=None,
            seed=7,
            steps=args.steps,
            cfg=1.0,
            sampler="euler",
        )["samples"]
        assert tuple(sampled.shape) == (1, 16, 64, 64)
        assert bool(torch.isfinite(sampled).all()) and float(sampled.std()) > 0
        return sampled, time.perf_counter() - started

    def save(pixels: Any) -> None:
        if args.image is not None:
            rows = (pixels[0] * 255).round().to(torch.uint8).numpy()
            import_module("PIL.Image").fromarray(rows).save(args.image)

    def peak_mib(backend: Any) -> int:
        return int(backend.pool_residency()["device_bytes"]) >> 20

    def digest(tensor: Any) -> str:
        return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()

    prompt = "a red fox runs through fresh snow at dawn"
    if args.direct:
        text, pooled, _ = encode(prompt)
        pixels = vae.decode_native({"samples": latent}, "video")
        report["digests"] = {
            "text": digest(text),
            "pooled": digest(pooled),
            "pixels": digest(pixels),
        }
        if model is not None:
            sampled, _ = sample(text, pooled)
            report["digests"]["latent"] = digest(sampled)
            save(vae.decode_native({"samples": sampled}, "video"))
        print(json.dumps(report, indent=2))
        return 0

    # A call the worker manages that did not plan native weights loads nothing.
    with _call(None, text_call, device_bytes):
        report["unplanned_text"] = _refused(MemoryError, "planned no native", lambda: encode("x"))

    with _call(native_memory.plan_reservations, text_call, device_bytes) as requested:
        text, pooled, seconds = encode(prompt)
        report["digests"] = {"text": digest(text), "pooled": digest(pooled)}
        (backend,), grant = native_pool.backends(1)
        assert grant is not None
        assert tuple(text.shape[::2]) == (1, 4096) and tuple(pooled.shape) == (1, 768)
        assert bool(torch.isfinite(text).all()) and bool(text.abs().sum() > 0)
        assert round(backend.budget_gib * 1024) <= args.device_mib
        report["text_first"] = {
            "requested_ram_mib": requested["ram"] >> 20,
            "tokens": text.shape[1],
            "seconds": round(seconds, 2),
            "device_mib_after": peak_mib(backend),
            "budget_mib": round(backend.budget_gib * 1024),
        }
        # A load that carries no grant is refused on the worker's device.
        report["ungranted_load"] = _refused(
            RuntimeError, "carries no grant", lambda: runtime.DinksterFluxVae(backend, args.vae)
        )
        first, first_pooled = text.clone(), pooled.clone()

    # The next call reuses the loaded encoders under its own grant.
    with _call(native_memory.plan_reservations, text_call, device_bytes) as requested:
        text, _, seconds = encode(prompt)
        assert torch.equal(text, first), "the same prompt encoded differently on reuse"
        report["text_reused"] = {
            "requested_ram_mib": requested["ram"] >> 20,
            "seconds": round(seconds, 2),
        }

    with _call(None, text_call, device_bytes):
        report["unplanned_text_when_loaded"] = _refused(
            MemoryError, "planned no native", lambda: encode("x")
        )

    sampled = None
    if model is not None:
        call = sample_call(first, first_pooled)
        with _call(None, call, device_bytes):
            report["unplanned_sample"] = _refused(
                MemoryError, "planned no native", lambda: sample(first, first_pooled)
            )
        with _call(native_memory.plan_reservations, call, device_bytes) as requested:
            sampled, seconds = sample(first, first_pooled)
            (backend,), _ = native_pool.backends(1)
            report["digests"]["latent"] = digest(sampled)
            report["sample_first"] = {
                "requested_ram_mib": requested["ram"] >> 20,
                "steps": args.steps,
                "seconds": round(seconds, 2),
                "device_mib_after": peak_mib(backend),
                "budget_mib": round(backend.budget_gib * 1024),
            }
        # The next call samples with the loaded model under its own grant.
        with _call(native_memory.plan_reservations, call, device_bytes) as requested:
            again, seconds = sample(first, first_pooled)
            assert torch.equal(again, sampled), "the same seed sampled differently on reuse"
            report["sample_reused"] = {
                "requested_ram_mib": requested["ram"] >> 20,
                "seconds": round(seconds, 2),
            }

    with _call(plan_decode, decode_call, device_bytes) as requested:
        started = time.perf_counter()
        pixels = vae.decode_native({"samples": latent}, "video")
        assert tuple(pixels.shape) == (1, 512, 512, 3)
        report["digests"]["pixels"] = digest(pixels)
        assert bool(torch.isfinite(pixels).all()) and 0 <= float(pixels.min())
        assert float(pixels.max()) <= 1 and float(pixels.std()) > 0
        (backend,), grant = native_pool.backends(1)
        # A second decoder loaded under this call's grant, kept past the call.
        kept = runtime.DinksterFluxVae(backend, args.vae, grant=grant)
        view = memoryview(latent.numpy())
        reference = bytes(kept.decode(view, grant=grant))
        # The grant is open and this thread has just decoded under it. A decode that
        # passes no grant of its own still does not run.
        report["run_without_its_grant"] = _refused(
            RuntimeError, "no grant was bound to it", lambda: kept.decode(view)
        )
        report["decode_first"] = {
            "requested_ram_mib": requested["ram"] >> 20,
            "seconds": round(time.perf_counter() - started, 2),
            "device_mib_after": peak_mib(backend),
        }

    # Its grant has closed, so the runtime refuses to run it.
    report["stale_grant_run"] = _refused(
        RuntimeError, "is not live", lambda: kept.decode(view, grant=grant)
    )
    with _call(None, decode_call, device_bytes):
        report["unplanned_decode_when_loaded"] = _refused(
            MemoryError,
            "planned no native",
            lambda: vae.decode_native({"samples": latent}, "video"),
        )
    # A text call did not declare the decoder, so the decoder does not run under its
    # grant.
    with _call(native_memory.plan_reservations, text_call, device_bytes):
        (backend,), grant = native_pool.backends(1)
        report["undeclared_run"] = _refused(
            RuntimeError, "did not declare", lambda: kept.decode(view, grant=grant)
        )
    with _call(plan_decode, decode_call, device_bytes):
        again = vae.decode_native({"samples": latent}, "video")
        assert torch.equal(again, pixels), "the same latent decoded differently on reuse"
        (backend,), grant = native_pool.backends(1)
        assert bytes(kept.decode(view, grant=grant)) == reference
        report["decode_reused"] = "ok"
        # A caller on another thread that passes no grant does not run the decoder
        # while this call's is open.
        with ThreadPoolExecutor(1) as other:
            report["other_caller_run"] = _refused(
                RuntimeError,
                "no grant was bound to it",
                lambda: other.submit(kept.decode, view).result(),
            )
    if sampled is not None:
        with _call(plan_decode, decode_call, device_bytes):
            save(vae.decode_native({"samples": sampled}, "video"))

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
