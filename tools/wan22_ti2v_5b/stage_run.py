"""Run Wan text encoding, sampling and decoding through the native node handles the way a
worker that manages memory runs them: each stage is planned, granted and executed as one
call. It prints each stage's time, what the plan asked for and what the pool held.

    python stage_run.py --umt5 FILE --diffusion FILE --vae FILE [--prompts TEXT...]

Run it in the repository's environment with the engine packages the pack is paired with
and the dinkster-runtime wheel on the path. The defaults are the Wan 2.2 TI2V 5B
template's size and schedule. For Wan 2.1 T2V pass --channels 16 --spatial 8 with its
own VAE. --device-mib is the device memory each call is granted. --out receives each
prompt's latent and frames.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from dinkster_api.v1 import LocalAssetRef
from dinkster_memory.reservations import invocation_grants, plan_for_invocation
from dinkster_pack_helpers import native_memory
from dinkster_pack_helpers.native_memory import native_pool
from dinkster_wan.native import load_wan


class _Files:
    def resolve_local(self, binding: str):
        status = os.stat(binding)
        return Path(binding), (status.st_size, status.st_mtime_ns)

    def reconcile_local(self, binding: str) -> None:
        return None


def _asset(path: Path) -> LocalAssetRef:
    return LocalAssetRef(
        str(path), path.name, path.stat().st_size, path.name, resolver=cast(Any, _Files())
    )


@contextmanager
def _call(planner, invocation, device_bytes):
    with ExitStack() as holds, invocation_grants() as granted:
        requests = plan_for_invocation(planner, invocation, holds)
        for request in requests:
            granted[request.residency] = (
                request.nbytes
                if request.residency == "ram"
                else max(0, device_bytes - (request.reusable_bytes or 0))
            )
        yield {request.residency: request.nbytes for request in requests}


def _rss() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS"):
            return int(line.split()[1]) >> 10
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--umt5", type=Path, required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--device-mib", type=int, default=15000)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--length", type=int, default=121)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cfg", type=float, default=5.0)
    parser.add_argument("--shift", type=float, default=8.0)
    parser.add_argument("--sampler", default="uni_pc")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--prompts", nargs="+", default=["a red fox runs through fresh snow"])
    parser.add_argument("--negative", default="blurry, low quality")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--spatial", type=int, default=16)
    args = parser.parse_args()
    torch = import_module("torch")
    numpy = import_module("numpy")
    device_bytes = args.device_mib << 20

    clip = load_wan("text-encoder/wan", _asset(args.umt5))
    model = load_wan("diffusion", _asset(args.diffusion))
    vae = load_wan("vae", _asset(args.vae))
    assert clip is not None and model is not None and vae is not None, (clip, model, vae)
    model = model.with_native_sampling_shift(args.shift)
    shape = [
        1,
        args.channels,
        (args.length - 1) // 4 + 1,
        args.height // args.spatial,
        args.width // args.spatial,
    ]
    report: dict[str, Any] = {"latent": shape, "device_grant_mib": args.device_mib, "runs": []}

    def backend_mib() -> int:
        (backend,), _ = native_pool.backends(1)
        return int(backend.pool_residency()["device_bytes"]) >> 20

    def encode(prompt: str):
        call = SimpleNamespace(
            node_type="dinkster.conditioning.clip_text_encode",
            inputs={
                "clip": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: clip)
            },
        )
        started = time.perf_counter()
        with _call(native_memory.plan_reservations, call, device_bytes) as requested:
            value = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            mib = backend_mib()
        return value, time.perf_counter() - started, requested, mib

    for index, prompt in enumerate(args.prompts):
        run: dict[str, Any] = {"prompt": prompt}
        positive, run["text_positive_s"], run["text_requested"], run["text_device_mib"] = encode(
            prompt
        )
        negative, run["text_negative_s"], _, _ = encode(args.negative)
        run["text_shape"] = list(positive[0][0].shape)
        call = SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: model),
                "steps": SimpleNamespace(resolve=lambda: args.steps),
                "cfg": SimpleNamespace(resolve=lambda: args.cfg),
                "sampler_name": SimpleNamespace(resolve=lambda: args.sampler),
                "positive": SimpleNamespace(meta={}, resolve=lambda value=positive: value),
                "negative": SimpleNamespace(meta={}, resolve=lambda value=negative: value),
                "latent_image": SimpleNamespace(meta={"shape": shape}),
            },
        )
        ticks: list[float] = []
        started = time.perf_counter()
        with _call(native_memory.plan_reservations, call, device_bytes) as requested:
            sampled = model.sample_native(
                latent={"samples": torch.zeros(shape)},
                positive=positive,
                negative=negative,
                seed=args.seed,
                steps=args.steps,
                cfg=args.cfg,
                sampler=args.sampler,
                progress=lambda step, total, ticks=ticks: ticks.append(time.perf_counter()),
            )["samples"]
            run["sample_device_mib"] = backend_mib()
        run["sample_s"] = time.perf_counter() - started
        run["sample_requested"] = requested
        steps = sorted(b - a for a, b in zip(ticks, ticks[1:], strict=False))
        run["step_median_s"] = steps[len(steps) // 2] if steps else None
        run["first_tick_s"] = ticks[0] - started if ticks else None
        assert tuple(sampled.shape) == tuple(shape)
        assert bool(torch.isfinite(sampled).all()) and float(sampled.std()) > 0
        decode = SimpleNamespace(
            node_type="dinkster.latent.vae_decode",
            inputs={"samples": SimpleNamespace(meta={"shape": shape})},
        )
        started = time.perf_counter()
        with _call(lambda view: vae.plan_native_decode(view, "video"), decode, device_bytes) as r:
            pixels = vae.decode_native({"samples": sampled}, "video")
            run["decode_device_mib"] = backend_mib()
        run["decode_s"] = time.perf_counter() - started
        run["decode_requested"] = r
        run["pixels"] = list(pixels.shape)
        run["rss_mib"] = _rss()
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            numpy.save(args.out / f"latent-{index}.npy", sampled.numpy())
            frames = (pixels * 255).round().to(torch.uint8).numpy()
            numpy.save(args.out / f"frames-{index}.npy", frames)
        report["runs"].append(run)
        print(json.dumps(run), flush=True)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
