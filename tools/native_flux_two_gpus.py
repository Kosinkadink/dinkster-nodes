"""Run the Flux pack's native model handle on two CUDA devices.

This drives what a workflow drives: Execution Preferences, the runtime's rank
selection, a replica added to the resident sampler, and the dispatch log line. As a
direct caller it samples CFG 3.5 on two devices, CFG 1 (which stays on one device and
says why), a Ring request (which Flux.1 cannot run, so it falls back to split CFG) and
CFG 3.5 on a one-device handle, then checks that the split samples equal the
one-device one.

    CUDA_VISIBLE_DEVICES=<a>,<b> python tools/native_flux_two_gpus.py --models ~/Models

With `--managed` every stage is a call that is planned, granted and executed the way a
worker that manages memory runs it. The same handle then samples on two devices, one,
two, the first alone (the second taken by another job), two, the second alone (the
first taken), two again and once more with no growth granted on either, each call
under its own grant, and a call that was left one device is refused the other. A
process is one or the other: a model loaded without a grant cannot run under one. Both
modes print the digest of each sample, so one run can be compared with the other.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import torch
from dinkster_api.v1 import InvocationView, obtain_resident
from dinkster_flux import native as flux
from dinkster_memory.reservations import invocation_grants, plan_for_invocation
from dinkster_pack_helpers import native_memory

FALLBACK = "two devices, CFG fallback for a Ring request, CFG 3.5"


@dataclass(frozen=True)
class File:
    """A local model file, as far as the native handles read an asset."""

    path: Path

    @property
    def name(self) -> str:
        return self.path.name

    def local_path(self) -> Path:
        return self.path

    def local_revision(self) -> tuple[Path, tuple[int, int]]:
        stat = self.path.stat()
        return self.path, (stat.st_size, stat.st_mtime_ns)


def digest(samples: torch.Tensor) -> str:
    return hashlib.sha256(samples.contiguous().numpy().tobytes()).hexdigest()[:16]


def taken_by_another_job(ordinal: int) -> int:
    """Reclaim what the pool holds on device `ordinal`, as a worker does before it
    gives the device to another job, and return the bytes the pool still holds there."""
    backend = native_memory.native_pool._shared.get(ordinal)
    if backend is None:
        return 0
    backend.reclaim_vram(backend.allocated_vmm_bytes)
    return int(backend.allocated_vmm_bytes)


@contextmanager
def worker_call(
    invocation: object, taken: tuple[str, ...] = (), *, grow: bool = True
) -> Iterator[dict[str, int]]:
    """One call as a worker that manages memory runs it: the handle plans it, each
    device it reserved is granted its free room, and the call runs inside. A `taken`
    device is first emptied for another job and granted nothing. Without `grow` no
    device is granted room beyond what the pool holds on it. Yields the bytes the pool
    held on each device the call reserved when it was granted."""
    capacity = import_module("dinkster_runtime").cuda_device_capacity
    for device in taken:
        taken_by_another_job(int(device.rsplit(":", 1)[1]))
    with ExitStack() as holds, invocation_grants() as granted:
        requests = plan_for_invocation(
            native_memory.plan_reservations, cast(InvocationView, invocation), holds
        )
        held = {}
        for request in requests:
            if request.residency == "ram":
                granted[request.residency] = request.nbytes
                continue
            held[request.residency] = request.reusable_bytes or 0
            # The device grant is room to grow: the device less what the pool holds.
            ordinal = int(request.residency.rsplit(":", 1)[1])
            room = max(0, capacity(ordinal) - held[request.residency])
            granted[request.residency] = room if grow and request.residency not in taken else 0
        yield dict(sorted(held.items()))


def planned(handle: object) -> SimpleNamespace:
    return SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: handle)


def managed(args: argparse.Namespace, logs: list[tuple[str, Any]]) -> None:
    clip = flux.NativeFluxClip(File(args.models / args.clip_l), File(args.models / args.t5xxl))
    text_call = SimpleNamespace(
        node_type="dinkster.conditioning.clip_text_encode", inputs={"clip": planned(clip)}
    )
    with worker_call(text_call):
        positive = clip.encode_from_tokens_scheduled("a lighthouse on a cliff at dusk, waves below")
    with worker_call(text_call):
        negative = clip.encode_from_tokens_scheduled("blurry, low quality")
    one = flux.NativeFluxModel(File(args.models / args.model))
    two = one.with_execution_preferences(max_gpus=2, attention=None, strategy=None)
    ring = one.with_execution_preferences(max_gpus=2, attention=None, strategy="ring")
    if two.devices != 2:
        raise SystemExit("Expected two visible CUDA devices")
    shape = [1, 16, args.side // 8, args.side // 8]

    def sample_call(model: object, cfg: float) -> SimpleNamespace:
        text = SimpleNamespace(meta={}, resolve=lambda: positive)
        inputs = {
            "model": planned(model),
            "steps": SimpleNamespace(resolve=lambda: args.steps),
            "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
            "cfg": SimpleNamespace(resolve=lambda: cfg),
            "latent_image": SimpleNamespace(meta={"shape": shape}),
            "positive": text,
            "negative": SimpleNamespace(meta={}, resolve=lambda: negative),
        }
        return SimpleNamespace(node_type="dinkster.sampling.k_sampler", inputs=inputs)

    def sample(model: Any, cfg: float, steps: int) -> torch.Tensor:
        return model.sample_native(
            latent={"samples": torch.zeros(*shape)},
            positive=positive,
            negative=negative,
            seed=42,
            steps=steps,
            cfg=cfg,
            sampler="euler",
        )["samples"]

    def unassigned_device() -> str:
        """Sample on both devices with the resident sampler inside a call that was
        left one, and return the runtime's refusal."""

        def missing() -> Any:
            raise AssertionError("Expected the resident Flux sampler")

        engine = obtain_resident(two.native_host_plan().key, missing, ram_bytes=lambda _: 0)
        plan = native_memory._plan()
        assert plan is not None, "the refusal is asked for inside a planned call"
        try:
            engine.sample(
                flux._prompt(positive),
                flux._prompt(negative),
                height=shape[2],
                width=shape[3],
                seed=42,
                steps=args.steps,
                cfg=3.5,
                sampler="euler",
                backends=[native_memory.native_pool._shared[ordinal] for ordinal in (0, 1)],
                grant=plan.grant,
            )
        except RuntimeError as refused:
            return str(refused)
        raise SystemExit("A call that was granted one device sampled on two")

    first, second = "vram:cuda:0", "vram:cuda:1"
    no_growth = "no growth on either device, CFG 3.5"
    calls: tuple[tuple[str, Any, float, tuple[str, ...], list[int]], ...] = (
        ("two devices, CFG 3.5", two, 3.5, (), [0, 1]),
        ("two devices, CFG 1", two, 1.0, (), [0]),
        ("two devices again, CFG 3.5", two, 3.5, (), [0, 1]),
        ("second device taken by another job, CFG 3.5", two, 3.5, (second,), [0]),
        ("two devices a third time, CFG 3.5", two, 3.5, (), [0, 1]),
        ("first device taken by another job, CFG 3.5", two, 3.5, (first,), [1]),
        ("two devices a fourth time, CFG 3.5", two, 3.5, (), [0, 1]),
        # Each device runs within the replica it holds.
        (no_growth, two, 3.5, (), [0, 1]),
        (FALLBACK, ring, 3.5, (), [0, 1]),
        ("one device, CFG 3.5", one, 3.5, (), [0]),
    )
    outputs: dict[str, torch.Tensor] = {}
    for label, model, cfg, withheld, expected in calls:
        with worker_call(sample_call(model, cfg), withheld, grow=label != no_growth) as held:
            outputs[label] = sample(model, cfg, args.steps)
            message, data = logs[-1]
            record = {
                "case": label,
                "held_when_granted": held,
                "ran_on": data["deviceOrdinals"],
                "split": data["actualSplit"],
                "sha256": digest(outputs[label]),
                "log": message,
            }
            if withheld:
                record["both_devices"] = unassigned_device()
            print(json.dumps(record), flush=True)
        if sorted(data["deviceOrdinals"]) != expected:
            raise SystemExit(f"Expected devices {expected} for: {label}")
        if withheld and "not assigned" not in record["both_devices"]:
            raise SystemExit("Expected the refusal to name the unassigned device")
    single = outputs["one device, CFG 3.5"]
    same = {
        label: bool(torch.equal(out, single)) for label, out in outputs.items() if "3.5" in label
    }
    print(json.dumps({"equal_to_one_device": same}), flush=True)
    if not all(same.values()):
        raise SystemExit("A split sample differs from the one-device sample")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--model", default="diffusion_models/flux1-dev.safetensors")
    parser.add_argument("--clip-l", default="text_encoders/clip_l.safetensors")
    parser.add_argument("--t5xxl", default="text_encoders/t5xxl_fp16.safetensors")
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--managed", action="store_true")
    args = parser.parse_args()
    logs: list[tuple[str, Any]] = []

    def report_log(level: str, message: str, *, data: object = None) -> None:
        logs.append((message, data))

    if args.managed:
        with mock.patch.object(flux, "report_log", report_log):
            managed(args, logs)
        return
    clip = flux.NativeFluxClip(File(args.models / args.clip_l), File(args.models / args.t5xxl))
    positive = clip.encode_from_tokens_scheduled("a lighthouse on a cliff at dusk, waves below")
    negative = clip.encode_from_tokens_scheduled("blurry, low quality")
    one = flux.NativeFluxModel(File(args.models / args.model))
    two = one.with_execution_preferences(max_gpus=2, attention=None, strategy=None)
    ring = one.with_execution_preferences(max_gpus=2, attention=None, strategy="ring")
    if two.devices != 2:
        raise SystemExit("Expected two visible CUDA devices")
    latent = {"samples": torch.zeros(1, 16, args.side // 8, args.side // 8)}
    outputs: dict[str, torch.Tensor] = {}
    with mock.patch.object(flux, "report_log", report_log):
        for label, model, cfg in (
            ("two devices, CFG 3.5", two, 3.5),
            ("two devices, CFG 1", two, 1.0),
            (FALLBACK, ring, 3.5),
            ("one device, CFG 3.5", one, 3.5),
        ):
            # The first sample of a handle loads it; the second is timed.
            for _ in range(2):
                marks: list[float] = []
                result = model.sample_native(
                    latent=latent,
                    positive=positive,
                    negative=negative,
                    seed=42,
                    steps=args.steps,
                    cfg=cfg,
                    sampler="euler",
                    progress=lambda step, total, marks=marks: marks.append(time.perf_counter()),
                )
            steps = sorted(b - a for a, b in pairwise(marks))
            outputs[label] = result["samples"]
            record = {
                "case": label,
                "step_seconds": round(steps[len(steps) // 2], 4),
                "sha256": digest(outputs[label]),
            }
            print(json.dumps({**record, "log": logs[-1][0]}), flush=True)
    single = outputs["one device, CFG 3.5"]
    same = {
        label: bool(torch.equal(outputs[label], single))
        for label in ("two devices, CFG 3.5", FALLBACK)
    }
    print(json.dumps({"equal_to_one_device": same}), flush=True)
    if not all(same.values()):
        raise SystemExit("A split sample differs from the one-device sample")


if __name__ == "__main__":
    main()
