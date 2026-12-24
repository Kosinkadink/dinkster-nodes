"""Run the MiniMax pack's native H3 model handle on two CUDA devices under grants.

Every sample is a call that is planned, granted and executed the way a worker that
manages memory runs it: the handle plans the call, each device it reserved is granted
its free room, and the sample runs inside the grants. One resident sampler then runs
on both devices, on the first alone (the second taken by another job), on both, on the
second alone (the first taken) and on both again, each call under its own grant. The
samples with CFG must be equal whichever devices ran them. A sample at CFG 1 stays on
one device, and a Ring request at CFG 1 runs on both; how close Ring is to one device
is printed and not judged here.

    CUDA_VISIBLE_DEVICES=<a>,<b> python tools/native_minimax_two_gpus.py \
        --models ~/Models --conditioning <dir>

`--conditioning` holds `plain.raw`, a text-only prompt saved as raw float32
[tokens, 5120] rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy
import torch
from dinkster_api.v1 import InvocationView, LocalAssetRef
from dinkster_memory.reservations import invocation_grants, plan_for_invocation
from dinkster_minimax import native
from dinkster_pack_helpers import native_memory
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent


class _Files:
    """Grants the script's own files, as the host grants a local model file."""

    def resolve_local(self, binding: str) -> tuple[Path, Any]:
        status = os.stat(binding)
        return Path(binding), (status.st_size, status.st_mtime_ns)

    def reconcile_local(self, binding: str) -> None:
        return None


def asset(path: Path) -> LocalAssetRef:
    resolver = cast(Any, _Files())
    return LocalAssetRef(str(path), path.name, path.stat().st_size, path.name, resolver=resolver)


def taken_by_another_job(ordinal: int) -> None:
    """Reclaim what the pool holds on device `ordinal`, as a worker does before it
    gives the device to another job."""
    backend = native_memory.native_pool._shared.get(ordinal)
    if backend is not None:
        backend.reclaim_vram(backend.allocated_vmm_bytes)


@contextmanager
def worker_call(invocation: object, taken: tuple[int, ...] = ()) -> Iterator[dict[str, int]]:
    """One call as a worker that manages memory runs it. A `taken` device is first
    emptied for another job and granted nothing. Yields the bytes the pool held on each
    device the call reserved when it was granted."""
    capacity = import_module("dinkster_runtime").cuda_device_capacity
    for ordinal in taken:
        taken_by_another_job(ordinal)
    with ExitStack() as holds, invocation_grants() as granted:
        requests = plan_for_invocation(
            native_memory.plan_reservations, cast(InvocationView, invocation), holds
        )
        held = {}
        for request in requests:
            if request.residency == "ram":
                granted[request.residency] = request.nbytes
                continue
            ordinal = int(request.residency.rsplit(":", 1)[1])
            held[request.residency] = request.reusable_bytes or 0
            # The device grant is room to grow: the device less what the pool holds.
            room = max(0, capacity(ordinal) - held[request.residency])
            granted[request.residency] = 0 if ordinal in taken else room
        yield dict(sorted(held.items()))


def closeness(a: numpy.ndarray, b: numpy.ndarray) -> dict[str, float]:
    x, y = a.astype(numpy.float64).ravel(), b.astype(numpy.float64).ravel()
    return {
        "cosine": float(x @ y / (numpy.linalg.norm(x) * numpy.linalg.norm(y))),
        "max_abs_diff": float(numpy.abs(x - y).max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--conditioning", required=True, type=Path)
    parser.add_argument(
        "--model",
        default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors",
    )
    parser.add_argument(
        "--lora",
        default="loras/research-data3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    )
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames", type=int, default=17, help="latent frames")
    parser.add_argument("--audio", type=int, default=93, help="audio latent frames")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    runtime = import_module("dinkster_runtime")
    weights = asset(args.models / args.model)
    layout = runtime.host_demand([{"kind": "minimax_h3.diffusion", "path": weights.local_path()}])
    one = native._Model(weights, 1, curve_pruned=not layout["schedule_total"])
    one = one.with_native_lora(asset(args.models / args.lora), 1.0)
    two = one.with_execution_preferences(max_gpus=2, attention=None, strategy=None)
    ring = one.with_execution_preferences(max_gpus=2, attention=None, strategy="ring")
    if two.devices != 2:
        raise SystemExit("Expected two visible CUDA devices")

    rows = numpy.fromfile(args.conditioning / "plain.raw", "f").reshape(-1, 5120)
    positive = [[torch.from_numpy(rows.copy())[None], {"pooled_output": None}]]
    # Another prompt for the second prediction: the first half of the rows.
    negative = [[torch.from_numpy(rows[: len(rows) // 2].copy())[None], {"pooled_output": None}]]
    video = [1, 24, args.frames, args.height // 16, args.width // 16]
    audio = [1, 32, 2, args.audio]

    def planned(handle: object) -> SimpleNamespace:
        return SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: handle)

    def stream(prompt: list[Any]) -> SimpleNamespace:
        return SimpleNamespace(meta={"storage_bytes": prompt[0][0].numel() * 4})

    def sample_call(model: object, cfg: float) -> SimpleNamespace:
        inputs = {
            "model": planned(model),
            "steps": SimpleNamespace(resolve=lambda: args.steps),
            "sampler_name": SimpleNamespace(resolve=lambda: "res_multistep"),
            "cfg": SimpleNamespace(resolve=lambda: cfg),
            "latent_image": SimpleNamespace(
                meta={"stream_shapes": {"video": video, "audio": audio}}
            ),
            "positive": stream(positive),
            "negative": stream(negative),
        }
        return SimpleNamespace(node_type="dinkster.sampling.k_sampler", inputs=inputs)

    def empty(shape: list[int]) -> EncodedLatentTensor:
        return EncodedLatentTensor("float32", tuple(shape), bytes(4 * int(numpy.prod(shape))))

    def sample(model: Any, cfg: float) -> numpy.ndarray:
        latent = EncodedMultiStreamLatent((("video", empty(video)), ("audio", empty(audio))))
        sampled = model.sample_native(
            latent={"samples": latent},
            positive=positive,
            negative=negative,
            seed=42,
            steps=args.steps,
            cfg=cfg,
            sampler="res_multistep",
        )["samples"]
        (_, out), _ = sampled.streams
        return numpy.frombuffer(out.data, "f").reshape(out.shape).copy()

    logs: list[tuple[str, Any]] = []

    def report_log(level: str, message: str, *, data: object = None) -> None:
        logs.append((message, data))

    guided = "CFG 3"
    calls: tuple[tuple[str, Any, float, tuple[int, ...], list[int], str], ...] = (
        (f"two devices, {guided}", two, 3.0, (), [0, 1], "guidance"),
        (f"second device taken by another job, {guided}", two, 3.0, (1,), [0], "single"),
        (f"two devices again, {guided}", two, 3.0, (), [0, 1], "guidance"),
        (f"first device taken by another job, {guided}", two, 3.0, (0,), [1], "single"),
        (f"two devices a third time, {guided}", two, 3.0, (), [0, 1], "guidance"),
        (f"one device, {guided}", one, 3.0, (), [0], "single"),
        ("two devices, CFG 1", two, 1.0, (), [0], "single"),
        ("two devices, Ring request, CFG 1", ring, 1.0, (), [0, 1], "ring"),
    )
    outputs: dict[str, numpy.ndarray] = {}
    with mock.patch.object(native, "report_log", report_log):
        for label, model, cfg, taken, devices, split in calls:
            with worker_call(sample_call(model, cfg), taken) as held:
                outputs[label] = sample(model, cfg)
                message, data = logs[-1]
                print(
                    json.dumps(
                        {
                            "case": label,
                            "held_when_granted": held,
                            "ran_on": data["deviceOrdinals"],
                            "split": data["actualSplit"],
                            "sha256": hashlib.sha256(outputs[label].tobytes()).hexdigest()[:16],
                            "log": message,
                        }
                    ),
                    flush=True,
                )
            if sorted(data["deviceOrdinals"]) != devices or data["actualSplit"] != split:
                raise SystemExit(f"Expected {split} on devices {devices} for: {label}")
    first = outputs[f"one device, {guided}"]
    same = {
        label: bool(numpy.array_equal(out, first))
        for label, out in outputs.items()
        if guided in label
    }
    ring_against_one = closeness(
        outputs["two devices, Ring request, CFG 1"], outputs["two devices, CFG 1"]
    )
    print(
        json.dumps({"equal_to_one_device": same, "ring_against_one_device": ring_against_one}),
        flush=True,
    )
    if not all(same.values()):
        raise SystemExit("A sample with CFG differs from the one-device sample")


if __name__ == "__main__":
    main()
