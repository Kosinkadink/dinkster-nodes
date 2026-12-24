"""Run the Flux pack's native model handle on two CUDA devices as a direct call.

This drives what a workflow drives: Execution Preferences, the runtime's rank
selection, a replica added to the resident sampler, and the dispatch log line. It
samples CFG 3.5 on two devices, CFG 1 (which stays on one device and says why), a
Ring request (which the model cannot run and replaces with split CFG) and CFG 3.5
on a one-device handle, then checks that the split samples equal the one-device one.

    CUDA_VISIBLE_DEVICES=<a>,<b> python tools/native_flux_two_gpus.py --models ~/Models
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from unittest import mock

import torch
from dinkster_flux import native as flux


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


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--model", default="diffusion_models/flux1-dev.safetensors")
    parser.add_argument("--clip-l", default="text_encoders/clip_l.safetensors")
    parser.add_argument("--t5xxl", default="text_encoders/t5xxl_fp16.safetensors")
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    logs: list[str] = []

    def report_log(level: str, message: str, *, data: object = None) -> None:
        logs.append(message)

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
            ("two devices, Ring requested, CFG 3.5", ring, 3.5),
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
            record = {"case": label, "step_seconds": round(steps[len(steps) // 2], 4)}
            print(json.dumps({**record, "log": logs[-1]}), flush=True)
    single = outputs["one device, CFG 3.5"]
    same = {
        label: bool(torch.equal(outputs[label], single))
        for label in ("two devices, CFG 3.5", "two devices, Ring requested, CFG 3.5")
    }
    print(json.dumps({"equal_to_one_device": same}), flush=True)
    if not all(same.values()):
        raise SystemExit("A split sample differs from the one-device sample")


if __name__ == "__main__":
    main()
