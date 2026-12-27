"""The devices a native sample runs on, as the runtime chooses them."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from dinkster_api.v1 import report_log

from .native_memory import (
    HostPlan,
    OfferedRanks,
    native_pool,
    native_runtime,
    offered_ranks,
    reserved_devices,
)

_SPLITS = {
    "single": "single GPU",
    "weights": "split weights",
    "window": "context windows",
    "guidance": "split CFG",
    "sequence": "Ulysses",
    "ring": "Ring attention (BF16 transfer)",
    "ring_fp8": "Ring attention (FP8 transfer)",
}


def attention_arguments(schedule: str | None) -> dict[str, Any]:
    if schedule is None:
        return {}

    def report(message: str) -> None:
        rows = json.loads(message)
        actual = sorted({row["actual"] for row in rows})
        reasons = sorted({row["reason"] for row in rows if row["reason"]})
        report_log(
            "info",
            "Model Attention: "
            + ", ".join(actual)
            + (". " + "; ".join(reasons) if reasons else ""),
            data={"attentionDispatch": rows},
        )

    return {"attention_schedule": schedule, "attention_report": report}


def _reasons(*reasons: str) -> str:
    # Each choice repeats the reasons that still hold for the devices it was offered.
    return "; ".join(
        dict.fromkeys(part for reason in reasons for part in reason.split("; ") if part)
    )


def allowed_devices(current: int, max_gpus: int | None, unlimited: bool) -> int:
    """The most devices a native model may use after Execution Preferences.

    ``max_gpus`` is the node's limit, if it sets one. Without a limit, ``unlimited``
    allows every device the worker sees; otherwise the model keeps ``current``.
    """
    if max_gpus is None and not unlimited:
        return current
    if max_gpus is not None and max_gpus <= 1:
        return 1
    visible = native_runtime().cuda_visible_device_count()
    if visible >= 2:
        return visible if max_gpus is None else min(visible, max_gpus)
    if max_gpus is not None:
        report_log("info", "Ignoring GPU split: the worker has fewer than two CUDA devices.")
    return 1


def vae_devices(jobs: int, max_gpus: int, require: bool) -> tuple[int, ...]:
    """Reserve at most one device per independent job, before loading any VAE."""
    if max_gpus < 1 or jobs < 1:
        raise ValueError("Expected positive GPU and VAE job counts")
    count = min(jobs, allowed_devices(1, max_gpus, False))
    if count < max_gpus:
        reason = f"VAE requested {max_gpus} GPUs but only {count} can run independent jobs"
        if require:
            raise ValueError(reason)
        report_log("info", reason)
    return tuple(range(count))


def granted_vae_devices(require: bool) -> tuple[int, ...]:
    reserved = reserved_devices()
    if reserved is None:
        if require:
            raise ValueError("Parallel VAE execution requires a managed workflow")
        return (0,)
    devices = tuple(i for i in reserved if native_pool.device_limit(i))
    if not devices or (require and devices != reserved):
        raise MemoryError(f"VAE reserved GPUs {reserved} but received memory on {devices}")
    if devices != reserved:
        report_log("info", f"VAE using GPUs {devices} with available memory instead of {reserved}")
    return devices


def sampling_devices(
    plan: HostPlan, steps: int, cfg: float, shapes: Sequence[Sequence[int]]
) -> OfferedRanks:
    """The runtime's choice of devices and split for a sample of ``plan``.

    A direct call is offered the model's devices whole. A call the worker manages is
    offered the devices it reserved at what each was granted, so a device that was
    granted too little to help is left out and never opened, whichever ordinal it has,
    and the sample runs on the ones that can hold the model. A device that holds bytes
    the call can reuse is offered at those bytes even when it was granted no growth.
    The reason covers both the reservation's choice and this one.
    """
    reserved = reserved_devices()
    whole = offered_ranks(plan, steps, cfg, shapes)
    if reserved is None:
        return whole

    def granted(ordinal: int) -> int:
        limit = native_pool.device_limit(ordinal)
        if limit is None:
            # Only a direct caller is offered a device whole, and it reserved none.
            raise MemoryError(f"This call holds no grant for vram:cuda:{ordinal}")
        return limit

    budgets = {ordinal: granted(ordinal) for ordinal in reserved}
    if not any(budgets.values()):
        raise MemoryError("No native memory was granted on a device reserved for this call")
    chosen = offered_ranks(plan, steps, cfg, shapes, budgets)
    return chosen._replace(reason=_reasons(chosen.reason, whole.reason))


def describe_dispatch(offered: int, requested: str, chosen: Any, actual: Any) -> tuple[str, str]:
    """A sentence part saying what ``actual``, the sampler's dispatch, runs on and why,
    and the reason alone. ``chosen`` is what `sampling_devices` returned for the call."""
    reason = _reasons(actual.reason, chosen.reason)
    why = reason
    # Dispatch names the method without the count, policy or block proportions.
    if requested.startswith("exact:"):
        requested = requested.split(":", 2)[2]
    method = requested.removeprefix("require:").partition(":")[0]
    if method not in ("auto", actual.split):
        # The sample runs another split than the one asked for, so say it is a fallback.
        asked = f"fallback for requested {method}"
        why = f"{asked}: {reason}" if reason else asked
    text = f"{actual.ranks} of {offered} allowed GPUs, {_SPLITS[actual.split]}"
    return (f"{text} ({why})" if why else text), reason


def report_weight_ranges(engine: Any, strategy: str) -> None:
    """Read the final cut on the sampling thread, after any first-pass re-cut."""
    if "weights" not in strategy.split(":"):
        return
    ranges = engine.weight_ranges()
    if not ranges:
        return  # The sampler fell back to another strategy.
    stages = ", ".join(f"GPU {gpu}: blocks {start}-{end - 1}" for gpu, start, end in ranges)
    report_log(
        "info",
        f"Split weights ran on {stages}.",
        data={
            "weightRanges": [
                {"deviceOrdinal": gpu, "firstBlock": start, "endBlockExclusive": end}
                for gpu, start, end in ranges
            ]
        },
    )
