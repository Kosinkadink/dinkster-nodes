"""The devices a native sample or text encoder runs on, as the runtime chooses them."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from dinkster_api.v1 import report_log

from .native_memory import (
    HostPlan,
    OfferedRanks,
    Weights,
    native_pool,
    native_runtime,
    offered_ranks,
    reserved_devices,
)

_SPLITS = {
    "single": "single GPU",
    "window": "context windows",
    "guidance": "split CFG",
    "sequence": "Ulysses",
    "ring": "Ring attention (BF16 transfer)",
    "ring_fp8": "Ring attention (FP8 transfer)",
}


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
    if requested not in ("auto", actual.split):
        # The sample runs another split than the one asked for, so say it is a fallback.
        asked = f"fallback for requested {requested}"
        why = f"{asked}: {reason}" if reason else asked
    text = f"{actual.ranks} of {offered} allowed GPUs, {_SPLITS[actual.split]}"
    return (f"{text} ({why})" if why else text), reason


_ENCODER_METHODS = {"single": "whole", "pp": "pipeline", "tp": "tensor parallel"}


@dataclass(frozen=True)
class EncoderExecution:
    """What Execution Preferences asks of a native text encoder: the most devices it may
    be laid out on, and the strategy, in the runtime's words (``auto``, ``pp`` or ``tp``,
    ``require:`` before a split that must not fall back, ``exact:N:`` before either for a
    device count that must be met).

    ``device`` is one CUDA device the caller chose, by its ordinal in this worker. The
    encoder is then offered that device alone, so it runs whole there, and a split that
    needs more devices falls back or is refused as on a worker with one GPU. Without it
    the encoder is offered the first ``devices`` devices.

    The runtime chooses the layout and refuses what it cannot run as asked. Without
    preferences the encoder runs whole on the first device and the runtime is not asked.
    """

    devices: int = 1
    strategy: str = "auto"
    device: int | None = None

    def prefer(
        self, max_gpus: int | None, strategy: str | None, device: int | None = None
    ) -> EncoderExecution:
        """These preferences after a node asked for ``max_gpus`` devices at most, a
        ``strategy`` and a ``device``. A request without a device forgets an earlier one."""
        if device is None:
            # Resolve once so the reservation plan and the encode see the same ceiling.
            devices = allowed_devices(self.devices, max_gpus, unlimited=strategy is not None)
        else:
            visible = native_runtime().cuda_visible_device_count()
            if not 0 <= device < visible:
                raise ValueError(
                    f"GPU {device} was chosen for a text encoder, and this worker sees "
                    f"{visible} CUDA device(s), numbered from 0. Choose one of those"
                )
            devices = 1
        return replace(self, devices=devices, strategy=strategy or self.strategy, device=device)

    def layout(self, weights: Weights) -> OfferedRanks:
        """The runtime's choice of method and devices for the encoder that runs
        ``weights``: the method as the split, and the devices by ordinal in the order
        of its parts.

        The allowed devices are offered whole, when the call is planned and when it
        runs, so both make the same choice. What a managed call is granted on a device
        decides how much of the encoder stays there, not its layout: a call that
        declared tensor parallel ranks can load nothing else.
        """
        if self == EncoderExecution():
            return HostPlan.encoder
        runtime = native_runtime()
        choose = getattr(runtime, "text_encoder_ranks", None)
        if choose is None:
            raise RuntimeError(
                "The installed dinkster-runtime cannot lay out a text encoder. Install the "
                "runtime these packs are paired with, or give the text encoder no "
                "Execution Preferences"
            )
        ordinals = tuple(range(self.devices)) if self.device is None else (self.device,)
        chosen = choose(
            [dict(item) for item in weights],
            [runtime.cuda_device_capacity(ordinal) for ordinal in ordinals],
            strategy=self.strategy,
            ordinals=list(ordinals),
        )
        # The runtime answers with places among the devices it was offered.
        places: Sequence[int] = chosen.devices
        return OfferedRanks(tuple(ordinals[place] for place in places), chosen.split, chosen.reason)

    def plan(self, key: str, weights: Weights, **rest: Any) -> HostPlan:
        """The host plan of the encoder that runs ``weights``, laid out as the runtime
        chooses. An encoder that is not whole on the first device is kept under a key
        of its own, and tensor parallel ranks are declared with the weights."""
        layout = self.layout(weights)
        if layout.split == "tp":
            weights = tuple({**item, "tp_ranks": layout.ranks} for item in weights)
        if layout[:2] != ((0,), "single"):
            key = json.dumps([key, layout.split, layout.devices])
        return HostPlan(key, weights, encoder=layout, **rest)

    def resident(
        self, plan: HostPlan, name: str, load: Callable[[Any, Any, Any, dict[str, str]], Any]
    ) -> tuple[Any, Any]:
        """Return the encoder of ``plan``, loading it once as the plan lays it out, and
        the grant this call runs it under.

        ``load`` is given the runtime, where the encoder loads, the grant and the
        keywords that name its layout to the runtime: a backend and none for a whole
        encoder, and for a split one the backends in the order of its parts and its
        ``method``. An encoder with preferences logs what it runs on, and why when that
        is not what was asked.
        """
        layout = plan.encoder
        backends, grant = native_pool.backends(layout.devices)

        def loaded() -> Any:
            if layout.split == "single":
                return load(native_runtime(), backends[0], grant, {})
            return load(native_runtime(), backends, grant, {"method": layout.split})

        engine = native_pool.obtain_model(plan.key, loaded, grant)
        native_pool.model_loaded(engine)
        native_pool.label_model(engine, name)
        self.report(name, layout)
        return engine, grant

    def report(self, name: str, layout: OfferedRanks) -> None:
        """Log what the encoder called ``name`` runs on as ``layout``, and why when that
        is not what was asked. An encoder without preferences logs nothing."""
        if self != EncoderExecution():
            report_log(
                "info",
                f"{name} runs {self.describe(layout)}.",
                data={
                    "deviceOrdinals": list(layout.devices),
                    "preferredSplit": self.strategy,
                    "actualSplit": layout.split,
                    "reason": layout.reason,
                },
            )

    def describe(self, layout: OfferedRanks) -> str:
        """A sentence part saying what the encoder laid out as ``layout`` runs on, and
        why when that is not the split or every device that was asked for."""
        gpus = " and ".join(f"GPU {ordinal}" for ordinal in layout.devices)
        text = f"{_ENCODER_METHODS[layout.split]} on {gpus}"
        asked = self.strategy.rsplit(":", 1)[-1]
        why = layout.reason
        if asked not in ("auto", layout.split):
            # The encoder runs another method than the one asked for: say it is a fallback.
            why = ": ".join(filter(None, (f"fallback for requested {asked}", why)))
        return f"{text} ({why})" if why else text
