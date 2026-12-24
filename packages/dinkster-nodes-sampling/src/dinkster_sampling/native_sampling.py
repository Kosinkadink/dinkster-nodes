"""Carry a Rust model through the nodes the K Sampler blueprint is made of.

The editor replaces K Sampler with Prepare Sampling, a guider and Sampler Custom
Advanced. A Rust model samples whole in its runtime, which makes the noise and the
simple schedule itself. So the first two nodes record what was asked and the third
hands it over. A value changed between them cannot reach the runtime and is refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dinkster_api.v1 import needed_outputs
from dinkster_inference_wire.sampling_wire import BuiltinSamplerSelection, SigmaSchedule
from dinkster_pack_helpers.native_memory import HostPlan
from dinkster_pack_helpers.native_runtime import UnsupportedNativeCapability, missing_operation

from .noise import seeded_noise
from .progress import sampling_callback

UNIPC = ("uni_pc", "uni_pc_bh2")
NATIVE_SAMPLERS = ("euler", "heun", "dpmpp_2m", "res_multistep", *UNIPC)
NATIVE_MAX_STEPS = 1000
UNIPC_LIMIT = "UniPC needs an extra scheduler interval. Choose at most 999 steps."
FROM_NOISE = "Native sampling requires a simple schedule and full denoise from noise"
_PREPARED = (
    "Native sampling needs the prepared model, noise, sampler and sigmas of one Prepare "
    "Sampling node, unchanged. The runtime makes its own noise and simple schedule."
)


def check_native_sampling(
    sampler_name: str, steps: int, scheduler: str, denoise: float, *, whole: bool
) -> None:
    """Refuse what no Rust route samples. `whole` is false for a partial or noiseless run."""
    if sampler_name not in NATIVE_SAMPLERS:
        raise UnsupportedNativeCapability(
            f"Native sampling does not support sampler {sampler_name!r}"
        )
    if not 1 <= steps <= NATIVE_MAX_STEPS:
        raise UnsupportedNativeCapability(f"Native sampling requires 1 to {NATIVE_MAX_STEPS} steps")
    if sampler_name in UNIPC and steps == NATIVE_MAX_STEPS:
        raise UnsupportedNativeCapability(UNIPC_LIMIT)
    if scheduler != "simple" or denoise != 1 or not whole:
        raise UnsupportedNativeCapability(FROM_NOISE)


@dataclass(frozen=True)
class PreparedNativeModel:
    """A Rust model with the seed, steps and sampler Prepare Sampling was given."""

    model: Any
    seed: int
    steps: int
    sampler: str

    # Tells the engine that this handle plans its own invocations.
    _dinkster_reservation_plan = "native"

    def native_host_plan(self) -> HostPlan:
        return self.model.native_host_plan()

    def schedule(self) -> Mapping[str, object]:
        """The noise, sampler and sigmas outputs that stand for this request."""
        return {
            "noise": seeded_noise(self.seed, True),
            "sampler": BuiltinSamplerSelection(self.sampler, ()),
            # Nominal: the runtime derives the schedule it samples from the model.
            "sigmas": SigmaSchedule(
                tuple((self.steps - step) / self.steps for step in range(self.steps + 1)), "simple"
            ),
        }

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        # Any other node sees the model it was prepared from.
        return getattr(self.model, name)


@dataclass(frozen=True)
class NativeGuider:
    """What a guider node was given for a prepared Rust model."""

    prepared: PreparedNativeModel
    positive: Any
    negative: Any
    cfg: float

    _dinkster_reservation_plan = "native"

    def native_host_plan(self) -> HostPlan:
        return self.prepared.native_host_plan()

    def sample(
        self, *, noise: object, sampler: object, sigmas: object, latent_image: object
    ) -> Mapping[str, object]:
        prepared = self.prepared
        given = {"noise": noise, "sampler": sampler, "sigmas": sigmas}
        for name, expected in prepared.schedule().items():
            # Compare like with like: an edited value can be a tensor.
            if type(given[name]) is not type(expected) or given[name] != expected:
                raise UnsupportedNativeCapability(_PREPARED)
        with sampling_callback() as callback:

            def progress(step: int, total: int) -> None:
                callback(step, None, None, total)

            sampled = prepared.model.sample_native(
                latent=latent_image,
                positive=self.positive,
                negative=self.negative,
                seed=prepared.seed,
                steps=prepared.steps,
                cfg=self.cfg,
                sampler=prepared.sampler,
                progress=progress,
            )
        needed = needed_outputs()
        if needed is None or "denoised_output" in needed:
            # A whole run ends denoised.
            return {"output": sampled, "denoised_output": sampled}
        return {"output": sampled}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        raise missing_operation(self, self.prepared.model.native_route, name)


def prepare_native(
    model: Any,
    *,
    seed: int,
    steps: int,
    sampler_name: str,
    scheduler: str,
    denoise: float,
    whole: bool,
) -> Mapping[str, object] | None:
    """Prepare Sampling's outputs for a Rust model, or None for a Python model."""
    if getattr(model, "sample_native", None) is None:
        return None
    check_native_sampling(sampler_name, steps, scheduler, denoise, whole=whole)
    if isinstance(model, PreparedNativeModel):
        model = model.model
    prepared = PreparedNativeModel(model, seed, steps, sampler_name)
    return {"prepared_model": prepared, **prepared.schedule()}


def native_guider(model: Any, positive: Any, negative: Any, cfg: float) -> NativeGuider | None:
    """The guider of a prepared Rust model, or None for a Python model."""
    if isinstance(model, PreparedNativeModel):
        # Without a negative prompt the runtime samples the positive branch alone.
        return NativeGuider(model, positive, negative, cfg if negative is not None else 1.0)
    if getattr(model, "sample_native", None) is not None:
        raise UnsupportedNativeCapability(_PREPARED)
    return None
