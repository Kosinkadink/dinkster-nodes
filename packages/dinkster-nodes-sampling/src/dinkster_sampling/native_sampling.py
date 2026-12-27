"""Carry a native model through the nodes the K Sampler blueprint is made of.

The editor replaces K Sampler with Prepare Sampling, a guider and Sampler Custom
Advanced. A native model samples whole in its runtime, which makes the noise and the
simple schedule itself unless the model accepts explicit sigmas. Noise and sampler
must still match the prepared request.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dinkster_api.v1 import materialize_latent
from dinkster_inference_wire.sampling_wire import BuiltinSamplerSelection, SigmaSchedule
from dinkster_pack_helpers.native_memory import HostPlan

from .noise import seeded_noise
from .progress import sampling_callback

UNIPC = ("uni_pc", "uni_pc_bh2")
NATIVE_SAMPLERS = ("euler", "heun", "dpmpp_2m", "res_multistep", *UNIPC)
NATIVE_MAX_STEPS = 1000
UNIPC_LIMIT = "UniPC needs an extra scheduler interval. Choose at most 999 steps."
_PREPARED = (
    "Native sampling needs the prepared model, noise and sampler of one Prepare Sampling "
    "node, unchanged. Use its sigmas unless the model supports explicit schedules."
)


def whole_run(
    steps: int, *, add_noise: bool, start_step: int | None, last_step: int | None
) -> bool:
    """Whether a request samples its whole schedule from noise.

    A last step at or past the final one ends the schedule there and leaves no noise,
    whatever was asked about leftover noise.
    """
    return add_noise and not start_step and (last_step is None or last_step >= steps)


def check_native_sampling(
    sampler_name: str, steps: int, scheduler: str, denoise: float, *, whole: bool
) -> None:
    """Refuse what no native model samples. `whole` is what `whole_run` says of the request."""
    if sampler_name not in NATIVE_SAMPLERS:
        raise ValueError(f"Native sampling does not support sampler {sampler_name!r}")
    if not 1 <= steps <= NATIVE_MAX_STEPS:
        raise ValueError(f"Native sampling requires 1 to {NATIVE_MAX_STEPS} steps")
    if sampler_name in UNIPC and steps == NATIVE_MAX_STEPS:
        raise ValueError(UNIPC_LIMIT)
    if scheduler != "simple" or denoise != 1 or not whole:
        raise ValueError("Native sampling requires a simple schedule and full denoise from noise")


def sample_native(
    model: Any,
    *,
    latent: object,
    positive: object,
    negative: object,
    seed: int,
    steps: int,
    cfg: float,
    sampler: str,
    sigmas: tuple[float, ...] | None = None,
) -> Mapping[str, object]:
    """One whole sample of a native model, reporting its steps as the node's progress."""
    with sampling_callback() as callback:

        def progress(step: int, total: int) -> None:
            callback(step, None, None, total)

        return model.sample_native(
            latent=latent,
            positive=positive,
            negative=negative,
            seed=seed,
            steps=steps,
            cfg=cfg,
            sampler=sampler,
            progress=progress,
            **({"sigmas": sigmas} if sigmas is not None else {}),
        )


@dataclass(frozen=True)
class PreparedNativeModel:
    """A native model with the seed, steps and sampler Prepare Sampling was given."""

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
    """One sampling call of a prepared native model, as its guider node was given it.

    Sampler Custom Advanced reserves for the call from this value, as K Sampler does
    from its own inputs, and then runs it.
    """

    prepared: PreparedNativeModel
    positive: Any
    negative: Any
    cfg: float

    _dinkster_reservation_plan = "native"

    def native_host_plan(self) -> HostPlan:
        return self.prepared.native_host_plan()

    @property
    def steps(self) -> int:
        return self.prepared.steps

    @property
    def sampler(self) -> str:
        return self.prepared.sampler

    def sample(
        self, *, noise: object, sampler: object, sigmas: object, latent_image: object
    ) -> Mapping[str, object]:
        prepared = self.prepared
        given = {"noise": noise, "sampler": sampler, "sigmas": sigmas}
        explicit = None
        for name, expected in prepared.schedule().items():
            if (
                name == "sigmas"
                and not isinstance(sigmas, SigmaSchedule)
                and prepared.sampler == "euler"
                and getattr(prepared.model, "supports_explicit_euler_sigmas", False)
            ):
                tensor = materialize_latent(sigmas)
                if (
                    getattr(tensor, "shape", None) != (prepared.steps + 1,)
                    or not tensor.is_floating_point()
                ):
                    raise ValueError("Expected one more floating-point sigma than steps")
                explicit = tuple(tensor.float().tolist())
                if (
                    explicit[0] != 1
                    or explicit[-1] != 0
                    or not all(a > b for a, b in zip(explicit, explicit[1:], strict=False))
                ):
                    raise ValueError("Sigmas must strictly decrease from 1 to 0")
                continue
            # Compare like with like: an edited value can be a tensor.
            if type(given[name]) is not type(expected) or given[name] != expected:
                raise ValueError(_PREPARED)
        return sample_native(
            prepared.model,
            latent=latent_image,
            positive=self.positive,
            negative=self.negative,
            seed=prepared.seed,
            steps=prepared.steps,
            cfg=self.cfg,
            sampler=prepared.sampler,
            sigmas=explicit,
        )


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
    """Prepare Sampling's outputs for a native model, or None for a Python model."""
    if getattr(model, "sample_native", None) is None:
        return None
    check_native_sampling(sampler_name, steps, scheduler, denoise, whole=whole)
    if isinstance(model, PreparedNativeModel):
        model = model.model
    prepared = PreparedNativeModel(model, seed, steps, sampler_name)
    return {"prepared_model": prepared, **prepared.schedule()}


def native_guider(model: Any, positive: Any, negative: Any, cfg: float) -> NativeGuider | None:
    """The guider of a prepared native model, or None for a Python model."""
    if isinstance(model, PreparedNativeModel):
        # Without a negative prompt the runtime samples the positive branch alone.
        return NativeGuider(model, positive, negative, cfg if negative is not None else 1.0)
    if getattr(model, "sample_native", None) is not None:
        raise ValueError(_PREPARED)
    return None
