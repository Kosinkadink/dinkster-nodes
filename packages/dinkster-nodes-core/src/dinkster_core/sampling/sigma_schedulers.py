"""Native ComfyUI sigma scheduler nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    ComboOption,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import SIGMAS as _SIGMAS
from dinkster_pack_helpers.declarations import integer_input as _integer

_CATEGORY = "model/sampling/schedulers"


SCHEDULER_NAMES = (
    "simple",
    "sgm_uniform",
    "karras",
    "exponential",
    "ddim_uniform",
    "beta",
    "normal",
    "linear_quadratic",
    "kl_optimal",
)


def _float(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
    step: float,
) -> Input:
    return Input(
        name,
        _FLOAT,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


class BasicScheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.basic_scheduler",
                category=_CATEGORY,
                body=(
                    Input("model", _MODEL),
                    Input(
                        "scheduler",
                        _COMBO,
                        widget=ComboWidget(tuple(ComboOption(value) for value in SCHEDULER_NAMES)),
                    ),
                    _integer("steps", 20, 1, 10_000),
                    _float(
                        "denoise",
                        1.0,
                        0.0,
                        1.0,
                        0.01,
                    ),
                    Output("SIGMAS", _SIGMAS),
                ),
                display_name="Basic Scheduler",
            ),
            "BasicScheduler",
        )

    @classmethod
    def execute(
        cls, *, model: Any, scheduler: str, steps: int, denoise: float
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        if denoise <= 0.0:
            return cls.outputs(SIGMAS=torch.FloatTensor([]))
        initialize_inference_process()
        samplers = importlib.import_module("dinkster_inference.samplers")
        total_steps = int(steps / denoise) if denoise < 1.0 else steps
        sigmas = samplers.calculate_sigmas(
            model.get_model_object("model_sampling"), scheduler, total_steps
        ).cpu()
        return cls.outputs(SIGMAS=sigmas[-(steps + 1) :])


class KarrasScheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.karras_scheduler",
                category=_CATEGORY,
                body=(
                    _integer("steps", 20, 1, 10_000),
                    Section(
                        "advanced",
                        label="Sigma Curve",
                        collapsed=True,
                        rows=(
                            _float("sigma_max", 14.614642, 0.0, 5000.0, 0.01),
                            _float("sigma_min", 0.0291675, 0.0, 5000.0, 0.01),
                            _float("rho", 7.0, 0.0, 100.0, 0.01),
                        ),
                    ),
                    Output("SIGMAS", _SIGMAS),
                ),
                display_name="Karras Scheduler",
            ),
            "KarrasScheduler",
        )

    @classmethod
    def execute(
        cls, *, steps: int, sigma_max: float, sigma_min: float, rho: float
    ) -> Mapping[str, object]:
        initialize_inference_process()
        sampling = importlib.import_module("dinkster_inference.k_diffusion.sampling")
        return cls.outputs(SIGMAS=sampling.get_sigmas_karras(steps, sigma_min, sigma_max, rho=rho))


class ExponentialScheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.exponential_scheduler",
                category=_CATEGORY,
                body=(
                    _integer("steps", 20, 1, 10_000),
                    Section(
                        "advanced",
                        label="Sigma Range",
                        collapsed=True,
                        rows=(
                            _float("sigma_max", 14.614642, 0.0, 5000.0, 0.01),
                            _float("sigma_min", 0.0291675, 0.0, 5000.0, 0.01),
                        ),
                    ),
                    Output("SIGMAS", _SIGMAS),
                ),
                display_name="Exponential Scheduler",
            ),
            "ExponentialScheduler",
        )

    @classmethod
    def execute(cls, *, steps: int, sigma_max: float, sigma_min: float) -> Mapping[str, object]:
        initialize_inference_process()
        sampling = importlib.import_module("dinkster_inference.k_diffusion.sampling")
        return cls.outputs(SIGMAS=sampling.get_sigmas_exponential(steps, sigma_min, sigma_max))


class PolyexponentialScheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.polyexponential_scheduler",
                category=_CATEGORY,
                body=(
                    _integer("steps", 20, 1, 10_000),
                    Section(
                        "advanced",
                        label="Sigma Curve",
                        collapsed=True,
                        rows=(
                            _float("sigma_max", 14.614642, 0.0, 5000.0, 0.01),
                            _float("sigma_min", 0.0291675, 0.0, 5000.0, 0.01),
                            _float("rho", 1.0, 0.0, 100.0, 0.01),
                        ),
                    ),
                    Output("SIGMAS", _SIGMAS),
                ),
                display_name="Polyexponential Scheduler",
            ),
            "PolyexponentialScheduler",
        )

    @classmethod
    def execute(
        cls, *, steps: int, sigma_max: float, sigma_min: float, rho: float
    ) -> Mapping[str, object]:
        initialize_inference_process()
        sampling = importlib.import_module("dinkster_inference.k_diffusion.sampling")
        return cls.outputs(
            SIGMAS=sampling.get_sigmas_polyexponential(steps, sigma_min, sigma_max, rho=rho)
        )


class LaplaceScheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.laplace_scheduler",
                category=_CATEGORY,
                body=(
                    _integer("steps", 20, 1, 10_000),
                    Section(
                        "advanced",
                        label="Sigma Curve",
                        collapsed=True,
                        rows=(
                            _float("sigma_max", 14.614642, 0.0, 5000.0, 0.01),
                            _float("sigma_min", 0.0291675, 0.0, 5000.0, 0.01),
                            _float("mu", 0.0, -10.0, 10.0, 0.1),
                            _float("beta", 0.5, 0.0, 10.0, 0.1),
                        ),
                    ),
                    Output("SIGMAS", _SIGMAS),
                ),
                display_name="Laplace Scheduler",
            ),
            "LaplaceScheduler",
        )

    @classmethod
    def execute(
        cls, *, steps: int, sigma_max: float, sigma_min: float, mu: float, beta: float
    ) -> Mapping[str, object]:
        initialize_inference_process()
        sampling = importlib.import_module("dinkster_inference.k_diffusion.sampling")
        return cls.outputs(
            SIGMAS=sampling.get_sigmas_laplace(steps, sigma_min, sigma_max, mu=mu, beta=beta)
        )


class VPScheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.vp_scheduler",
                category=_CATEGORY,
                body=(
                    _integer("steps", 20, 1, 10_000),
                    Section(
                        "advanced",
                        label="Beta Curve",
                        collapsed=True,
                        rows=(
                            _float("beta_d", 19.9, 0.0, 5000.0, 0.01),
                            _float("beta_min", 0.1, 0.0, 5000.0, 0.01),
                            _float("eps_s", 0.001, 0.0, 1.0, 0.001),
                        ),
                    ),
                    Output("SIGMAS", _SIGMAS),
                ),
                display_name="VP Scheduler",
            ),
            "VPScheduler",
        )

    @classmethod
    def execute(
        cls, *, steps: int, beta_d: float, beta_min: float, eps_s: float
    ) -> Mapping[str, object]:
        initialize_inference_process()
        sampling = importlib.import_module("dinkster_inference.k_diffusion.sampling")
        return cls.outputs(
            SIGMAS=sampling.get_sigmas_vp(steps, beta_d=beta_d, beta_min=beta_min, eps_s=eps_s)
        )


class BetaSamplingScheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.beta_sampling_scheduler",
                category=_CATEGORY,
                body=(
                    Input("model", _MODEL),
                    _integer("steps", 20, 1, 10_000),
                    Section(
                        "advanced",
                        label="Beta Curve",
                        collapsed=True,
                        rows=(
                            _float("alpha", 0.6, 0.0, 50.0, 0.01),
                            _float("beta", 0.6, 0.0, 50.0, 0.01),
                        ),
                    ),
                    Output("SIGMAS", _SIGMAS),
                ),
                display_name="Beta Sampling Scheduler",
            ),
            "BetaSamplingScheduler",
        )

    @classmethod
    def execute(cls, *, model: Any, steps: int, alpha: float, beta: float) -> Mapping[str, object]:
        initialize_inference_process()
        samplers = importlib.import_module("dinkster_inference.samplers")
        return cls.outputs(
            SIGMAS=samplers.beta_scheduler(
                model.get_model_object("model_sampling"), steps, alpha=alpha, beta=beta
            )
        )


class SDTurboScheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.sd_turbo_scheduler",
                category=_CATEGORY,
                body=(
                    Input("model", _MODEL),
                    _integer("steps", 1, 1, 10),
                    _float(
                        "denoise",
                        1.0,
                        0.0,
                        1.0,
                        0.01,
                    ),
                    Output("SIGMAS", _SIGMAS),
                ),
                display_name="SD Turbo Scheduler",
            ),
            "SDTurboScheduler",
        )

    @classmethod
    def execute(cls, *, model: Any, steps: int, denoise: float) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        start_step = 10 - int(10 * denoise)
        timesteps = torch.flip(torch.arange(1, 11) * 100 - 1, (0,))[start_step : start_step + steps]
        sigmas = model.get_model_object("model_sampling").sigma(timesteps)
        return cls.outputs(SIGMAS=torch.cat((sigmas, sigmas.new_zeros((1,)))))
