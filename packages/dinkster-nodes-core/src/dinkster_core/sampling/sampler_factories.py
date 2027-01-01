"""Native ComfyUI sampler factory nodes backed by dinkster_inference."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from dinkster_api.v1 import (
    BooleanWidget,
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
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import SAMPLER as _SAMPLER

_CATEGORY = "model/sampling/samplers"


def _ab3_choices() -> tuple[str, ...]:
    # AB3 shipped in 0.1.22 after an earlier run on the 0.1.19 development line.
    # Registration must not import inference or Torch, even on a native worker.
    try:
        public = version("dinkster-inference").partition("+")[0]
    except PackageNotFoundError:
        return ()
    parts = public.split(".")
    if all(part.isdecimal() for part in parts) and tuple(map(int, parts)) >= (0, 1, 22):
        return ("ab3",)
    release, _, build = public.partition(".dev")
    if release == "0.1.19" and build.isdecimal() and int(build) >= 6365:
        return ("ab3",)
    return ()


SAMPLER_NAMES = (
    "euler",
    "euler_cfg_pp",
    "euler_ancestral",
    "euler_ancestral_cfg_pp",
    "heun",
    "heunpp2",
    "exp_heun_2_x0",
    "exp_heun_2_x0_sde",
    "dpm_2",
    "dpm_2_ancestral",
    "lms",
    *_ab3_choices(),
    "dpm_fast",
    "dpm_adaptive",
    "dpmpp_2s_ancestral",
    "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_sde",
    "dpmpp_sde_gpu",
    "dpmpp_2m",
    "dpmpp_2m_cfg_pp",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu",
    "dpmpp_2m_sde_heun",
    "dpmpp_2m_sde_heun_gpu",
    "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu",
    "ddpm",
    "lcm",
    "ipndm",
    "ipndm_v",
    "deis",
    "cfgpp_ud10_ab",
    "res_multistep",
    "res_multistep_cfg_pp",
    "res_multistep_ancestral",
    "res_multistep_ancestral_cfg_pp",
    "gradient_estimation",
    "gradient_estimation_cfg_pp",
    "er_sde",
    "seeds_2",
    "seeds_3",
    "sa_solver",
    "sa_solver_pece",
    "ddim",
    "uni_pc",
    "uni_pc_bh2",
)


def _runtime_samplers() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.samplers")


def samplers_for(name: str) -> Any:
    # KSampler silently substitutes its first sampler for an unknown name.
    samplers = _runtime_samplers()
    if name not in samplers.KSampler.SAMPLERS:
        raise ValueError(f"Installed dinkster-inference does not support sampler {name!r}")
    return samplers


def _sampler_output(sampler: Any) -> Mapping[str, object]:
    return {"SAMPLER": sampler}


def _float(
    name: str,
    default: float,
    maximum: float,
    *,
    minimum: float = 0.0,
    step: float = 0.01,
    doc: str = "",
) -> Input:
    return Input(
        name,
        _FLOAT,
        default=default,
        tooltip=doc,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def _schema(
    node_type: str,
    inputs: tuple[Input | Section, ...],
    *,
    display_name: str = "",
    search_terms: tuple[str, ...] = (),
    description: str = "",
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=_CATEGORY,
        body=(
            *inputs,
            Output("SAMPLER", _SAMPLER),
        ),
        search_terms=search_terms,
        description=description,
    )


class KSamplerSelect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.k_sampler_select",
                (Input("sampler_name", _COMBO, widget=ComboWidget(options=SAMPLER_NAMES)),),
                display_name="K Sampler Select",
            ),
            "KSamplerSelect",
        )

    @classmethod
    def execute(cls, *, sampler_name: str) -> Mapping[str, object]:
        return _sampler_output(samplers_for(sampler_name).sampler_object(sampler_name))


class SamplerEulerAncestral(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_euler_ancestral",
                (
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _float(
                                "eta",
                                1.0,
                                100.0,
                            ),
                            _float(
                                "s_noise",
                                1.0,
                                100.0,
                            ),
                        ),
                    ),
                ),
                display_name="Sampler Euler Ancestral",
            ),
            "SamplerEulerAncestral",
        )

    @classmethod
    def execute(cls, *, eta: float, s_noise: float) -> Mapping[str, object]:
        return _sampler_output(
            _runtime_samplers().ksampler("euler_ancestral", {"eta": eta, "s_noise": s_noise})
        )


class SamplerEulerAncestralCFGPP(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_euler_ancestral_cfgpp",
                (_float("eta", 1.0, 1.0), _float("s_noise", 1.0, 10.0)),
                display_name="Sampler Euler Ancestral CFG++",
                search_terms=("SamplerEulerAncestralCFG++",),
            ),
            "SamplerEulerAncestralCFGPP",
        )

    @classmethod
    def execute(cls, *, eta: float, s_noise: float) -> Mapping[str, object]:
        return _sampler_output(
            _runtime_samplers().ksampler("euler_ancestral_cfg_pp", {"eta": eta, "s_noise": s_noise})
        )


class SamplerLMS(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_lms",
                (
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input("order", _INT, default=4, widget=NumberWidget(min=1, max=100)),
                        ),
                    ),
                ),
                display_name="Sampler LMS",
            ),
            "SamplerLMS",
        )

    @classmethod
    def execute(cls, *, order: int) -> Mapping[str, object]:
        return _sampler_output(_runtime_samplers().ksampler("lms", {"order": order}))


class SamplerDPMPP_3M_SDE(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_dpmpp_3_m_sde",
                (
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _float(
                                "eta",
                                1.0,
                                100.0,
                            ),
                            _float(
                                "s_noise",
                                1.0,
                                100.0,
                            ),
                            Input(
                                "noise_device",
                                _COMBO,
                                widget=ComboWidget(options=("gpu", "cpu")),
                            ),
                        ),
                    ),
                ),
                display_name="Sampler DPMPP 3M SDE",
            ),
            "SamplerDPMPP_3M_SDE",
        )

    @classmethod
    def execute(cls, *, eta: float, s_noise: float, noise_device: str) -> Mapping[str, object]:
        name = "dpmpp_3m_sde" if noise_device == "cpu" else "dpmpp_3m_sde_gpu"
        return _sampler_output(_runtime_samplers().ksampler(name, {"eta": eta, "s_noise": s_noise}))


class SamplerDPMPP_2M_SDE(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_dpmpp_2_m_sde",
                (
                    Input("solver_type", _COMBO, widget=ComboWidget(options=("midpoint", "heun"))),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _float(
                                "eta",
                                1.0,
                                100.0,
                            ),
                            _float(
                                "s_noise",
                                1.0,
                                100.0,
                            ),
                            Input(
                                "noise_device",
                                _COMBO,
                                widget=ComboWidget(options=("gpu", "cpu")),
                            ),
                        ),
                    ),
                ),
                display_name="Sampler DPMPP 2M SDE",
            ),
            "SamplerDPMPP_2M_SDE",
        )

    @classmethod
    def execute(
        cls, *, solver_type: str, eta: float, s_noise: float, noise_device: str
    ) -> Mapping[str, object]:
        name = "dpmpp_2m_sde" if noise_device == "cpu" else "dpmpp_2m_sde_gpu"
        return _sampler_output(
            _runtime_samplers().ksampler(
                name, {"eta": eta, "s_noise": s_noise, "solver_type": solver_type}
            )
        )


class SamplerDPMPP_SDE(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_dpmpp_sde",
                (
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _float(
                                "eta",
                                1.0,
                                100.0,
                            ),
                            _float(
                                "s_noise",
                                1.0,
                                100.0,
                            ),
                            _float(
                                "r",
                                0.5,
                                100.0,
                            ),
                            Input(
                                "noise_device",
                                _COMBO,
                                widget=ComboWidget(options=("gpu", "cpu")),
                            ),
                        ),
                    ),
                ),
                display_name="Sampler DPMPP SDE",
            ),
            "SamplerDPMPP_SDE",
        )

    @classmethod
    def execute(
        cls, *, eta: float, s_noise: float, r: float, noise_device: str
    ) -> Mapping[str, object]:
        name = "dpmpp_sde" if noise_device == "cpu" else "dpmpp_sde_gpu"
        return _sampler_output(
            _runtime_samplers().ksampler(name, {"eta": eta, "s_noise": s_noise, "r": r})
        )


class SamplerDPMPP_2S_Ancestral(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_dpmpp_2_s_ancestral",
                (_float("eta", 1.0, 100.0), _float("s_noise", 1.0, 100.0)),
                display_name="Sampler DPMPP 2S Ancestral",
            ),
            "SamplerDPMPP_2S_Ancestral",
        )

    @classmethod
    def execute(cls, *, eta: float, s_noise: float) -> Mapping[str, object]:
        return _sampler_output(
            _runtime_samplers().ksampler("dpmpp_2s_ancestral", {"eta": eta, "s_noise": s_noise})
        )


class SamplerDPMAdaptative(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_dpm_adaptative",
                (
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input("order", _INT, default=3, widget=NumberWidget(min=2, max=3)),
                            _float(
                                "rtol",
                                0.05,
                                100.0,
                            ),
                            _float(
                                "atol",
                                0.0078,
                                100.0,
                            ),
                            _float(
                                "h_init",
                                0.05,
                                100.0,
                            ),
                            _float(
                                "pcoeff",
                                0.0,
                                100.0,
                            ),
                            _float(
                                "icoeff",
                                1.0,
                                100.0,
                            ),
                            _float(
                                "dcoeff",
                                0.0,
                                100.0,
                            ),
                            _float(
                                "accept_safety",
                                0.81,
                                100.0,
                            ),
                            _float(
                                "eta",
                                0.0,
                                100.0,
                            ),
                            _float(
                                "s_noise",
                                1.0,
                                100.0,
                            ),
                        ),
                    ),
                ),
                display_name="Sampler DPM Adaptative",
            ),
            "SamplerDPMAdaptative",
        )

    @classmethod
    def execute(
        cls,
        *,
        order: int,
        rtol: float,
        atol: float,
        h_init: float,
        pcoeff: float,
        icoeff: float,
        dcoeff: float,
        accept_safety: float,
        eta: float,
        s_noise: float,
    ) -> Mapping[str, object]:
        return _sampler_output(
            _runtime_samplers().ksampler(
                "dpm_adaptive",
                {
                    "order": order,
                    "rtol": rtol,
                    "atol": atol,
                    "h_init": h_init,
                    "pcoeff": pcoeff,
                    "icoeff": icoeff,
                    "dcoeff": dcoeff,
                    "accept_safety": accept_safety,
                    "eta": eta,
                    "s_noise": s_noise,
                },
            )
        )


class SamplerER_SDE(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_er_sde",
                (
                    Input(
                        "solver_type",
                        _COMBO,
                        widget=ComboWidget(options=("ER-SDE", "Reverse-time SDE", "ODE")),
                    ),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "max_stage",
                                _INT,
                                default=3,
                                widget=NumberWidget(min=1, max=3),
                            ),
                            _float(
                                "eta",
                                1.0,
                                10.0,
                                doc=(
                                    "Stochastic strength of SDEs.\n"
                                    "When eta=0, they reduce to deterministic ODE.\n"
                                    "Large eta may cause invalid outputs.\n"
                                    "If this occurs, try decreasing this value."
                                ),
                            ),
                            _float(
                                "s_noise",
                                1.0,
                                100.0,
                            ),
                        ),
                    ),
                ),
                display_name="Sampler ER SDE",
            ),
            "SamplerER_SDE",
        )

    @classmethod
    def execute(
        cls, *, solver_type: str, max_stage: int, eta: float, s_noise: float
    ) -> Mapping[str, object]:
        initialize_inference_process()

        def er_sde_noise_scaler(x: Any) -> Any:
            return x * ((x**0.3).exp() + 10.0) ** eta

        def reverse_time_sde_noise_scaler(x: Any) -> Any:
            return x ** (eta + 1)

        def ode_noise_scaler(x: Any) -> Any:
            return x

        solver_scalers = {
            "ER-SDE": er_sde_noise_scaler,
            "Reverse-time SDE": reverse_time_sde_noise_scaler,
            "ODE": ode_noise_scaler,
        }
        if solver_type == "ODE" or eta == 0:
            s_noise = 0.0
            solver_type = "ODE"
        return _sampler_output(
            _runtime_samplers().ksampler(
                "er_sde",
                {
                    "s_noise": s_noise,
                    "noise_scaler": solver_scalers[solver_type],
                    "max_stage": max_stage,
                },
            )
        )


class SamplerSASolver(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_sa_solver",
                (
                    Input("model", _MODEL),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _float(
                                "eta",
                                1.0,
                                10.0,
                            ),
                            _float("sde_start_percent", 0.2, 1.0, step=0.001),
                            _float("sde_end_percent", 0.8, 1.0, step=0.001),
                            _float(
                                "s_noise",
                                1.0,
                                100.0,
                            ),
                            Input(
                                "predictor_order",
                                _INT,
                                default=3,
                                widget=NumberWidget(min=1, max=6),
                            ),
                            Input(
                                "corrector_order",
                                _INT,
                                default=4,
                                widget=NumberWidget(min=0, max=6),
                            ),
                            Input(
                                "use_pece",
                                _BOOLEAN,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                            Input(
                                "simple_order_2",
                                _BOOLEAN,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                ),
                search_terms=("sde",),
                display_name="Sampler SA Solver",
            ),
            "SamplerSASolver",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        eta: float,
        sde_start_percent: float,
        sde_end_percent: float,
        s_noise: float,
        predictor_order: int,
        corrector_order: int,
        use_pece: bool,
        simple_order_2: bool,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        model_sampling = model.get_model_object("model_sampling")
        start_sigma = model_sampling.percent_to_sigma(sde_start_percent)
        end_sigma = model_sampling.percent_to_sigma(sde_end_percent)
        sa_solver = importlib.import_module("dinkster_inference.k_diffusion.sa_solver")
        tau_func = sa_solver.get_tau_interval_func(start_sigma, end_sigma, eta=eta)
        return _sampler_output(
            _runtime_samplers().ksampler(
                "sa_solver",
                {
                    "tau_func": tau_func,
                    "s_noise": s_noise,
                    "predictor_order": predictor_order,
                    "corrector_order": corrector_order,
                    "use_pece": use_pece,
                    "simple_order_2": simple_order_2,
                },
            )
        )


class SamplerSEEDS2(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_seeds2",
                (
                    Input("solver_type", _COMBO, widget=ComboWidget(options=("phi_1", "phi_2"))),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _float("eta", 1.0, 100.0, doc="Stochastic strength"),
                            _float("s_noise", 1.0, 100.0, doc="SDE noise multiplier"),
                            _float(
                                "r",
                                0.5,
                                1.0,
                                minimum=0.01,
                                doc="Relative step size for the intermediate stage (c2 node)",
                            ),
                        ),
                    ),
                ),
                search_terms=("sde", "exp heun"),
                description=(
                    "This sampler node can represent multiple samplers:\n\n"
                    "seeds_2\n"
                    "- default setting\n\n"
                    "exp_heun_2_x0\n"
                    "- solver_type=phi_2, r=1.0, eta=0.0\n\n"
                    "exp_heun_2_x0_sde\n"
                    "- solver_type=phi_2, r=1.0, eta=1.0, s_noise=1.0"
                ),
                display_name="Sampler SEEDS2",
            ),
            "SamplerSEEDS2",
        )

    @classmethod
    def execute(
        cls, *, solver_type: str, eta: float, s_noise: float, r: float
    ) -> Mapping[str, object]:
        return _sampler_output(
            _runtime_samplers().ksampler(
                "seeds_2", {"eta": eta, "s_noise": s_noise, "r": r, "solver_type": solver_type}
            )
        )
