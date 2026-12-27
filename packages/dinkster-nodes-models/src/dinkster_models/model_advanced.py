"""Native model-sampling and model-patching nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    VAE_TYPE,
    BooleanWidget,
    ComboOption,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL

from .device_routing import apply_model_preferences

_MAX_RESOLUTION = 16384


def _float(
    name: str,
    default: float,
) -> Input:
    return Input(
        name,
        _FLOAT,
        default=default,
        widget=NumberWidget(min=0.0, max=100.0, step=0.01),
    )


def _sigma(name: str, default: float) -> Input:
    return Input(
        name,
        _FLOAT,
        default=default,
        widget=NumberWidget(min=0.0, max=1000.0, step=0.001),
    )


def _combo(
    name: str,
    options: tuple[str, ...],
    default: str,
) -> Input:
    return Input(
        name,
        _COMBO,
        default=default,
        widget=ComboWidget(tuple(ComboOption(value) for value in options)),
    )


def _sampling_schema(
    node_type: str,
    category: str,
    inputs: tuple[Input | Section, ...],
    *,
    search_terms: tuple[str, ...] = (),
    display_name: str = "",
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        category=category,
        search_terms=search_terms,
        body=(
            Input("model", _MODEL),
            *inputs,
            Output("MODEL", _MODEL),
        ),
        display_name=display_name,
    )


def _model_config(model: Any) -> Any:
    return model.model.model_config


def _patch_sampling(model: Any, sampling: Any) -> Any:
    result = model.clone()
    result.add_object_patch("model_sampling", sampling)
    return result


class ModelSamplingDiscrete(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_sampling_discrete",
                "model/patch",
                (
                    _combo(
                        "sampling",
                        ("eps", "v_prediction", "lcm", "x0", "img_to_img", "img_to_img_flow"),
                        "eps",
                    ),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "zsnr",
                                _BOOLEAN,
                                default=False,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                ),
                display_name="Model Sampling Discrete",
            ),
            "ModelSamplingDiscrete",
        )

    @classmethod
    def execute(cls, *, model: Any, sampling: str, zsnr: bool) -> Mapping[str, object]:
        model_sampling = importlib.import_module("dinkster_inference.model_sampling")
        torch = importlib.import_module("torch")
        bases: dict[str, tuple[Any, Any]] = {
            "eps": (model_sampling.ModelSamplingDiscrete, model_sampling.EPS),
            "v_prediction": (model_sampling.ModelSamplingDiscrete, model_sampling.V_PREDICTION),
            "x0": (model_sampling.ModelSamplingDiscrete, model_sampling.X0),
            "img_to_img": (model_sampling.ModelSamplingDiscrete, model_sampling.IMG_TO_IMG),
            "img_to_img_flow": (
                model_sampling.ModelSamplingDiscrete,
                model_sampling.IMG_TO_IMG_FLOW,
            ),
        }
        if sampling == "lcm":

            class LCM(model_sampling.EPS):
                def calculate_denoised(
                    self, sigma: Any, model_output: Any, model_input: Any
                ) -> Any:
                    timestep = self.timestep(sigma).view(
                        sigma.shape[:1] + (1,) * (model_output.ndim - 1)
                    )
                    sigma = sigma.view(sigma.shape[:1] + (1,) * (model_output.ndim - 1))
                    x0 = model_input - model_output * sigma
                    scaled_timestep = timestep * 10.0
                    c_skip = 0.25 / (scaled_timestep**2 + 0.25)
                    c_out = scaled_timestep / (scaled_timestep**2 + 0.25).sqrt()
                    return c_out * x0 + c_skip * model_input

            class Distilled(model_sampling.ModelSamplingDiscrete):
                original_timesteps = 50

                def timestep(self, sigma: Any) -> Any:
                    distances = sigma.log().to(self.log_sigmas.device) - self.log_sigmas[:, None]
                    return (
                        distances.abs().argmin(dim=0).view(sigma.shape) * self.skip_steps
                        + self.skip_steps
                        - 1
                    ).to(sigma.device)

                def sigma(self, timestep: Any) -> Any:
                    t = torch.clamp(
                        (timestep.float().to(self.log_sigmas.device) - (self.skip_steps - 1))
                        / self.skip_steps,
                        min=0,
                        max=len(self.sigmas) - 1,
                    )
                    low, high, weight = t.floor().long(), t.ceil().long(), t.frac()
                    return (
                        ((1 - weight) * self.log_sigmas[low] + weight * self.log_sigmas[high])
                        .exp()
                        .to(timestep.device)
                    )

            base, prediction = Distilled, LCM
        else:
            base, prediction = bases[sampling]
        advanced = type("ModelSamplingAdvanced", (base, prediction), {})
        patched: Any = advanced(_model_config(model), zsnr=zsnr)
        if sampling == "lcm":
            original_timesteps = 50
            patched.skip_steps = patched.num_timesteps // original_timesteps
            sigmas = torch.zeros((original_timesteps), dtype=torch.float32)
            for index in range(original_timesteps):
                sigmas[original_timesteps - 1 - index] = patched.sigmas[
                    patched.num_timesteps - 1 - index * patched.skip_steps
                ]
            patched.set_sigmas(sigmas)
        return cls.outputs(MODEL=_patch_sampling(model, patched))


class ModelSamplingContinuousEDM(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_sampling_continuous_edm",
                "model/patch",
                (
                    _combo(
                        "sampling",
                        ("v_prediction", "edm", "edm_playground_v2.5", "eps", "cosmos_rflow"),
                        "v_prediction",
                    ),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _sigma("sigma_max", 120.0),
                            _sigma("sigma_min", 0.002),
                        ),
                    ),
                ),
                display_name="Model Sampling Continuous EDM",
            ),
            "ModelSamplingContinuousEDM",
        )

    @classmethod
    def execute(
        cls, *, model: Any, sampling: str, sigma_max: float, sigma_min: float
    ) -> Mapping[str, object]:
        modules = importlib.import_module("dinkster_inference.model_sampling")
        base = (
            modules.ModelSamplingCosmosRFlow
            if sampling == "cosmos_rflow"
            else modules.ModelSamplingContinuousEDM
        )
        prediction = {
            "eps": modules.EPS,
            "edm": modules.EDM,
            "v_prediction": modules.V_PREDICTION,
            "edm_playground_v2.5": modules.EDM,
            "cosmos_rflow": modules.COSMOS_RFLOW,
        }[sampling]
        advanced = type("ModelSamplingAdvanced", (base, prediction), {})
        result = model.clone()
        patched = advanced(_model_config(model))
        patched.set_parameters(
            sigma_min, sigma_max, 0.5 if sampling in {"edm", "edm_playground_v2.5"} else 1.0
        )
        result.add_object_patch("model_sampling", patched)
        if sampling == "edm_playground_v2.5":
            result.add_object_patch(
                "latent_format",
                importlib.import_module("dinkster_inference.latent_formats").SDXL_Playground_2_5(),
            )
        return cls.outputs(MODEL=result)


class ModelSamplingContinuousV(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_sampling_continuous_v",
                "model/patch",
                (
                    _combo("sampling", ("v_prediction",), "v_prediction"),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _sigma("sigma_max", 500.0),
                            _sigma("sigma_min", 0.03),
                        ),
                    ),
                ),
                display_name="Model Sampling Continuous V",
            ),
            "ModelSamplingContinuousV",
        )

    @classmethod
    def execute(
        cls, *, model: Any, sampling: str, sigma_max: float, sigma_min: float
    ) -> Mapping[str, object]:
        modules = importlib.import_module("dinkster_inference.model_sampling")
        advanced = type(
            "ModelSamplingAdvanced", (modules.ModelSamplingContinuousV, modules.V_PREDICTION), {}
        )
        patched = advanced(_model_config(model))
        patched.set_parameters(sigma_min, sigma_max, 1.0)
        return cls.outputs(MODEL=_patch_sampling(model, patched))


class ModelSamplingStableCascade(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_sampling_stable_cascade",
                "model/patch/stable cascade",
                (_float("shift", 2.0),),
                display_name="Model Sampling Stable Cascade",
            ),
            "ModelSamplingStableCascade",
        )

    @classmethod
    def execute(cls, *, model: Any, shift: float) -> Mapping[str, object]:
        modules = importlib.import_module("dinkster_inference.model_sampling")
        advanced = type("ModelSamplingAdvanced", (modules.StableCascadeSampling, modules.EPS), {})
        patched = advanced(_model_config(model))
        patched.set_parameters(shift)
        return cls.outputs(MODEL=_patch_sampling(model, patched))


class ModelSamplingSD3(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_sampling_sd3",
                "model/patch/stable diffusion",
                (_float("shift", 3.0),),
                display_name="Model Sampling SD3",
            ),
            "ModelSamplingSD3",
        )

    @classmethod
    def execute(cls, *, model: Any, shift: float) -> Mapping[str, object]:
        # A native model samples in the runtime, which takes the shift as a number.
        native = getattr(model, "with_native_sampling_shift", None)
        if native is not None:
            return cls.outputs(MODEL=native(shift))
        return _flow_patch(model, shift, multiplier=1000)


def _flow_patch(
    model: Any, shift: float, *, multiplier: float, velocity: bool = False
) -> Mapping[str, object]:
    modules = importlib.import_module("dinkster_inference.model_sampling")
    advanced = type(
        "ModelSamplingAdvanced",
        (
            modules.ModelSamplingDiscreteFlow,
            modules.IMG_TO_IMG_VELOCITY if velocity else modules.CONST,
        ),
        {},
    )
    result = model.clone()
    patched = advanced(_model_config(model))
    patched.set_parameters(shift=shift, multiplier=multiplier)
    original = result.get_model_object("model_sampling")
    if hasattr(original, "noise_scale"):
        patched.set_noise_scale(original.noise_scale)
    result.add_object_patch("model_sampling", patched)
    return ModelSamplingSD3.outputs(MODEL=result)


class ModelSamplingAuraFlow(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_sampling_aura_flow",
                "model/patch",
                (
                    _float("shift", 1.73),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "sampling",
                                _COMBO,
                                required=False,
                                default="flow",
                                widget=ComboWidget(
                                    (ComboOption("flow"), ComboOption("img_to_img_velocity"))
                                ),
                            ),
                        ),
                    ),
                ),
                display_name="Model Sampling AuraFlow",
            ),
            "ModelSamplingAuraFlow",
        )

    @classmethod
    def execute(cls, *, model: Any, shift: float, sampling: str = "flow") -> Mapping[str, object]:
        # A native model samples in the runtime, which takes the shift as a number.
        native = getattr(model, "with_native_sampling_shift", None)
        if native is not None:
            if sampling != "flow":
                raise ValueError("A native model samples with flow sampling alone")
            return cls.outputs(MODEL=native(shift))
        return _flow_patch(model, shift, multiplier=1.0, velocity=sampling == "img_to_img_velocity")


class ModelSamplingFlux(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_sampling_flux",
                "model/patch/flux",
                (
                    Input(
                        "width",
                        _INT,
                        default=1024,
                        widget=NumberWidget(min=16, max=_MAX_RESOLUTION, step=8),
                    ),
                    Input(
                        "height",
                        _INT,
                        default=1024,
                        widget=NumberWidget(min=16, max=_MAX_RESOLUTION, step=8),
                    ),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _float(
                                "max_shift",
                                1.15,
                            ),
                            _float(
                                "base_shift",
                                0.5,
                            ),
                        ),
                    ),
                ),
                display_name="Model Sampling Flux",
            ),
            "ModelSamplingFlux",
        )

    @classmethod
    def execute(
        cls, *, model: Any, max_shift: float, base_shift: float, width: int, height: int
    ) -> Mapping[str, object]:
        slope = (max_shift - base_shift) / 3840
        intercept = base_shift - slope * 256
        shift = (width * height / 256) * slope + intercept
        modules = importlib.import_module("dinkster_inference.model_sampling")
        advanced = type("ModelSamplingAdvanced", (modules.ModelSamplingFlux, modules.CONST), {})
        patched = advanced(_model_config(model))
        patched.set_parameters(shift=shift)
        return cls.outputs(MODEL=_patch_sampling(model, patched))


class ModelNoiseScale(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_noise_scale",
                "model/patch",
                (
                    Input(
                        "noise_scale",
                        _FLOAT,
                        default=1.0,
                        tooltip=(
                            "Absolute training noise scale. "
                            "For example HiDream-O1 base: 8.0, dev: 7.5."
                        ),
                        widget=NumberWidget(min=0.0, max=64.0, step=0.01),
                    ),
                ),
                display_name="Model Noise Scale",
            ),
            "ModelNoiseScale",
        )

    @classmethod
    def execute(cls, *, model: Any, noise_scale: float) -> Mapping[str, object]:
        result = model.clone()
        original = result.get_model_object("model_sampling")
        patched = type(original)(_model_config(result))
        patched.set_parameters(shift=original.shift, multiplier=original.multiplier)
        patched.set_noise_scale(noise_scale)
        result.add_object_patch("model_sampling", patched)
        return cls.outputs(MODEL=result)


class RescaleCFG(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.rescale_cfg",
                "model/patch",
                (
                    Input(
                        "multiplier",
                        _FLOAT,
                        default=0.7,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    ),
                ),
                display_name="Rescale CFG",
            ),
            "RescaleCFG",
        )

    @classmethod
    def execute(cls, *, model: Any, multiplier: float) -> Mapping[str, object]:
        modules = importlib.import_module("dinkster_inference.model_sampling")
        is_flow = isinstance(model.get_model_object("model_sampling"), modules.CONST)
        torch = importlib.import_module("torch")

        def rescale_cfg(args: dict[str, Any]) -> Any:
            x_orig, scale = args["input"], args["cond_scale"]
            if is_flow:
                cond, uncond = args["cond_denoised"], args["uncond_denoised"]
                cfg = uncond + scale * (cond - uncond)
                dims = tuple(range(1, cond.ndim))
                rescaled = cfg * (
                    cond.std(dim=dims, keepdim=True)
                    / cfg.std(dim=dims, keepdim=True).clamp(min=1e-8)
                )
                return x_orig - (multiplier * rescaled + (1.0 - multiplier) * cfg)
            cond, uncond, sigma = args["cond"], args["uncond"], args["sigma"]
            sigma = sigma.view(sigma.shape[:1] + (1,) * (cond.ndim - 1))
            x = x_orig / (sigma * sigma + 1.0)
            cond = ((x - (x_orig - cond)) * (sigma**2 + 1.0) ** 0.5) / sigma
            uncond = ((x - (x_orig - uncond)) * (sigma**2 + 1.0) ** 0.5) / sigma
            cfg = uncond + scale * (cond - uncond)
            rescaled = cfg * (
                torch.std(cond, dim=(1, 2, 3), keepdim=True)
                / torch.std(cfg, dim=(1, 2, 3), keepdim=True)
            )
            return x_orig - (
                x
                - (multiplier * rescaled + (1.0 - multiplier) * cfg)
                * sigma
                / (sigma * sigma + 1.0) ** 0.5
            )

        result = model.clone()
        result.set_model_sampler_cfg_function(rescale_cfg)
        return cls.outputs(MODEL=result)


class ModelComputeDtype(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampling_schema(
                "dinkster.models.model_compute_dtype",
                "advanced/debug",
                (
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _combo(
                                "dtype",
                                ("default", "fp32", "fp16", "bf16"),
                                "default",
                            ),
                        ),
                    ),
                ),
                search_terms=("model precision", "change dtype"),
                display_name="Model Compute Data Type",
            ),
            "ModelComputeDtype",
        )

    @classmethod
    def execute(cls, *, model: Any, dtype: str) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        result = model.clone()
        result.set_model_compute_dtype(
            {"default": None, "fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
                dtype
            ]
        )
        return cls.outputs(MODEL=result)


class VAEComputeDtype(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        vae_type = TypeExpr.concrete(VAE_TYPE)
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.vae_compute_dtype",
                display_name="VAE Calculation Format",
                category="advanced/debug",
                description=(
                    "Chooses the number format used to encode and decode images with this VAE. "
                    "Creates a copy, leaving other branches unchanged."
                ),
                search_terms=("vae precision", "vae fp32", "vae fp16", "vae bf16"),
                body=(
                    Input("vae", vae_type),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "dtype",
                                _COMBO,
                                label="format",
                                default="default",
                                widget=ComboWidget(("default", "fp32", "fp16", "bf16")),
                                tooltip="Default keeps the input VAE's number format.",
                            ),
                        ),
                    ),
                    Output("VAE", vae_type),
                ),
            ),
            "VAEComputeDtype",
        )

    @classmethod
    def execute(cls, *, vae: Any, dtype: str) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        result = vae.clone()
        compute_dtype = {
            "default": None,
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[dtype]
        if compute_dtype is not None:
            result.vae_dtype = compute_dtype
            result.patcher.set_model_compute_dtype(compute_dtype)
        return cls.outputs(VAE=result)


class ModelAttentionBackend(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.model_attention_backend",
                editor_role="execution.approximation",
                display_name="Model Attention Method",
                category="model/patch",
                description=(
                    "Selects the dense attention implementation for the model. "
                    "When used with Block "
                    "Sparse Attention, this method is used whenever sparse attention "
                    "is inactive or "
                    "unsupported."
                ),
                search_terms=("comfy kitchen", "attention", "pytorch", "kitchen attention"),
                body=(
                    Input("model", _MODEL, tooltip="The model to patch."),
                    Input(
                        "attention",
                        _COMBO,
                        default="pytorch attention",
                        label="attention method",
                        tooltip=(
                            "The dense attention method. "
                            "Comfy Kitchen attention uses quantized INT8 "
                            "attention and is available only on Nvidia and AMD GPUs."
                        ),
                        widget=ComboWidget(("pytorch attention", "comfy kitchen attention")),
                    ),
                    Output(
                        "MODEL",
                        _MODEL,
                        label="model",
                        tooltip="The model with the selected attention method.",
                    ),
                ),
            ),
            "ModelAttentionBackend",
        )

    @classmethod
    def execute(cls, *, model: Any, attention: str) -> Mapping[str, object]:
        method = "comfy_kitchen_int8" if attention == "comfy kitchen attention" else "pytorch"
        return cls.outputs(MODEL=apply_model_preferences(model, attention=method))
