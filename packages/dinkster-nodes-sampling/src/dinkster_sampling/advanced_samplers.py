"""Native ComfyUI advanced sampler nodes backed by dinkster_inference."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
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
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import SAMPLER as _SAMPLER

_SAMPLER_CATEGORY = "model/sampling/samplers"


_UPSCALE_METHODS = ("bislerp", "nearest-exact", "bilinear", "area", "bicubic")


def _runtime_samplers() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.samplers")


def _step_noise_sampler(model: Any, seed: int | None) -> Any:
    """Return the noise draws of one sampling call, from a stream of its own.

    A seeded serial run keeps the values it had when these draws came from torch's
    global streams, which preparing the initial noise used to seed: a non-CPU stream
    started at the seed, and the CPU stream had produced the initial noise first.
    When the initial noise is not that first CPU draw, its position in the stream is
    unknown and the CPU stream gets a seed offset of its own. Without a seed the draws
    come from torch's global stream.

    That is CPU sampling with noise taken by batch index. Every draw of such a call then
    differs from the value the global stream gave. The initial noise is not drawn here
    and is the same in every case, and so is the step before the first draw.

    The first CPU draw is made in float32 and kept in the latent's dtype before sampling
    makes it float32 again, so it is recognized in each precision a latent can have kept
    it in.
    """
    torch = importlib.import_module("torch")
    generator = None

    def sample(x: Any) -> Any:
        nonlocal generator
        if generator is None and seed is not None:
            generator = torch.Generator(device=x.device).manual_seed(seed)
            if x.device.type == "cpu":
                noise = getattr(model, "noise", None)
                recognized = False
                if noise is not None:
                    first = torch.randn(
                        noise.size(), dtype=torch.float32, layout=noise.layout, generator=generator
                    )
                    recognized = any(
                        torch.equal(noise, first.to(kept).to(noise.dtype))
                        for kept in (torch.float32, torch.float16, torch.bfloat16)
                    )
                if not recognized:
                    generator = torch.Generator().manual_seed((seed + 2) % (1 << 64))
        return torch.randn(
            x.size(), dtype=x.dtype, layout=x.layout, device=x.device, generator=generator
        )

    return sample


def sample_lcm_upscale(
    model: Any,
    x: Any,
    sigmas: Any,
    extra_args: dict[str, Any] | None = None,
    callback: Any = None,
    disable: bool | None = None,
    total_upscale: float = 2.0,
    upscale_method: str = "bislerp",
    upscale_steps: int | None = None,
) -> Any:
    """Run the pinned LCM sampler while applying its ComfyUI scale schedule."""
    initialize_inference_process()
    numpy = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    common_upscale = importlib.import_module("dinkster_inference.utils").common_upscale
    trange = importlib.import_module("tqdm.auto").trange
    extra_args = {} if extra_args is None else extra_args

    with torch.no_grad():
        if upscale_steps is None:
            upscale_steps = max(len(sigmas) // 2 + 1, 2)
        else:
            upscale_steps += 1
            upscale_steps = min(upscale_steps, len(sigmas) + 1)
        upscales = numpy.linspace(1.0, total_upscale, upscale_steps)[1:]

        original_shape = x.size()
        s_in = x.new_ones([x.shape[0]])
        step_noise = _step_noise_sampler(model, extra_args.get("seed"))
        for index in trange(len(sigmas) - 1, disable=disable):
            denoised = model(x, sigmas[index] * s_in, **extra_args)
            if callback is not None:
                callback(
                    {
                        "x": x,
                        "i": index,
                        "sigma": sigmas[index],
                        "sigma_hat": sigmas[index],
                        "denoised": denoised,
                    }
                )
            x = denoised
            if index < len(upscales):
                x = common_upscale(
                    x,
                    round(original_shape[-1] * upscales[index]),
                    round(original_shape[-2] * upscales[index]),
                    upscale_method,
                    "disabled",
                )
            if sigmas[index + 1] > 0:
                x += sigmas[index + 1] * step_noise(x)
    return x


def sample_euler_cfg_pp_alternative(
    model: Any,
    x: Any,
    sigmas: Any,
    extra_args: dict[str, Any] | None = None,
    callback: Any = None,
    disable: bool | None = None,
) -> Any:
    """Run the alternative ComfyUI Euler CFG++ callback composition."""
    initialize_inference_process()
    to_d = importlib.import_module("dinkster_inference.k_diffusion.sampling").to_d
    set_post_cfg = importlib.import_module(
        "dinkster_inference.model_patcher"
    ).set_model_options_post_cfg_function
    torch = importlib.import_module("torch")
    trange = importlib.import_module("tqdm.auto").trange
    extra_args = {} if extra_args is None else extra_args

    with torch.no_grad():
        uncond_denoised = [0]

        def post_cfg_function(args: Mapping[str, Any]) -> Any:
            uncond_denoised[0] = args["uncond_denoised"]
            return args["denoised"]

        model_options = extra_args.get("model_options", {}).copy()
        extra_args["model_options"] = set_post_cfg(
            model_options, post_cfg_function, disable_cfg1_optimization=True
        )
        s_in = x.new_ones([x.shape[0]])
        for index in trange(len(sigmas) - 1, disable=disable):
            sigma_hat = sigmas[index]
            denoised = model(x, sigma_hat * s_in, **extra_args)
            derivative = to_d(x - denoised + uncond_denoised[0], sigmas[index], denoised)
            if callback is not None:
                callback(
                    {
                        "x": x,
                        "i": index,
                        "sigma": sigmas[index],
                        "sigma_hat": sigma_hat,
                        "denoised": denoised,
                    }
                )
            x = x + derivative * (sigmas[index + 1] - sigma_hat)
    return x


def _sampler_schema(
    node_type: str,
    inputs: tuple[Input | Section, ...],
    *,
    category: str = _SAMPLER_CATEGORY,
    display_name: str = "",
    description: str = "",
    search_terms: tuple[str, ...] = (),
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        description=description,
        body=(
            *inputs,
            Output("SAMPLER", _SAMPLER),
        ),
        search_terms=search_terms,
    )


class SamplerLCMUpscale(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampler_schema(
                "dinkster.sampling.sampler_lcm_upscale",
                (
                    Input(
                        "upscale_method",
                        _COMBO,
                        default="bislerp",
                        widget=ComboWidget(options=_UPSCALE_METHODS),
                    ),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "scale_ratio",
                                _FLOAT,
                                default=1.0,
                                widget=NumberWidget(min=0.1, max=20.0, step=0.01),
                            ),
                            Input(
                                "scale_steps",
                                _INT,
                                default=-1,
                                widget=NumberWidget(min=-1, max=1000, step=1),
                            ),
                        ),
                    ),
                ),
                display_name="Sampler LCM Upscale",
            ),
            "SamplerLCMUpscale",
        )

    @classmethod
    def execute(
        cls, *, scale_ratio: float, scale_steps: int, upscale_method: str
    ) -> Mapping[str, object]:
        steps = None if scale_steps < 0 else scale_steps
        sampler = _runtime_samplers().KSAMPLER(
            sample_lcm_upscale,
            extra_options={
                "total_upscale": scale_ratio,
                "upscale_steps": steps,
                "upscale_method": upscale_method,
            },
        )
        return cls.outputs(SAMPLER=sampler)


class SamplerLCM(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampler_schema(
                "dinkster.sampling.sampler_lcm",
                (
                    Input(
                        "s_noise",
                        _FLOAT,
                        default=1.0,
                        tooltip="Per-step noise multiplier at the first step (1.0 = match "
                        "training).",
                        widget=NumberWidget(min=0.0, max=64.0, step=0.01),
                    ),
                    Input(
                        "s_noise_end",
                        _FLOAT,
                        default=1.0,
                        tooltip=(
                            "Per-step noise multiplier at the last step. "
                            "Set equal to s_noise for a "
                            "constant schedule."
                        ),
                        widget=NumberWidget(min=0.0, max=64.0, step=0.01),
                    ),
                    Input(
                        "noise_clip_std",
                        _FLOAT,
                        default=0.0,
                        tooltip="Clamp per-step noise to +/- N*std. 0 disables.",
                        widget=NumberWidget(min=0.0, max=10.0, step=0.01),
                    ),
                ),
                description=(
                    "LCM sampler with tunable per-step noise. s_noise is a multiplier on the "
                    "model's training noise scale"
                ),
                display_name="Sampler LCM",
            ),
            "SamplerLCM",
        )

    @classmethod
    def execute(
        cls, *, s_noise: float, s_noise_end: float, noise_clip_std: float
    ) -> Mapping[str, object]:
        return cls.outputs(
            SAMPLER=_runtime_samplers().ksampler(
                "lcm",
                {
                    "s_noise": float(s_noise),
                    "s_noise_end": float(s_noise_end),
                    "noise_clip_std": float(noise_clip_std),
                },
            )
        )


class SamplerEulerCFGpp(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _sampler_schema(
                "dinkster.sampling.sampler_euler_cf_gpp",
                (
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "version",
                                _COMBO,
                                default="regular",
                                widget=ComboWidget(options=("regular", "alternative")),
                            ),
                        ),
                    ),
                ),
                category="experimental",
                display_name="Sampler Euler CFG++",
                search_terms=("SamplerEulerCFG++",),
            ),
            "SamplerEulerCFGpp",
        )

    @classmethod
    def execute(cls, *, version: str) -> Mapping[str, object]:
        samplers = _runtime_samplers()
        sampler = (
            samplers.KSAMPLER(sample_euler_cfg_pp_alternative)
            if version == "alternative"
            else samplers.ksampler("euler_cfg_pp")
        )
        return cls.outputs(SAMPLER=sampler)
