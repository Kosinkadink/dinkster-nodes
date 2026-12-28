"""Standard sampling nodes for Python and native models."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from importlib.util import find_spec
from typing import Any, cast

from dinkster_api.v1 import (
    BooleanWidget,
    ComboOption,
    ComboWidget,
    Formula,
    Input,
    MappingSource,
    ModelProfile,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    Rule,
    Section,
    ValueTransform,
    materialize_latent,
    prepare_sampling_model,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import NOISE as _NOISE
from dinkster_pack_helpers.declaration_types import SAMPLER as _SAMPLER
from dinkster_pack_helpers.declaration_types import SIGMAS as _SIGMAS
from dinkster_pack_helpers.declarations import integer_input as _integer
from dinkster_pack_helpers.sampling_boundary import sampled_scale, to_public, to_runtime

from .noise import record_noise_seed, seeded_noise
from .progress import sampling_callback
from .sampler_factories import SAMPLER_NAMES, samplers_for
from .sigma_schedulers import SCHEDULER_NAMES

_NATIVE_WORKER = find_spec(f"{__package__}.native_catalog") is not None
_UNIPC = ("uni_pc", "uni_pc_bh2")
_NATIVE_SAMPLERS = ("euler", "heun", "dpmpp_2m", "res_multistep", *_UNIPC)
_NATIVE_MAX_STEPS = 1000
_UNIPC_LIMIT = "UniPC needs an extra scheduler interval. Choose at most 999 steps."

_PROFILES = (
    ModelProfile(
        "Flux",
        "model",
        (("steps", 20), ("cfg", 1.0), ("scheduler", "simple")),
        source_types=("dinkster.models.model_sampling_flux",),
        filenames=("flux1-dev.safetensors", "flux1-dev-fp8.safetensors"),
    ),
    ModelProfile(
        "SD3",
        "model",
        (("steps", 28), ("cfg", 4.5), ("scheduler", "simple")),
        source_types=("dinkster.models.model_sampling_sd3",),
        filenames=("sd3_medium.safetensors", "sd3_medium_incl_clips.safetensors"),
    ),
)


def _combo(name: str, options: tuple[str, ...]) -> Input:
    return Input(
        name,
        _COMBO,
        widget=ComboWidget(tuple(ComboOption(option) for option in options)),
    )


_LEFTOVER = Input(
    "return_with_leftover_noise",
    _BOOLEAN,
    default=False,
    widget=BooleanWidget(label_on="on", label_off="off"),
)
_LEFTOVER_VALUE = MappingSource.from_value(
    _LEFTOVER.id, ValueTransform.enum_rename({"disable": False, "enable": True})
)


def _leftover_migration(node_type: str) -> ReplacementRule:
    return ReplacementRule(
        node_type,
        migration=ReplacementMigration((_LEFTOVER.id,)),
        cases=(ReplacementCase.build(node_type, inputs={_LEFTOVER.id: _LEFTOVER_VALUE}),),
    )


class PrepareSampling(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.sampling.prepare_sampling",
            replacements=(_leftover_migration("dinkster.sampling.prepare_sampling"),),
            display_name="Prepare Sampling",
            category="model/sampling/custom",
            body=(
                Input("model", _MODEL),
                Input(
                    "noise_seed",
                    _INT,
                    default=0,
                    widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF),
                    after_run="fixed",
                    seed=True,
                ),
                _integer("steps", 20, 1, 10_000),
                _combo("sampler_name", SAMPLER_NAMES),
                _combo("scheduler", SCHEDULER_NAMES),
                Input(
                    "denoise", _FLOAT, default=1.0, widget=NumberWidget(min=0.0, max=1.0, step=0.01)
                ),
                _combo("add_noise", ("enable", "disable")),
                _integer("start_at_step", 0, 0, 10_000),
                _integer("end_at_step", 10_000, 0, 10_000),
                _LEFTOVER,
                Output("prepared_model", _MODEL),
                Output("noise", _NOISE),
                Output("sampler", _SAMPLER),
                Output("sigmas", _SIGMAS),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        noise_seed: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        denoise: float,
        add_noise: str,
        start_at_step: int,
        end_at_step: int,
        return_with_leftover_noise: bool,
    ) -> Mapping[str, object]:
        samplers = samplers_for(sampler_name)
        model = prepare_sampling_model(model)
        schedule = samplers.KSampler(
            model,
            steps=steps,
            device=model.load_device,
            sampler=sampler_name,
            scheduler=scheduler,
            denoise=denoise,
            model_options=model.model_options,
        )
        sigmas = schedule.sigmas
        if end_at_step < len(sigmas) - 1:
            sigmas = sigmas[: end_at_step + 1]
            if not return_with_leftover_noise:
                sigmas[-1] = 0
        # A singleton is not a step. CFGGuider skips sampling for an empty schedule.
        sigmas = sigmas[start_at_step:] if start_at_step < len(sigmas) - 1 else sigmas[:0]
        return cls.outputs(
            prepared_model=model,
            noise=seeded_noise(noise_seed, add_noise != "disable"),
            sampler=samplers.sampler_object(sampler_name),
            sigmas=sigmas,
        )


def _sample(
    model: Any,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    positive: Any,
    negative: Any,
    latent_image: object,
    *,
    denoise: float,
    disable_noise: bool,
    start_step: int | None,
    last_step: int | None,
    force_full_denoise: bool,
) -> Mapping[str, object]:
    native = getattr(model, "sample_native", None)
    if native is not None:
        if sampler_name not in _NATIVE_SAMPLERS:
            raise ValueError(f"Native sampling does not support sampler {sampler_name!r}")
        if not 1 <= steps <= _NATIVE_MAX_STEPS:
            raise ValueError(f"Native sampling requires 1 to {_NATIVE_MAX_STEPS} steps")
        if sampler_name in _UNIPC and steps == _NATIVE_MAX_STEPS:
            raise ValueError(_UNIPC_LIMIT)
        if (
            scheduler != "simple"
            or denoise != 1
            or disable_noise
            or start_step is not None
            or last_step is not None
            or force_full_denoise
        ):
            raise ValueError(
                "Native sampling requires a simple schedule and full denoise from noise"
            )
        with sampling_callback() as callback:

            def progress(step: int, total: int) -> None:
                callback(step, None, None, total)

            output = dict(
                native(
                    latent=latent_image,
                    positive=positive,
                    negative=negative,
                    seed=seed,
                    steps=steps,
                    cfg=cfg,
                    sampler=sampler_name,
                    progress=progress,
                )
            )
        record_noise_seed(output, seed, stepped=True)
        return output
    samplers_for(sampler_name)
    source = materialize_latent(latent_image)
    if not isinstance(source, Mapping):
        raise TypeError("latent_image must be a mapping")
    source = cast(Mapping[str, Any], source)
    public_latent = source["samples"]
    latent = to_runtime(public_latent)
    model = prepare_sampling_model(model)
    sampling = importlib.import_module("dinkster_inference.sample")
    latent = sampling.fix_empty_latent_channels(
        model,
        latent,
        source.get("downscale_ratio_spacial"),
        source.get("downscale_ratio_temporal"),
    )
    noise_generator = (
        None
        if disable_noise
        else importlib.import_module("dinkster_inference.sampling_seed").generator(seed)
    )
    noise = (
        sampling.prepare_empty_noise(latent)
        if disable_noise
        else sampling.prepare_noise(
            latent, seed, source.get("batch_index"), generator=noise_generator
        )
    )
    # The callback stores the prediction of every step, so it stays empty when no step ran.
    predictions: dict[str, object] = {}
    with sampling_callback(predictions) as callback:
        result = sampling.sample(
            model,
            noise,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            latent,
            denoise=denoise,
            disable_noise=disable_noise,
            start_step=start_step,
            last_step=last_step,
            force_full_denoise=force_full_denoise,
            noise_mask=to_runtime(source.get("noise_mask")),
            callback=callback,
            disable_pbar=True,
            seed=seed,
            noise_generator=noise_generator,
        )
    output = dict(source)
    sampled_scale(output, model)
    output["samples"] = to_public(result, public_latent)
    record_noise_seed(output, seed, stepped=bool(predictions))
    return output


class KSampler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.k_sampler",
                model_profiles=_PROFILES,
                category="model/sampling",
                description=(
                    "Denoises the latent with positive conditioning. Connect negative "
                    "conditioning to use CFG."
                ),
                search_terms=(
                    "sampler",
                    "sample",
                    "generate",
                    "denoise",
                    "diffuse",
                    "txt2img",
                    "img2img",
                ),
                body=(
                    Input("model", _MODEL),
                    Input(
                        "seed",
                        _INT,
                        default=0,
                        widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF),
                        after_run="fixed",
                        seed=True,
                    ),
                    _integer("steps", 20, 1, _NATIVE_MAX_STEPS if _NATIVE_WORKER else 10_000),
                    Input(
                        "cfg",
                        _FLOAT,
                        default=8.0,
                        widget=NumberWidget(min=0.0, max=100.0, step=0.1, precision=2),
                    ),
                    _combo("sampler_name", _NATIVE_SAMPLERS if _NATIVE_WORKER else SAMPLER_NAMES),
                    _combo("scheduler", ("simple",) if _NATIVE_WORKER else SCHEDULER_NAMES),
                    Input("positive", _CONDITIONING),
                    Input(
                        "negative",
                        _CONDITIONING,
                        required=False,
                        tooltip="Leave empty to sample with positive only and ignore CFG.",
                    ),
                    Input("latent_image", _LATENT),
                    Input(
                        "denoise",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=1.0 if _NATIVE_WORKER else 0.0, max=1.0, step=0.01),
                    ),
                    Output("LATENT", _LATENT, tooltip="The denoised latent."),
                ),
                validate=(
                    Rule(
                        Formula(f"sampler_name in {list(_NATIVE_SAMPLERS)!r}"),
                        "Choose a sampler supported by the native worker.",
                    ),
                    Rule(
                        Formula(f"1 <= steps <= {_NATIVE_MAX_STEPS}"),
                        f"Native sampling requires 1 to {_NATIVE_MAX_STEPS} steps.",
                    ),
                    Rule(
                        Formula(
                            f"sampler_name not in {list(_UNIPC)!r} or steps < {_NATIVE_MAX_STEPS}"
                        ),
                        _UNIPC_LIMIT,
                    ),
                    Rule(
                        Formula("scheduler == 'simple' and denoise == 1"),
                        "Native sampling requires a simple schedule and full denoise from noise.",
                    ),
                )
                if _NATIVE_WORKER
                else (),
                occupies=("gpu",),
                display_name="K Sampler",
            ),
            "KSampler",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive: Any,
        negative: Any = None,
        latent_image: object,
        denoise: float,
    ) -> Mapping[str, object]:
        if negative is None and not hasattr(model, "sample_native"):
            from .cfg_guiders import OptionalCFGGuider
            from .custom_sampling import SamplerCustomAdvanced

            prepared = PrepareSampling.execute(
                model=model,
                noise_seed=seed,
                steps=steps,
                sampler_name=sampler_name,
                scheduler=scheduler,
                denoise=denoise,
                add_noise="enable",
                start_at_step=0,
                end_at_step=steps,
                return_with_leftover_noise=False,
            )
            guider = OptionalCFGGuider.execute(
                model=prepared["prepared_model"], positive=positive, cfg=cfg
            )
            sampled = SamplerCustomAdvanced.execute(
                noise=prepared["noise"],
                guider=guider["GUIDER"],
                sampler=prepared["sampler"],
                sigmas=prepared["sigmas"],
                latent_image=latent_image,
            )
            return cls.outputs(LATENT=sampled["output"])
        return cls.outputs(
            LATENT=_sample(
                model,
                seed,
                steps,
                cfg if negative is not None else 1.0,
                sampler_name,
                scheduler,
                positive,
                negative,
                latent_image,
                denoise=denoise,
                disable_noise=False,
                start_step=None,
                last_step=None,
                force_full_denoise=False,
            )
        )


class KSamplerAdvanced(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sampling.k_sampler_advanced",
            model_profiles=_PROFILES,
            display_name="K Sampler (Advanced)",
            category="model/sampling",
            body=(
                Input("model", _MODEL),
                Input(
                    "noise_seed",
                    _INT,
                    default=0,
                    widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF),
                    after_run="fixed",
                    seed=True,
                ),
                _integer("steps", 20, 1, 10_000),
                Input(
                    "cfg",
                    _FLOAT,
                    default=8.0,
                    widget=NumberWidget(min=0.0, max=100.0, step=0.1, precision=2),
                ),
                _combo("sampler_name", SAMPLER_NAMES),
                _combo("scheduler", SCHEDULER_NAMES),
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input("latent_image", _LATENT),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "add_noise",
                            _COMBO,
                            widget=ComboWidget((ComboOption("enable"), ComboOption("disable"))),
                        ),
                        _integer(
                            "start_at_step",
                            0,
                            0,
                            10_000,
                        ),
                        _integer(
                            "end_at_step",
                            10_000,
                            0,
                            10_000,
                        ),
                        _LEFTOVER,
                    ),
                ),
                Output("LATENT", _LATENT),
            ),
            occupies=("gpu",),
            search_terms=("KSampler (Advanced)", "KSamplerAdvanced"),
        )
        # ComfyUI stores add_noise before the seed, outside the advanced section.
        source = {spec.id: spec for spec in schema.inputs}
        add_noise = source.pop("add_noise")
        model = source.pop("model")
        source[_LEFTOVER.id] = _combo(_LEFTOVER.id, ("disable", "enable"))
        copied = {
            spec.id: MappingSource.copy(spec.id)
            for spec in schema.inputs
            if spec.id != _LEFTOVER.id
        }
        return replace(
            schema,
            replacements=(
                _leftover_migration(schema.node_type),
                ReplacementRule(
                    "KSamplerAdvanced",
                    source_body=(model, add_noise, *source.values(), *schema.outputs),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.input_connected(_LEFTOVER.id),
                            warning=(
                                "Return with leftover noise now requires a Boolean. "
                                "If the connected source is a combo, replace it with a Boolean "
                                "source (enable = true, disable = false)."
                            ),
                            inputs={**copied, _LEFTOVER.id: MappingSource.link(_LEFTOVER.id)},
                            outputs={"LATENT": "LATENT"},
                        ),
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={**copied, _LEFTOVER.id: _LEFTOVER_VALUE},
                            outputs={"LATENT": "LATENT"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        add_noise: str,
        noise_seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive: Any,
        negative: Any,
        latent_image: object,
        start_at_step: int,
        end_at_step: int,
        return_with_leftover_noise: bool,
    ) -> Mapping[str, object]:
        return cls.outputs(
            LATENT=_sample(
                model,
                noise_seed,
                steps,
                cfg,
                sampler_name,
                scheduler,
                positive,
                negative,
                latent_image,
                denoise=1.0,
                disable_noise=add_noise == "disable",
                start_step=start_at_step,
                last_step=end_at_step,
                force_full_denoise=not return_with_leftover_noise,
            )
        )
