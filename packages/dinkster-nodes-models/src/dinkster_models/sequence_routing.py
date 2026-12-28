"""Explicit Python sequence execution on the sampler's prepared model copies."""

from __future__ import annotations

import importlib
import logging
from typing import Any

from dinkster_api.v1 import initialize_inference_process


def check_sequence_conflict(model: Any) -> None:
    if getattr(model, "model_options", {}).get("dinkster_sequence"):
        raise ValueError(
            "Python sequence execution cannot combine with another attention or GPU split."
        )


def apply_sequence(
    model: Any, strategy: str, *, max_gpus: int | None, attention: str | None
) -> Any:
    check_sequence_conflict(model)
    if strategy not in ("ring", "sequence"):
        raise ValueError(
            "Python sequence execution supports Ulysses and Ring without FP8 transfer."
        )
    if attention not in (None, "comfy_kitchen_int8"):
        raise ValueError("Python sequence attention supports only BF16 and CK INT8.")
    if not getattr(model, "cached_patcher_init", None):
        raise ValueError("Python sequence execution needs a loader that can recreate weights.")
    options = model.model_options["transformer_options"]
    if options.get("optimized_attention_override") is not None:
        raise ValueError(
            "Python sequence execution cannot combine with an attention override or schedule."
        )
    initialize_inference_process()
    wrappers = importlib.import_module("dinkster_inference.patcher_extension").WrappersMP
    if model.get_wrappers(wrappers.PREPARE_SAMPLING, "block_placement"):
        raise ValueError("Python sequence execution cannot combine with block placement.")
    diffusion = model.get_model_object("diffusion_model")
    h3 = importlib.import_module("dinkster_inference.ldm.minimax.model")
    flux = importlib.import_module("dinkster_inference.ldm.flux.model")
    if type(diffusion) is h3.MiniMaxH3Model:
        family = "minimax"
    elif type(diffusion) is flux.Flux and not diffusion.params.global_modulation:
        family = "flux"
    else:
        raise ValueError("Python sequence execution supports only MiniMax H3 AV and Flux.1.")

    management = importlib.import_module("dinkster_inference.model_management")
    devices = management.get_all_torch_devices(exclude_current=False)
    count = len(devices) if max_gpus is None else min(max_gpus, len(devices))
    if count < 2 or model.load_device not in devices:
        from .device_routing import apply_model_preferences

        logging.warning("No sequence peer available; keeping single-device execution.")
        if model.get_additional_models_with_key("multigpu"):
            model = model.clone()
            model.remove_additional_models("multigpu")
        return apply_model_preferences(model, attention=attention)

    try:
        adapter = importlib.import_module(f"dinkster_inference.ldm.{family}.sequence_split")
    except ModuleNotFoundError as error:
        raise ValueError(
            f"Install dinkster-inference with {family} sequence support: {error}"
        ) from error
    ck = attention == "comfy_kitchen_int8"
    if strategy == "ring":
        routed, _ = adapter.split_sequence(model, "ring", kernel="ck_int8" if ck else "bf16")
    else:
        try:
            kitchen = importlib.import_module("dinkster_kitchen")
        except ImportError as error:
            raise ValueError(f"Python Ulysses needs dinkster_kitchen: {error}") from error
        attend = getattr(kitchen, "int8_attention" if ck else "attend_bf16", None)
        if not callable(attend):
            raise ValueError("Python Ulysses needs the selected dinkster_kitchen attention kernel.")
        routed, _ = adapter.split_sequence(model, "ulysses", attend=attend)
    multigpu = importlib.import_module("dinkster_inference.multigpu")
    routed = multigpu.create_multigpu_deepclones(routed, count, reuse_loaded=True)
    peers = routed.get_additional_models_with_key("multigpu")
    prepared = {routed.load_device, *(p.load_device for p in peers if p.is_multigpu_base_clone)}
    if len(prepared) != count:
        raise ValueError(f"Sequence execution expected {count} devices; prepared {len(prepared)}.")
    routed.model_options["dinkster_sequence"] = strategy
    return routed
