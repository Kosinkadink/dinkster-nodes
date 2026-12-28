"""Explicit Python sequence execution on the sampler's prepared model copies."""

from __future__ import annotations

import importlib
import logging
from typing import Any

from dinkster_api.v1 import initialize_inference_process


def check_sequence_conflict(model: Any) -> None:
    if "dinkster_sequence" in getattr(model, "model_options", {}):
        raise ValueError(
            "Python sequence execution cannot combine with another attention or GPU split."
        )


def apply_sequence(
    model: Any,
    strategy: str,
    *,
    max_gpus: int | None,
    attention: str | None,
    exact: int | None,
    required: bool,
) -> Any:
    def unavailable(reason: str) -> Any:
        if required or exact is not None:
            raise ValueError(f"Python sequence execution cannot enforce this request: {reason}")
        logging.warning(
            "Python sequence execution unavailable (%s); keeping existing execution.", reason
        )
        return model

    if strategy not in ("ring", "sequence"):
        raise ValueError(
            "Python sequence execution supports Ulysses and Ring without FP8 transfer."
        )
    if attention not in (None, "comfy_kitchen_int8"):
        raise ValueError("Python sequence attention supports only BF16 and CK INT8.")
    options = getattr(model, "model_options", {}).get("transformer_options", {})
    if options.get("optimized_attention_override") is not None:
        raise ValueError(
            "Python sequence execution cannot combine with an attention override or schedule."
        )
    if not getattr(model, "cached_patcher_init", None):
        return unavailable("the loader cannot recreate weights")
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
    if exact is not None and len(devices) < exact:
        raise ValueError(
            f"Sequence execution requested exactly {exact} GPUs; only {len(devices)} are available."
        )
    limit = exact if exact is not None else max_gpus
    count = len(devices) if limit is None else min(limit, len(devices))
    if count < 2 or model.load_device not in devices:
        return unavailable("a primary device and a peer are required")

    module = f"dinkster_inference.ldm.{family}.sequence_split"
    try:
        adapter = importlib.import_module(module)
        kitchen = importlib.import_module("dinkster_kitchen")
    except ModuleNotFoundError as error:
        if error.name not in (module, "dinkster_kitchen"):
            raise
        return unavailable(f"missing {error.name}")
    ck = attention == "comfy_kitchen_int8"
    if strategy == "ring":
        kernel = "ck_int8" if ck else "bf16"
        for name in (f"ring_partial_{kernel}", "ring_update"):
            if not callable(getattr(kitchen, name, None)):
                return unavailable(f"missing dinkster_kitchen.{name}")
        routed, _ = adapter.split_sequence(model, "ring", kernel=kernel)
    else:
        name = "int8_attention" if ck else "attend_bf16"
        attend = getattr(kitchen, name, None)
        if not callable(attend):
            return unavailable(f"missing dinkster_kitchen.{name}")
        routed, _ = adapter.split_sequence(model, "ulysses", attend=attend)
    multigpu = importlib.import_module("dinkster_inference.multigpu")
    routed = multigpu.create_multigpu_deepclones(routed, count, reuse_loaded=True)
    peers = routed.get_additional_models_with_key("multigpu")
    prepared = [routed.load_device, *(p.load_device for p in peers)]
    if (
        len(prepared) != count
        or len(set(prepared)) != count
        or any(device not in devices for device in prepared)
        or any(not p.is_multigpu_base_clone for p in peers)
    ):
        raise ValueError(f"Sequence execution expected {count} devices; prepared {prepared}.")
    routed.model_options["dinkster_sequence"] = strategy
    return routed
