"""Apply temporal context windows to native or inference models."""

import importlib
from typing import Any

from dinkster_api.v1 import initialize_inference_process


def apply_context_windows(
    *,
    model: Any,
    context_length: int,
    context_overlap: int,
    context_schedule: str,
    context_stride: int,
    closed_loop: bool,
    fuse_method: str,
    dim: int,
    freenoise: bool,
    cond_retain_index_list: str = "",
    split_conds_to_windows: bool = False,
    latent_retain_index_list: str = "",
    causal_window_fix: bool = True,
    sequential_steps: int = 0,
    sequential_carry: int = 2,
) -> Any:
    native = getattr(model, "with_native_context", None)
    if native is not None:
        if dim != 2 or split_conds_to_windows or cond_retain_index_list or latent_retain_index_list:
            raise ValueError(
                "Native temporal windows require dim 2 without "
                "split conditioning or retained indices"
            )
        return native(
            sequential_steps=sequential_steps,
            sequential_carry=sequential_carry,
            schedule=context_schedule,
            freenoise=freenoise,
            fuse_method=fuse_method,
            context_length=context_length,
            context_overlap=context_overlap,
            context_stride=context_stride,
            closed_loop=closed_loop,
            causal_window_fix=causal_window_fix,
        )
    initialize_inference_process()
    context_windows = importlib.import_module("dinkster_inference.context_windows")
    result = model.clone()
    result.model_options["context_handler"] = context_windows.IndexListContextHandler(
        context_schedule=context_windows.get_matching_context_schedule(context_schedule),
        fuse_method=context_windows.get_matching_fuse_method(fuse_method),
        context_length=context_length,
        context_overlap=context_overlap,
        context_stride=context_stride,
        closed_loop=closed_loop,
        dim=dim,
        freenoise=freenoise,
        cond_retain_index_list=cond_retain_index_list,
        split_conds_to_windows=split_conds_to_windows,
        latent_retain_index_list=latent_retain_index_list,
        causal_window_fix=causal_window_fix,
        sequential_steps=sequential_steps,
        sequential_carry=sequential_carry,
    )
    context_windows.create_prepare_sampling_wrapper(result)
    if freenoise or sequential_steps:
        context_windows.create_sampler_sample_wrapper(result)
    return result
