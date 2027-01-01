"""Optional placement hints for resident inference values."""

from __future__ import annotations

import importlib
import logging
import os
import sys
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    ComboOption,
    ComboWidget,
    Formula,
    Input,
    NamedList,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.device_routing import apply_native_preferences, device_hints_enabled


def _model_management() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.model_management")


def _device_input(choice_id: str) -> Input:
    return Input(
        "device", _COMBO, default="default", widget=ComboWidget(options=NamedList(choice_id))
    )


def _device_options(*, include_cpu: bool = True) -> tuple[str, ...]:
    # Explicit CPU selection needs no tensor runtime to enumerate its device.
    # An already initialized runtime still owns the process's device policy.
    if (
        os.environ.get("DINKSTER_ACCELERATOR") == "cpu"
        and "dinkster_inference.model_management" not in sys.modules
    ):
        options = ("default", "cpu")
    else:
        options = _model_management().get_gpu_device_options()
    return tuple(option for option in options if include_cpu or option != "cpu")


def device_choices() -> Mapping[str, Any]:
    return {
        "devices.gpu": _device_options,
        "devices.vae": lambda: _device_options(include_cpu=False),
    }


def _force_supported_compute_dtype(patcher: Any, device: object) -> None:
    management = _model_management()
    weight_dtype = patcher.model_dtype()
    cast_dtype = management.unet_manual_cast(weight_dtype, device)
    if cast_dtype is None:
        return
    logging.info(
        "Select Model Device: using %s compute dtype on %s (model weight dtype was %s).",
        cast_dtype,
        device,
        weight_dtype,
    )
    patcher.set_model_compute_dtype(cast_dtype)


def _remember_base_devices(patcher: Any) -> None:
    if not hasattr(patcher.model, "_select_base_load_device"):
        patcher.model._select_base_load_device = patcher.load_device
        patcher.model._select_base_offload_device = patcher.offload_device


def _propagate_base_devices(source: Any, target: Any) -> None:
    if hasattr(source, "_select_base_load_device") and not hasattr(
        target, "_select_base_load_device"
    ):
        target._select_base_load_device = source._select_base_load_device
        target._select_base_offload_device = source._select_base_offload_device


def _retarget_patcher(patcher: Any, load_device: object, offload_device: object) -> Any:
    if patcher.load_device == load_device:
        patcher.offload_device = offload_device
        return patcher
    source = patcher.model
    routed = patcher.deepclone_multigpu(new_load_device=load_device)
    routed.offload_device = offload_device
    _propagate_base_devices(source, routed.model)
    if hasattr(routed, "register_load_device"):
        routed.register_load_device(routed.load_device)
    return routed


def _apply_patcher_device(
    patcher: Any, resolved: object | None, base_offload: object | None = None
) -> Any:
    _remember_base_devices(patcher)
    original_load = patcher.model._select_base_load_device
    original_offload = (
        patcher.model._select_base_offload_device if base_offload is None else base_offload
    )
    if resolved is None:
        return _retarget_patcher(patcher, original_load, original_offload)
    if getattr(resolved, "type", None) == "cpu":
        if patcher.is_dynamic():
            patcher = patcher.clone(disable_dynamic=True)
        patcher.load_device = resolved
        patcher.offload_device = resolved
        return patcher
    return _retarget_patcher(patcher, resolved, original_offload)


def _prune_multigpu_collision(model: Any, primary_device: object) -> None:
    clones = model.get_additional_models_with_key("multigpu")
    filtered = [clone for clone in clones if clone.load_device != primary_device]
    if len(filtered) == len(clones):
        return
    logging.info(
        "Select Model Device: pruning MultiGPU clone on %s that collides with the primary model.",
        primary_device,
    )
    model.set_additional_models("multigpu", filtered)
    if hasattr(model, "match_multigpu_clones"):
        model.match_multigpu_clones()


def apply_model_preferences(
    model: Any,
    *,
    max_gpus: int | None = None,
    attention: str | None = None,
    strategy: str | None = None,
) -> Any:
    if getattr(model, "with_execution_preferences", None) is not None:
        return apply_native_preferences(
            model, max_gpus=max_gpus, attention=attention, strategy=strategy
        )
    if not device_hints_enabled():
        return model
    if strategy == "ring_fp8":
        raise ValueError("Python Ring requires uncompressed transfer. Select BF16 instead of FP8.")
    if strategy in ("ring", "sequence"):
        mode = "ring" if strategy == "ring" else "ulysses"
        if attention is not None:
            raise ValueError(f"Select default attention for Python {mode}.")
        devices = _model_management().get_all_torch_devices()
        limit = len(devices) if max_gpus is None else min(max_gpus, len(devices))
        if limit < 2 or model.load_device not in devices:
            raise ValueError(f"Python {mode} requires a GPU model and at least two enabled GPUs.")
        diffusion = model.get_model_object("diffusion_model")
        h3 = importlib.import_module("dinkster_inference.ldm.minimax.model")
        flux = importlib.import_module("dinkster_inference.ldm.flux.model")
        if isinstance(diffusion, h3.MiniMaxH3Model):
            family = "minimax"
        elif isinstance(diffusion, flux.Flux) and not diffusion.params.global_modulation:
            family = "flux"
        else:
            raise ValueError(f"Python {mode} does not support {type(diffusion).__name__}.")
        try:
            adapter = importlib.import_module(f"dinkster_inference.ldm.{family}.sequence_split")
        except ModuleNotFoundError as error:
            raise RuntimeError(f"Python {mode} needs dinkster-inference >= 0.1.22.") from error
        multigpu = importlib.import_module("dinkster_inference.multigpu")
        model = multigpu.create_multigpu_deepclones(model, limit, reuse_loaded=True)
        if len(model.get_additional_models_with_key("multigpu")) >= limit:
            raise ValueError("Existing GPU copies exceed the limit. Use the original model.")
        partial = None
        if mode == "ring":
            exchange = importlib.import_module("dinkster_inference.ldm.modules.sequence_exchange")
            partial = exchange.flash_part
        return adapter.split_sequence(model, mode, partial=partial)[0]
    if attention is not None:
        initialize_inference_process()
        module = importlib.import_module("dinkster_inference.ldm.modules.attention")
        function = module.get_attention_function(attention, None)
        if function is None:
            logging.warning(
                "Attention method '%s' is unavailable; using PyTorch attention.", attention
            )
            function = module.get_attention_function("pytorch")
        model = model.clone()
        model.set_model_optimized_attention(function)
    if max_gpus is None or strategy not in (None, "auto", "guidance"):
        return model
    if not getattr(model, "cached_patcher_init", None):
        logging.info("Ignoring GPU split: this loader cannot recreate model weights.")
        return model
    initialize_inference_process()
    multigpu = importlib.import_module("dinkster_inference.multigpu")
    return multigpu.create_multigpu_deepclones(model, max_gpus, reuse_loaded=True)


class ExecutionPreferences(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        automatic = ComboOption("auto", "Automatic")
        approximate = Formula("allow_approximate")
        return NodeSchema(
            node_type="dinkster.models.execution_preferences",
            display_name="Execution Preferences",
            category="model",
            description="Suggest how to run this branch. The runner may ignore preferences.",
            search_terms=("multigpu", "attention", "backend"),
            body=(
                Input("model", _MODEL),
                Input(
                    "backend",
                    _COMBO,
                    label="backend",
                    default="auto",
                    widget=ComboWidget(
                        (automatic, ComboOption("rust", "Rust"), ComboOption("python", "Python"))
                    ),
                    tooltip="A loaded model keeps its backend if the runner cannot switch it.",
                ),
                Input(
                    "gpu_count",
                    _COMBO,
                    label="GPU count",
                    default="auto",
                    widget=ComboWidget((automatic, ComboOption("limit", "Limit"))),
                ),
                Input(
                    "max_gpus",
                    _INT,
                    label="up to",
                    default=2,
                    widget=NumberWidget(min=1, step=1),
                    visible=Formula("gpu_count == 'limit'"),
                    tooltip="The runner may use fewer GPUs.",
                ),
                Input(
                    "strategy",
                    _COMBO,
                    label="multi-GPU mode",
                    default="auto",
                    widget=ComboWidget(
                        (
                            automatic,
                            ComboOption("guidance", "Split CFG"),
                            ComboOption("window", "Context windows"),
                            ComboOption("sequence", "Ulysses"),
                            ComboOption("ring", "Ring attention"),
                        )
                    ),
                    tooltip=(
                        "Automatic uses active windows first, then splits positive and negative "
                        "predictions when CFG needs both. Ulysses splits attention heads. "
                        "Ring attention passes keys and values between GPUs. On Python, both "
                        "require at least two GPUs, MiniMax H3 or compatible Flux, and default "
                        "attention. Rust MiniMax requires a full clip without controls."
                    ),
                ),
                Input(
                    "allow_approximate", _BOOLEAN, label="allow approximate methods", default=False
                ),
                Input(
                    "attention",
                    _COMBO,
                    label="attention",
                    default="default",
                    visible=approximate,
                    widget=ComboWidget(
                        (
                            ComboOption("default", "Default"),
                            ComboOption("comfy_kitchen_int8", "CK INT8"),
                        )
                    ),
                ),
                Input(
                    "transfer",
                    _COMBO,
                    label="ring transfer",
                    default="uncompressed",
                    visible=Formula("allow_approximate and strategy == 'ring'"),
                    widget=ComboWidget(
                        (ComboOption("uncompressed", "BF16"), ComboOption("fp8", "FP8"))
                    ),
                    tooltip="FP8 compresses data sent between GPUs and can change the result.",
                ),
                Output("MODEL", _MODEL),
            ),
            occupies=("gpu",),
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        backend: str = "auto",
        gpu_count: str = "auto",
        max_gpus: int = 2,
        strategy: str = "auto",
        allow_approximate: bool = False,
        attention: str = "default",
        transfer: str = "uncompressed",
    ) -> Mapping[str, object]:
        if not device_hints_enabled():
            return cls.outputs(MODEL=model)
        native = hasattr(model, "with_execution_preferences")
        loaded = "rust" if native else "python"
        if backend not in ("auto", loaded):
            logging.info("Keeping the loaded %s model; this runner cannot switch backends.", loaded)
        if strategy == "ring" and allow_approximate and transfer == "fp8":
            strategy = "ring_fp8"
        limit = max_gpus if gpu_count == "limit" else None
        method = attention if allow_approximate and attention == "comfy_kitchen_int8" else None
        return cls.outputs(
            MODEL=apply_model_preferences(
                model, max_gpus=limit, attention=method, strategy=strategy
            )
        )


class MultiGPUWorkUnits(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.multi_gpu_work_units",
                display_name="Multi-GPU CFG Split",
                description="Prefer up to this many GPUs when the worker can split the work.",
                category="advanced/multigpu",
                body=(
                    Input("model", _MODEL),
                    Input(
                        "max_gpus",
                        _INT,
                        default=2,
                        widget=NumberWidget(min=1, step=1),
                    ),
                    Output("MODEL", _MODEL),
                ),
                occupies=("gpu",),
                search_terms=("MultiGPU CFG Split",),
            ),
            "MultiGPU_WorkUnits",
        )

    @classmethod
    def execute(cls, *, model: object, max_gpus: int = 2) -> Mapping[str, object]:
        return cls.outputs(MODEL=apply_model_preferences(model, max_gpus=max_gpus))


class SelectModelDevice(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.select_model_device",
                display_name="Select Model Device",
                category="advanced/multigpu",
                body=(
                    Input("model", _MODEL),
                    _device_input("devices.gpu"),
                    Output("MODEL", _MODEL),
                ),
                occupies=("gpu",),
            ),
            "SelectModelDevice",
        )

    @classmethod
    def execute(cls, *, model: Any, device: str = "default") -> Mapping[str, object]:
        if not device_hints_enabled() or not hasattr(model, "clone"):
            return cls.outputs(MODEL=model)
        routed = model.clone()
        resolved = _model_management().resolve_gpu_device_option(device)
        if resolved is None and device not in (None, "default"):
            logging.info(
                "Select Model Device: requested device %r is not available; "
                "passing through unchanged.",
                device,
            )
            return cls.outputs(MODEL=routed)
        try:
            routed = _apply_patcher_device(routed, resolved)
        except RuntimeError as error:
            logging.warning(
                "Select Model Device: cannot retarget model, passing through unchanged. (%s)", error
            )
            return cls.outputs(MODEL=routed)
        if resolved is not None:
            _force_supported_compute_dtype(routed, resolved)
            _prune_multigpu_collision(routed, routed.load_device)
        return cls.outputs(MODEL=routed)


class SelectCLIPDevice(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.select_clip_device",
                display_name="Select CLIP Device",
                category="advanced/multigpu",
                body=(
                    Input("clip", _CLIP),
                    _device_input("devices.gpu"),
                    Output("CLIP", _CLIP),
                ),
                occupies=("gpu",),
            ),
            "SelectCLIPDevice",
        )

    @classmethod
    def execute(cls, *, clip: Any, device: str = "default") -> Mapping[str, object]:
        if not device_hints_enabled() or not hasattr(clip, "clone"):
            return cls.outputs(CLIP=clip)
        routed = clip.clone()
        resolved = _model_management().resolve_gpu_device_option(device)
        if resolved is None and device not in (None, "default"):
            logging.info(
                "Select CLIP Device: requested device %r is not available; "
                "passing through unchanged.",
                device,
            )
            return cls.outputs(CLIP=routed)
        try:
            routed.patcher = _apply_patcher_device(routed.patcher, resolved)
        except RuntimeError as error:
            logging.warning(
                "Select CLIP Device: cannot retarget CLIP, passing through unchanged. (%s)", error
            )
        return cls.outputs(CLIP=routed)


class SelectVAEDevice(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.select_vae_device",
                display_name="Select VAE Device",
                category="advanced/multigpu",
                body=(
                    Input("vae", _VAE),
                    _device_input("devices.vae"),
                    Output("VAE", _VAE),
                ),
                occupies=("gpu",),
            ),
            "SelectVAEDevice",
        )

    @classmethod
    def execute(cls, *, vae: Any, device: str = "default") -> Mapping[str, object]:
        if not device_hints_enabled() or not hasattr(vae, "clone"):
            return cls.outputs(VAE=vae)
        routed = vae.clone()
        management = _model_management()
        resolved = management.resolve_gpu_device_option(device)
        if resolved is None and device not in (None, "default"):
            logging.info(
                "Select VAE Device: requested device %r is not available; "
                "passing through unchanged.",
                device,
            )
            return cls.outputs(VAE=routed)
        if resolved is not None and getattr(resolved, "type", None) == "cpu":
            logging.info(
                "Select VAE Device: CPU is not a supported choice, passing through unchanged."
            )
            return cls.outputs(VAE=routed)
        try:
            routed.patcher = _apply_patcher_device(
                routed.patcher,
                resolved,
                base_offload=management.vae_offload_device(),
            )
        except RuntimeError as error:
            logging.warning(
                "Select VAE Device: cannot retarget VAE, passing through unchanged. (%s)", error
            )
            return cls.outputs(VAE=routed)
        routed.first_stage_model = routed.patcher.model
        routed.device = routed.patcher.load_device
        return cls.outputs(VAE=routed)
