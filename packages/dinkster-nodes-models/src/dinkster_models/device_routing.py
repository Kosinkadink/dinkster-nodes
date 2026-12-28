"""Optional placement hints for resident inference values."""

from __future__ import annotations

import importlib
import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import replace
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
    StringWidget,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.declaration_types import VAE as _VAE


def _model_management() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.model_management")


def device_hints_enabled() -> bool:
    return os.environ.get("DINKSTER_DEVICE_HINTS") != "off"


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
    if not device_hints_enabled():
        logging.info("Execution preferences are disabled; keeping this branch unchanged.")
        return model
    prefer = getattr(model, "with_execution_preferences", None)
    if callable(prefer):
        return prefer(max_gpus=max_gpus, attention=attention, strategy=strategy)
    from .sequence_routing import apply_sequence, check_sequence_conflict

    if strategy not in (None, "auto") or attention is not None or max_gpus is not None:
        check_sequence_conflict(model)
    request = strategy or "auto"
    exact = None
    if request.startswith("exact:"):
        _, count, request = request.split(":", 2)
        exact = int(count)
    required = request.startswith("require:")
    request = request.removeprefix("require:")
    if exact == 1 and request == "auto":
        initialize_inference_process()
        patcher = importlib.import_module("dinkster_inference.model_patcher")
        if not isinstance(model, patcher.ModelPatcher) or model.load_device.type == "cpu":
            raise ValueError("Single GPU requires a Python model patcher loaded on a GPU.")
        wrappers = importlib.import_module("dinkster_inference.patcher_extension").WrappersMP
        if model.get_wrappers(wrappers.PREPARE_SAMPLING, "block_placement"):
            raise ValueError("Single GPU cannot combine with block placement.")
        model = model.clone()
        model.remove_additional_models("multigpu")
        for key in ("multigpu_clones", "multigpu_options", "multigpu_thread_pool"):
            model.model_options.pop(key, None)
        max_gpus, strategy = None, None
    if request in ("sequence", "ring", "ring_fp8"):
        return apply_sequence(
            model, request, max_gpus=max_gpus, attention=attention, exact=exact, required=required
        )
    if request == "weights" or request.startswith("weights:"):
        from .weight_routing import apply_weights

        model = apply_weights(model, request, max_gpus=max_gpus, exact=exact, required=required)
        if attention is None:
            return model
        max_gpus, strategy = None, None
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
    if strategy not in (None, "auto", "guidance"):
        logging.info(
            "This model cannot apply strategy %s; keeping its current execution strategy.", strategy
        )
        return model
    if max_gpus is None:
        if strategy == "guidance":
            logging.info(
                "This backend needs a GPU limit to request CFG splitting; "
                "keeping its current execution strategy."
            )
        return model
    if not getattr(model, "cached_patcher_init", None):
        logging.info("Ignoring GPU split: this loader cannot recreate model weights.")
        return model
    initialize_inference_process()
    multigpu = importlib.import_module("dinkster_inference.multigpu")
    return multigpu.create_multigpu_deepclones(model, max_gpus, reuse_loaded=True)


def _strategy_controls(*, encoder: bool, vae: bool = False) -> tuple[Input, ...]:
    explicit = "strategy != 'auto'" if encoder else "strategy != 'single'"
    return (
        Input(
            "policy",
            _COMBO,
            default="prefer",
            visible=Formula(explicit if encoder else "strategy != 'single' and strategy != 'auto'"),
            widget=ComboWidget(
                (ComboOption("prefer", "Prefer"), ComboOption("require", "Require"))
            ),
            tooltip="Prefer allows fallback. Require stops if the strategy cannot run.",
        ),
        Input(
            "gpu_count",
            _COMBO,
            label="GPU count",
            default="auto",
            visible=Formula(explicit),
            widget=ComboWidget(
                (
                    ComboOption("auto", "Automatic"),
                    ComboOption("limit", "Up to"),
                    ComboOption("exact", "Target" if vae else "Exactly"),
                )
            ),
            tooltip=(
                "Target requires the selected count with Require, or uses fewer with Prefer."
                if vae
                else "Exactly fixes the GPU count even if the strategy can fall back."
            ),
        ),
        Input(
            "max_gpus",
            _INT,
            label="GPUs",
            default=2,
            widget=NumberWidget(min=2 if vae else 1, max=8, step=1),
            visible=Formula(f"{explicit} and gpu_count != 'auto'"),
        ),
    )


def _strategy_request(
    value: Any,
    strategy: str,
    policy: str,
    gpu_count: str,
    max_gpus: int,
    *,
    vae: bool = False,
    enforced_by_handler: bool = False,
) -> tuple[int | None, str]:
    """Encode requests; an explicit handler may own strategy/count enforcement."""
    if strategy == "single":
        strategy, policy, gpu_count, max_gpus = "auto", "prefer", "exact", 1
    if policy not in ("prefer", "require"):
        raise ValueError(f"Unknown execution policy: {policy}.")
    if gpu_count not in ("auto", "limit", "exact"):
        raise ValueError(f"Unknown GPU count mode: {gpu_count}.")
    limit = None if gpu_count == "auto" else max_gpus
    minimum = 2 if vae else 1
    if limit is not None and (type(limit) is not int or not minimum <= limit <= 8):
        raise ValueError(f"GPU count must be between {minimum} and 8.")
    required = strategy != "auto" and policy == "require"
    exact = gpu_count == "exact" and (not vae or required)
    if required or exact:
        if not device_hints_enabled():
            raise ValueError("Device hints are disabled. Cannot enforce GPU execution settings.")
        if not enforced_by_handler and not callable(
            getattr(value, "with_execution_preferences", None)
        ):
            raise ValueError("This backend cannot enforce the requested GPU strategy or count.")
    if required:
        strategy = f"require:{strategy}"
    if exact:
        strategy = f"exact:{limit}:{strategy}"
    return limit, strategy


class ExecutionPreferences(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        automatic = ComboOption("auto", "Automatic")
        approximate = Formula("allow_approximate")
        manual = "strategy == 'weights' and gpu_count == 'exact' and placement == 'manual'"
        return NodeSchema(
            node_type="dinkster.models.execution_preferences",
            editor_role="execution.strategy",
            display_name="Execution Preferences",
            category="model",
            description="Choose how the sampler runs this branch and whether it may fall back.",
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
                    "strategy",
                    _COMBO,
                    label="strategy",
                    default="auto",
                    widget=ComboWidget(
                        (
                            automatic,
                            ComboOption("single", "Single GPU"),
                            ComboOption("weights", "Split weights"),
                            ComboOption("guidance", "Split CFG"),
                            ComboOption("window", "Context windows"),
                            ComboOption("sequence", "Ulysses"),
                            ComboOption("ring", "Ring attention"),
                        )
                    ),
                    tooltip=(
                        "Automatic keeps the backend's existing execution strategy. "
                        "Ulysses splits attention heads. "
                        "Ring attention passes keys and values between GPUs. For manual weight "
                        "placement, choose an exact GPU count of two or more."
                    ),
                ),
                *_strategy_controls(encoder=False),
                Input(
                    "placement",
                    _COMBO,
                    default="auto",
                    widget=ComboWidget((automatic, ComboOption("manual", "Manual"))),
                    visible=Formula(
                        "strategy == 'weights' and gpu_count == 'exact' and max_gpus >= 2"
                    ),
                ),
                Input(
                    "first_share",
                    _INT,
                    label="first GPU",
                    default=50,
                    widget=NumberWidget(min=5, max=95, step=5, display="slider", unit="%"),
                    visible=Formula(f"{manual} and max_gpus == 2"),
                    tooltip="The second GPU takes the rest. Shares round to whole blocks.",
                ),
                Input(
                    "shares",
                    _STRING,
                    label="GPU shares",
                    default="50,30,20",
                    widget=StringWidget(multiline=False),
                    visible=Formula(f"{manual} and max_gpus > 2"),
                    tooltip="Enter one positive integer per GPU, separated by commas.",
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
                    tooltip=(
                        "FP8 transfer needs backend support and can change the result. "
                        "Python Ring execution currently refuses FP8 transfer."
                    ),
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
        policy: str = "prefer",
        placement: str = "auto",
        first_share: int = 50,
        shares: str = "50,30,20",
        allow_approximate: bool = False,
        attention: str = "default",
        transfer: str = "uncompressed",
    ) -> Mapping[str, object]:
        if backend not in ("auto", "python", "rust"):
            raise ValueError(f"Unknown execution backend: {backend}.")
        if strategy not in ("auto", "single", "weights", "guidance", "window", "sequence", "ring"):
            raise ValueError(f"Unknown model execution strategy: {strategy}.")
        if strategy == "weights" and placement not in ("auto", "manual"):
            raise ValueError(f"Unknown weight placement: {placement}.")
        if (
            strategy == "weights"
            and gpu_count == "exact"
            and placement == "manual"
            and max_gpus >= 2
        ):
            if max_gpus == 2:
                if type(first_share) is not int or not 5 <= first_share <= 95:
                    raise ValueError("The first GPU share must be between 5 and 95 percent.")
                shares = f"{first_share},{100 - first_share}"
            parts = [part.strip() for part in shares.split(",")]
            if len(parts) != max_gpus or not all(
                part.isascii() and part.isdecimal() and int(part) > 0 for part in parts
            ):
                raise ValueError(
                    f"Enter {max_gpus} positive integer GPU shares separated by commas."
                )
            strategy = "weights:" + ",".join(parts)
        if strategy == "ring" and allow_approximate and transfer == "fp8":
            strategy = "ring_fp8"
        limit, strategy = _strategy_request(
            model,
            strategy,
            policy,
            gpu_count,
            max_gpus,
            enforced_by_handler=strategy in ("single", "sequence", "ring", "ring_fp8", "weights")
            or strategy.startswith("weights:"),
        )
        if not device_hints_enabled():
            logging.info("Execution preferences are disabled; keeping this branch unchanged.")
            return cls.outputs(MODEL=model)
        if backend != "auto":
            logging.info(
                "Backend switching is unavailable; keeping the loaded backend (requested %s).",
                backend,
            )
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
                editor_role="execution.strategy",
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
                editor_role="execution.placement",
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
        if "dinkster_sequence" in getattr(routed, "model_options", {}):
            # Retargeting deep-clones the primary without its prepared peers.
            target = (
                resolved
                if resolved is not None
                else getattr(routed.model, "_select_base_load_device", routed.load_device)
            )
            if target != routed.load_device:
                raise ValueError("Select the model device before sequence execution preferences.")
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
                editor_role="execution.placement",
                display_name="Select CLIP Device",
                category="advanced/multigpu",
                body=(
                    Input("clip", _CLIP),
                    Input(
                        "strategy",
                        _COMBO,
                        default="auto",
                        widget=ComboWidget(
                            (
                                ComboOption("auto", "Automatic"),
                                ComboOption("layer_ranges", "Layer split"),
                                ComboOption("pp", "Pipeline"),
                                ComboOption("tp", "Tensor parallel"),
                            )
                        ),
                        tooltip=(
                            "Layer split places resident layers sequentially across GPUs. "
                            "Pipeline and tensor parallel need encoder adapters; unsupported "
                            "requests explain fallback or refuse."
                        ),
                    ),
                    Input(
                        "device",
                        _COMBO,
                        default="default",
                        widget=ComboWidget(options=NamedList("devices.gpu")),
                        visible=Formula("strategy == 'auto'"),
                    ),
                    *_strategy_controls(encoder=True),
                    Output("CLIP", _CLIP),
                ),
                occupies=("gpu",),
            ),
            "SelectCLIPDevice",
        )

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        device: str = "default",
        strategy: str = "auto",
        policy: str = "prefer",
        gpu_count: str = "auto",
        max_gpus: int = 2,
    ) -> Mapping[str, object]:
        if strategy not in ("auto", "layer_ranges", "pp", "tp"):
            raise ValueError(f"Unknown CLIP execution strategy: {strategy}.")
        if strategy != "auto":
            limit, request = _strategy_request(clip, strategy, policy, gpu_count, max_gpus)
            prefer = getattr(clip, "with_execution_preferences", None)
            if not device_hints_enabled() or not callable(prefer):
                logging.info(
                    "Cannot apply %s on this encoder. Keeping its current device.", strategy
                )
                return cls.outputs(CLIP=clip)
            return cls.outputs(CLIP=prefer(max_gpus=limit, strategy=request))
        if not device_hints_enabled() or not hasattr(clip, "clone"):
            return cls.outputs(CLIP=clip)
        routed: Any = clip.clone()
        prefer = getattr(routed, "with_execution_preferences", None)
        if callable(prefer):
            routed = prefer(max_gpus=None, strategy="auto")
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
            routed.cond_stage_model = routed.patcher.model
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
                editor_role="execution.placement",
                display_name="Select VAE Device",
                category="advanced/multigpu",
                body=(
                    Input("vae", _VAE),
                    Input(
                        "strategy",
                        _COMBO,
                        default="auto",
                        widget=ComboWidget(
                            (
                                ComboOption("auto", "Automatic"),
                                ComboOption("batch", "Batch items"),
                                ComboOption("spatial", "Spatial tiles"),
                                ComboOption("chunks", "Video chunks"),
                            )
                        ),
                        tooltip=(
                            "Batch items split independent images. Spatial tiles support decode "
                            "only: ordinary decode needs decode_tile_batch; other decoders need "
                            "an explicit tiled decode call. This does not turn ordinary decode "
                            "into tiled decode or split temporal video chunks."
                        ),
                    ),
                    replace(_device_input("devices.vae"), visible=Formula("strategy == 'auto'")),
                    *_strategy_controls(encoder=True, vae=True),
                    Output("VAE", _VAE),
                ),
                occupies=("gpu",),
            ),
            "SelectVAEDevice",
        )

    @classmethod
    def execute(
        cls,
        *,
        vae: Any,
        device: str = "default",
        strategy: str = "auto",
        policy: str = "prefer",
        gpu_count: str = "auto",
        max_gpus: int = 2,
    ) -> Mapping[str, object]:
        if strategy not in ("auto", "batch", "spatial", "chunks"):
            raise ValueError(f"Unknown VAE execution strategy: {strategy}.")
        if strategy != "auto":
            limit, request = _strategy_request(vae, strategy, policy, gpu_count, max_gpus, vae=True)
            prefer = getattr(vae, "with_execution_preferences", None)
            if not device_hints_enabled() or not callable(prefer):
                logging.info(
                    "Cannot apply %s on this VAE. Keeping its current placement.", strategy
                )
                return cls.outputs(VAE=vae)
            return cls.outputs(VAE=prefer(max_gpus=limit, strategy=request))
        if not device_hints_enabled() or not hasattr(vae, "clone"):
            return cls.outputs(VAE=vae)
        routed: Any = vae.clone()
        prefer = getattr(routed, "with_execution_preferences", None)
        if callable(prefer):
            routed = prefer(max_gpus=None, strategy="auto")
        management = _model_management()
        resolved = management.resolve_gpu_device_option(device)
        if resolved is None and device not in (None, "default"):
            logging.info(
                "Select VAE Device: requested device %r is not available; "
                "keeping the current device.",
                device,
            )
            return cls.outputs(VAE=routed)
        if resolved is not None and getattr(resolved, "type", None) == "cpu":
            logging.info(
                "Select VAE Device: CPU is not a supported choice; keeping the current device."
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
                "Select VAE Device: cannot retarget VAE; keeping the current device. (%s)", error
            )
            return cls.outputs(VAE=routed)
        routed.first_stage_model = routed.patcher.model
        routed.device = routed.patcher.load_device
        return cls.outputs(VAE=routed)
