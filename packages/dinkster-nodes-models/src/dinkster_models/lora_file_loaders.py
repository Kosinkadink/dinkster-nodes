"""LoRA file loaders backed by governed assets."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import PureWindowsPath
from typing import Any, Protocol, cast

from dinkster_api.v1 import (
    ABSENT,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_STRING,
    CURVE_TYPE,
    AssetRef,
    AssetWidget,
    ComboWidget,
    Curve,
    CurveWidget,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    LocalAssetRef,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    Record,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeExpr,
    default_pool,
    initialize_inference_process,
    needed_outputs,
    obtain_resident,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import ASSET as _ASSET
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL

from .hook_scheduling import retain_hook_weights

_MODEL_TOOLTIP = "The diffusion model the LoRA will be applied to."


_CLIP_TOOLTIP = "The CLIP model the LoRA will be applied to."


_LORA_TOOLTIP = "The name of the LoRA."


_STRENGTH_TOOLTIP = "How strongly to modify the {}. This value can be negative."


_STACK_STRENGTH_TOOLTIP = "How strongly to apply this LoRA. 0 = off, negative inverts the effect."


class _Storage(Protocol):
    def data_ptr(self) -> int: ...

    def nbytes(self) -> int: ...


class _Device(Protocol):
    type: str


class _Tensor(Protocol):
    device: _Device

    def untyped_storage(self) -> _Storage: ...


def _strength(name: str, *, doc: str = "") -> Input:
    return Input(
        name,
        _FLOAT,
        default=1.0,
        widget=NumberWidget(min=-100.0, max=100.0, step=0.01),
        tooltip=doc,
    )


def _asset_input(*, doc: str = _LORA_TOOLTIP) -> Input:
    return Input(
        "lora_name", _ASSET, label="LoRA", widget=AssetWidget(kind="model/lora"), tooltip=doc
    )


def _ram_bytes(value: Any) -> int:
    candidate: object = value
    if isinstance(value, tuple):
        candidate = cast("object", value[0])
    if not isinstance(candidate, Mapping):
        return 0
    weights = cast("Mapping[str, _Tensor]", candidate)
    storages: dict[int, int] = {}
    for tensor in weights.values():
        if tensor.device.type == "cpu":
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def _load_weights(lora_name: object, *, bypass: bool) -> Any:
    if not isinstance(lora_name, (AssetRef, LocalAssetRef)):
        raise TypeError("lora_name must be an AssetRef or LocalAssetRef")
    # Asset authority must be checked even when the resident entry already exists.
    path = str(lora_name.local_path())
    initialize_inference_process()
    identity = (
        ("verified", lora_name.digest)
        if isinstance(lora_name, AssetRef)
        else ("local", lora_name.binding)
    )
    key = json.dumps(
        {"purpose": "bypass-lora-weights" if bypass else "lora-weights", "asset": identity},
        separators=(",", ":"),
    )
    utils = importlib.import_module("dinkster_inference.utils")
    weights = obtain_resident(
        key,
        lambda: utils.load_torch_file(path, safe_load=True, return_metadata=not bypass),
        ram_bytes=_ram_bytes,
    )
    default_pool().label(weights, f"LoRA: {PureWindowsPath(lora_name.name).name}")
    return weights


def _apply_lora(
    model: Any,
    clip: Any,
    lora_name: object,
    strength_model: float,
    strength_clip: float,
    *,
    bypass: bool,
) -> tuple[Any, Any]:
    if strength_model == 0 and strength_clip == 0:
        return model, clip
    native = getattr(model, "with_native_lora", None)
    if native is not None:
        if bypass or strength_clip != 0:
            raise ValueError("Native LoRAs require static model-only loading")
        if not isinstance(lora_name, (AssetRef, LocalAssetRef)):
            raise TypeError("lora_name must be an AssetRef or LocalAssetRef")
        return native(lora_name, strength_model), clip
    loaded = _load_weights(lora_name, bypass=bypass)
    sd = importlib.import_module("dinkster_inference.sd")
    if bypass:
        return sd.load_bypass_lora_for_models(model, clip, loaded, strength_model, strength_clip)
    weights, metadata = loaded
    return sd.load_lora_for_models(
        model, clip, weights, strength_model, strength_clip, lora_metadata=metadata
    )


def _loader_schema(node_type: str, *, bypass: bool, model_only: bool) -> NodeSchema:
    if model_only:
        return NodeSchema(
            node_type=node_type,
            display_name="Load LoRA (Bypass, Model Only)" if bypass else "Load LoRA",
            category="model/loaders",
            description=(
                "Chain MODEL outputs to apply LoRAs in order. Supported adapters run during "
                "the forward pass without changing base weights. Weight and bias patches "
                "still apply directly."
                if bypass
                else "This LoRAs loader is used to modify the diffusion model, altering the way in "
                "which latents are denoised such as applying styles. Multiple LoRA nodes can be "
                "linked together."
            ),
            search_terms=()
            if bypass
            else ("lora", "load lora", "apply lora", "lora loader", "lora model"),
            body=(
                Input("model", _MODEL),
                _asset_input(doc=""),
                _strength("strength_model"),
                Output("MODEL", _MODEL),
            ),
            occupies=("gpu",),
        )
    return NodeSchema(
        node_type=node_type,
        display_name="Load LoRA (Bypass)" if bypass else "Load LoRA (Model and CLIP)",
        category="model/loaders",
        description=(
            "Chain MODEL and CLIP outputs to apply LoRAs in order with separate strengths. "
            "Supported adapters run during the forward pass without changing base weights. "
            "Weight and bias patches still apply directly."
            if bypass
            else "This LoRA loader is used to modify both diffusion and CLIP models, "
            "altering the way in which latents are denoised such as applying styles. "
            "Multiple LoRA nodes can be linked together."
        ),
        search_terms=()
        if bypass
        else ("lora", "load lora", "apply lora", "lora loader", "lora model"),
        body=(
            Input("model", _MODEL, tooltip=_MODEL_TOOLTIP),
            Input("clip", _CLIP, tooltip=_CLIP_TOOLTIP),
            _asset_input(),
            _strength("strength_model", doc=_STRENGTH_TOOLTIP.format("diffusion model")),
            _strength("strength_clip", doc=_STRENGTH_TOOLTIP.format("CLIP model")),
            Output("MODEL", _MODEL, tooltip="The modified diffusion model."),
            Output("CLIP", _CLIP, tooltip="The modified CLIP model."),
        ),
        occupies=("gpu",),
    )


class ApplyLora(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.models.apply_lora",
            display_name="Apply LoRA",
            category="model/loaders",
            description=(
                "Apply LoRAs in order to a model, a text encoder, or both. The model schedule "
                "multiplies model strength during denoising. CLIP strength stays constant."
            ),
            search_terms=("lora stack", "scheduled lora"),
            body=(
                Input("model", _MODEL, required=False),
                Output("MODEL", _MODEL, optional=True),
                Input("clip", _CLIP, required=False),
                Output("CLIP", _CLIP, optional=True),
                Group(
                    "loras",
                    keys=Numbered("", start=1),
                    grows="button",
                    reorderable=True,
                    label="LoRAs",
                    add_label="Add LoRA",
                    open_name=False,
                    min_members=1,
                    member=(
                        _asset_input(),
                        replace(_strength("strength_model"), label="Model strength"),
                        replace(_strength("strength_clip"), label="CLIP strength"),
                        Section(
                            "schedule",
                            label="Model schedule",
                            collapsed=True,
                            rows=(
                                Input(
                                    "curve",
                                    TypeExpr.concrete(CURVE_TYPE),
                                    label="Multiplier",
                                    default={
                                        "points": [
                                            {"position": 0.0, "value": 1.0},
                                            {"position": 1.0, "value": 1.0},
                                        ],
                                        "interpolation": "step",
                                    },
                                    widget=CurveWidget(interpolations=("step",)),
                                    tooltip="Hold each multiplier until the next denoising point.",
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            occupies=("gpu",),
        )

    @classmethod
    def execute(
        cls, *, loras: Members[Record], model: Any = None, clip: Any = None
    ) -> Mapping[str, object]:
        if model is None and clip is None:
            raise ValueError("Connect a model or CLIP to Apply LoRA.")
        requested = needed_outputs()
        if requested is not None:
            for name, target in (("MODEL", model), ("CLIP", clip)):
                if target is None and name in requested:
                    raise ValueError(f"Connect {name} to use its Apply LoRA output.")
        group: Any = None
        owners: list[Any] = []
        original_clip = clip
        for row in loras:
            model_gain = cast(float, row["strength_model"]) if model is not None else 0.0
            clip_gain = cast(float, row["strength_clip"]) if clip is not None else 0.0
            points: tuple[tuple[float, float], ...] = ()
            if model_gain:
                curve = cast(Curve, row["curve"])
                if curve.interpolation != "step":
                    raise ValueError("Model schedules require a step curve.")
                points = curve.points or ((0.0, 1.0),)
                if any(not 0 <= start <= 1 for start, _ in points):
                    raise ValueError("Model schedule positions must be between 0 and 1.")
                if len({start for start, _ in points}) != len(points):
                    raise ValueError("Model schedule positions must be unique.")
                if not any(value for _, value in points):
                    model_gain = 0.0
            if not model_gain and not clip_gain:
                continue
            if model_gain and group is None:
                # Older patchers accept attachments even when the sampler ignores them.
                initialize_inference_process()
                guider = importlib.import_module("dinkster_inference.samplers").CFGGuider
                if not getattr(guider, "supports_model_hooks", False):
                    raise RuntimeError(
                        "Apply LoRA requires a dinkster-inference sampler with model_hooks support."
                    )
            strength_curve: Any = None
            # A schedule of ones is the model strength alone and needs no curve.
            if model_gain and any(value != 1 for _, value in points):
                try:
                    strength_curve = importlib.import_module(
                        "dinkster_inference.strength_curve"
                    ).StrengthCurve
                except ModuleNotFoundError as error:
                    if error.name != "dinkster_inference.strength_curve":
                        raise
                    raise RuntimeError(
                        "Apply LoRA model schedules require dinkster-inference with "
                        "strength_curve support. Update dinkster-inference, or set every "
                        "multiplier of the model schedule to 1."
                    ) from None
            loaded = _load_weights(row["lora_name"], bypass=False)
            weights, metadata = loaded
            lora = importlib.import_module("dinkster_inference.lora")
            weights = importlib.import_module("dinkster_inference.lora_convert").convert_lora(
                weights
            )
            if model is not None and model_gain:
                hooks = importlib.import_module("dinkster_inference.hooks")
                keys = lora.model_lora_keys_unet(model.model, {})
                patches = lora.load_lora(weights, keys, log_missing=False)
                targets = model.model.state_dict().keys()
                if not any(
                    (key[0] if isinstance(key, tuple) else key) in targets for key in patches
                ):
                    raise ValueError(f"LoRA {row.key} has no matching model weights.")
                hook = hooks.WeightHook(strength_model=model_gain, strength_clip=0.0)
                hook.weights = patches
                hook.need_weight_init = False
                if strength_curve is not None:
                    # Read at each model call's sigma, so a sampler that returns to a higher
                    # sigma gets that sigma's multiplier again.
                    hook.hook_keyframe = strength_curve(points)
                if group is None:
                    inherited = model.get_attachment("model_hooks")
                    group = inherited.clone() if inherited else hooks.HookGroup()
                    retain_hook_weights(group, inherited)
                    owners.extend(group._dinkster_resident_refs)
                group.add(hook)
                owners.append(loaded)
            if clip is not None and clip_gain:
                keys = lora.model_lora_keys_clip(clip.cond_stage_model, {})
                patches = lora.load_lora(weights, keys, log_missing=False)
                if clip is original_clip:
                    clip = clip.clone()
                if not clip.add_patches(patches, clip_gain):
                    raise ValueError(f"LoRA {row.key} has no matching CLIP weights.")
                if metadata:
                    clip.patcher.set_attachments("lora_metadata", metadata)
        if model is not None and group is not None:
            # CFGGuider prepends this stack to each role's own hooks at sampling time.
            group._dinkster_resident_refs = tuple(owners)
            model = model.clone()
            model.set_attachments("model_hooks", group)
        return cls.outputs(
            MODEL=ABSENT if model is None else model, CLIP=ABSENT if clip is None else clip
        )


class LoraLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _loader_schema("dinkster.models.lora_loader", bypass=False, model_only=False),
            "LoraLoader",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        clip: Any,
        lora_name: object,
        strength_model: float,
        strength_clip: float,
    ) -> Mapping[str, object]:
        model, clip = _apply_lora(
            model, clip, lora_name, strength_model, strength_clip, bypass=False
        )
        return cls.outputs(MODEL=model, CLIP=clip)


class LoraLoaderModelOnly(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _loader_schema("dinkster.models.lora_loader_model_only", bypass=False, model_only=True),
            "LoraLoaderModelOnly",
        )

    @classmethod
    def execute(
        cls, *, model: Any, lora_name: object, strength_model: float
    ) -> Mapping[str, object]:
        model, _ = _apply_lora(model, None, lora_name, strength_model, 0.0, bypass=False)
        return cls.outputs(MODEL=model)


class LoraLoaderBypass(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _loader_schema("dinkster.models.lora_loader_bypass", bypass=True, model_only=False),
            "LoraLoaderBypass",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        clip: Any,
        lora_name: object,
        strength_model: float,
        strength_clip: float,
    ) -> Mapping[str, object]:
        model, clip = _apply_lora(
            model, clip, lora_name, strength_model, strength_clip, bypass=True
        )
        return cls.outputs(MODEL=model, CLIP=clip)


class LoraLoaderBypassModelOnly(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _loader_schema(
                "dinkster.models.lora_loader_bypass_model_only", bypass=True, model_only=True
            ),
            "LoraLoaderBypassModelOnly",
        )

    @classmethod
    def execute(
        cls, *, model: Any, lora_name: object, strength_model: float
    ) -> Mapping[str, object]:
        model, _ = _apply_lora(model, None, lora_name, strength_model, 0.0, bypass=True)
        return cls.outputs(MODEL=model)


def _stack_family(doc: str) -> Group:
    return Group(
        "loras",
        member=(
            Input(
                "lora_name",
                _ASSET,
                label="LoRA",
                widget=AssetWidget(kind="model/lora"),
                tooltip="The name of the LoRA file to apply.",
            ),
            _strength("strength", doc=_STACK_STRENGTH_TOOLTIP),
            Input(
                "enabled",
                TypeExpr.concrete(CORE_BOOLEAN),
                default=True,
                tooltip="Turn off to skip this LoRA without changing its file or strength.",
            ),
        ),
        min_members=1,
        max_members=20,
        tooltip=doc,
        label="LoRA",
        keys=Numbered("", start=0),
    )


def _row_strength(row: Record) -> float:
    strength = row["strength"]
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise TypeError("LoRA strength must be a number")
    return float(strength)


class LoadLoraModel(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.load_lora_model",
                display_name="Load LoRA (Model)",
                category="model/loaders",
                description=(
                    "Apply a stack of LoRAs to a diffusion model. "
                    "Add one row per LoRA; each row picks "
                    "a LoRA file and its strength."
                ),
                search_terms=("lora", "load lora", "apply lora", "lora model", "lora stack"),
                body=(
                    Input(
                        "model", _MODEL, tooltip="The diffusion model the LoRAs will be applied to."
                    ),
                    _stack_family("Each row applies one LoRA to the model."),
                    Output("MODEL", _MODEL, tooltip="The modified diffusion model."),
                ),
                occupies=("gpu",),
            ),
            "LoadLoraModel",
        )
        rules: list[ReplacementRule] = []
        for source in ("DiTBlockLoraLoader", "LTX2LoraLoaderAdvanced"):
            layer_names = (
                ("video", "video_to_audio", "audio", "audio_to_video", "other")
                if source == "LTX2LoraLoaderAdvanced"
                else ()
            )
            filename = Input(
                "lora_name", TypeExpr.concrete(CORE_COMBO), default="", widget=ComboWidget(())
            )
            model = Input("model", _MODEL)
            strength = _strength("strength_model")
            path = Input(
                "opt_lora_path",
                TypeExpr.concrete(CORE_STRING),
                required=False,
                default=None,
                pin_first=True,
            )
            blocks = Input("blocks", TypeExpr.variable("blocks"), required=False, pin_first=True)
            layers = tuple(
                Input(name, _FLOAT, default=1.0, widget=NumberWidget(min=0.0, max=1.0))
                for name in layer_names
            )
            has_path = ReplacementPredicate.any_of(
                ReplacementPredicate.input_connected("opt_lora_path"),
                ReplacementPredicate.all_of(
                    ReplacementPredicate.value_present("opt_lora_path"),
                    ReplacementPredicate.not_(
                        ReplacementPredicate.value_equals("opt_lora_path", None)
                    ),
                    ReplacementPredicate.not_(
                        ReplacementPredicate.value_equals("opt_lora_path", "")
                    ),
                ),
            )
            has_weights = ReplacementPredicate.any_of(
                ReplacementPredicate.input_connected("blocks"),
                *(
                    ReplacementPredicate.any_of(
                        ReplacementPredicate.input_connected(name),
                        ReplacementPredicate.not_(ReplacementPredicate.value_equals(name, 1.0)),
                    )
                    for name in layer_names
                ),
            )
            rules.append(
                ReplacementRule(
                    source,
                    source_body=(
                        *(
                            (filename, model, strength)
                            if layer_names
                            else (model, strength, filename)
                        ),
                        path,
                        blocks,
                        *layers,
                        Output("model", _MODEL),
                        Output("rank", TypeExpr.concrete(CORE_STRING)),
                        *(
                            (Output("loaded_keys_info", TypeExpr.concrete(CORE_STRING)),)
                            if layer_names
                            else ()
                        ),
                    ),
                    migration=ReplacementMigration(
                        ("lora_name", "strength_model", *layer_names)
                        if layer_names
                        else ("strength_model", "lora_name")
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                has_path if drop_path else ReplacementPredicate.not_(has_path),
                                has_weights
                                if drop_weights
                                else ReplacementPredicate.not_(has_weights),
                            )
                            if not (drop_path and drop_weights)
                            else None,
                            inputs={"model": MappingSource.copy("model")},
                            input_families={
                                "loras": InputFamilyMapping.from_members(
                                    InputFamilyMember.build(
                                        "0",
                                        inputs={
                                            "lora_name": MappingSource.copy("lora_name"),
                                            "strength": MappingSource.copy("strength_model"),
                                            "enabled": MappingSource.constant(True),
                                        },
                                    )
                                )
                            },
                            outputs={"MODEL": "model"},
                            discard_inputs=("opt_lora_path", "blocks", *layer_names),
                            warning_inputs=(
                                *(("opt_lora_path",) if drop_path else ()),
                                *(("blocks", *layer_names) if drop_weights else ()),
                            ),
                            warning=" ".join(
                                text
                                for text in (
                                    "The LoRA file path is not preserved; "
                                    "choose a granted LoRA file."
                                    if drop_path
                                    else "",
                                    "Per-block and layer strengths are not preserved."
                                    if drop_weights and layer_names
                                    else "Per-block strengths are not preserved."
                                    if drop_weights
                                    else "",
                                )
                                if text
                            ),
                        )
                        for drop_path, drop_weights in (
                            (False, False),
                            (False, True),
                            (True, False),
                            (True, True),
                        )
                    ),
                )
            )
        return replace(schema, replacements=(*schema.replacements, *rules))

    @classmethod
    def execute(cls, *, model: Any, loras: Members[Record]) -> Mapping[str, object]:
        for row in loras:
            lora_name = row.get("lora_name")
            strength = _row_strength(row)
            if not lora_name or not row["enabled"] or strength == 0:
                continue
            model, _ = _apply_lora(model, None, lora_name, strength, 0.0, bypass=False)
        return cls.outputs(MODEL=model)


class LoadLoraTextEncoder(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.load_lora_text_encoder",
                display_name="Load LoRA (Text Encoder)",
                category="model/loaders",
                description=(
                    "Apply a stack of LoRAs to a CLIP text encoder. Add one row per LoRA; "
                    "each row picks "
                    "a LoRA file and its strength."
                ),
                search_terms=("lora", "load lora", "apply lora", "clip lora", "lora stack"),
                body=(
                    Input(
                        "clip", _CLIP, tooltip="The CLIP text encoder the LoRAs will be applied to."
                    ),
                    _stack_family("Each row applies one LoRA to the text encoder."),
                    Output("CLIP", _CLIP, tooltip="The modified CLIP text encoder."),
                ),
                occupies=("gpu",),
            ),
            "LoadLoraTextEncoder",
        )

    @classmethod
    def execute(cls, *, clip: Any, loras: Members[Record]) -> Mapping[str, object]:
        for row in loras:
            lora_name = row.get("lora_name")
            strength = _row_strength(row)
            if not lora_name or not row["enabled"] or strength == 0:
                continue
            _, clip = _apply_lora(None, clip, lora_name, 0.0, strength, bypass=False)
        return cls.outputs(CLIP=clip)
