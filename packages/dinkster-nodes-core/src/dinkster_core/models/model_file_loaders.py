"""Native loaders for bound ComfyUI model assets."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_STRING,
    BooleanWidget,
    ComboOption,
    ComboWidget,
    Formula,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeExpr,
    ValueTransform,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import CLIP_VISION as _CLIP_VISION
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import CONTROL_NET as _CONTROL_NET
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import STYLE_MODEL as _STYLE_MODEL
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.model_file_loaders import (
    asset_input as _asset,
)
from dinkster_pack_helpers.model_file_loaders import (
    asset_path as _path,
)
from dinkster_pack_helpers.model_file_loaders import (
    clip_options as _clip_options,
)
from dinkster_pack_helpers.model_file_loaders import (
    combo_input as _combo,
)
from dinkster_pack_helpers.model_file_loaders import (
    embedding_roots as _embedding_roots,
)
from dinkster_pack_helpers.model_file_loaders import (
    load_checkpoint_components,
)
from dinkster_pack_helpers.operation_logs import loading

from .model_selections import load_native

__all__ = [
    "CheckpointLoaderSimple",
    "ControlNetLoader",
    "DiffControlNetLoader",
    "UNETLoader",
    "CLIPLoader",
    "DualCLIPLoader",
    "CLIPVisionLoader",
    "StyleModelLoader",
]


CLIP_TYPES = (
    "stable_diffusion",
    "stable_cascade",
    "sd3",
    "stable_audio",
    "mochi",
    "ltxv",
    "pixart",
    "cosmos",
    "lumina2",
    "wan",
    "hidream",
    "chroma",
    "ace",
    "omnigen2",
    "qwen_image",
    "hunyuan_image",
    "flux2",
    "ovis",
    "longcat_image",
    "cogvideox",
    "lens",
    "pixeldit",
    "ideogram4",
    "boogu",
    "krea2",
    "joyimage",
    "mage",
    "minimax",
    "yue2",
    "flux3",
    "moss_image",
    "fibo2",
    "pan2",
)


DUAL_CLIP_TYPES = (
    "sdxl",
    "sd3",
    "flux",
    "hunyuan_video",
    "hidream",
    "hunyuan_image",
    "hunyuan_video_15",
    "kandinsky5",
    "kandinsky5_image",
    "ltxv",
    "newbie",
    "ace",
)


_CLIP_DESCRIPTION = (
    "Recipes:\n"
    "sd: clip-l\n"
    "stable cascade: clip-g\n"
    "sd3: t5 xxl / clip-g / clip-l\n"
    "stable audio: t5 base\n"
    "mochi: t5 xxl\n"
    "cogvideox: t5 xxl (226-token padding)\n"
    "cosmos: old t5 xxl\n"
    "lumina2: gemma 2 2B\n"
    "wan: umt5 xxl\n"
    "hidream: llama-3.1 (Recommend) or t5\n"
    "omnigen2: qwen vl 2.5 3B\n"
    "joyimage: qwen3-vl 8B\n"
    "lens: gpt-oss-20b\n"
    "pixeldit: gemma 2 2B elm\n"
    "minimax: MiniMax H3 Qwen3-VL or Music3 Qwen/RVQ\n"
    "flux3: qwen3-vl 4B\n"
    "fibo2: qwen3-vl 4B"
)


_DUAL_CLIP_DESCRIPTION = (
    "Recipes:\n"
    "sdxl: clip-l, clip-g\n"
    "sd3: clip-l, clip-g / clip-l, t5 / clip-g, t5\n"
    "flux: clip-l, t5\n"
    "hidream: at least one of t5 or llama, recommended t5 and llama\n"
    "hunyuan_image: qwen2.5vl 7b and byt5 small\n"
    "newbie: gemma-3-4b-it, jina clip v2"
)


def _clip_type(name: str) -> object:
    sd = importlib.import_module("dinkster_inference.sd")
    return getattr(sd.CLIPType, name.upper(), sd.CLIPType.STABLE_DIFFUSION)


def with_gguf_replacement(
    schema: NodeSchema,
    source_type: str,
    inputs: tuple[str, ...],
    *,
    source_defaults: Mapping[str, object] | None = None,
    input_transforms: Mapping[str, ValueTransform] | None = None,
) -> NodeSchema:
    return replace(
        schema,
        replacements=(
            *schema.replacements,
            ReplacementRule(
                from_type=source_type,
                migration=ReplacementMigration(inputs),
                source_body=(
                    *(
                        replace(
                            spec,
                            default=source_defaults[name],
                            widget=ComboWidget(
                                tuple(ComboOption(value) for value, _ in input_transforms[name].map)
                            )
                            if input_transforms is not None and name in input_transforms
                            else spec.widget,
                        )
                        if source_defaults is not None and name in source_defaults
                        else spec
                        for name in inputs
                        for spec in schema.inputs
                        if spec.id == name
                    ),
                    *schema.outputs,
                ),
                cases=(
                    ReplacementCase.build(
                        schema.node_type,
                        inputs={
                            name: MappingSource.from_value(name, input_transforms[name])
                            if input_transforms is not None and name in input_transforms
                            else MappingSource.copy(name)
                            for name in inputs
                        },
                        outputs={spec.id: spec.id for spec in schema.outputs},
                    ),
                ),
            ),
        ),
    )


class CheckpointLoaderSimple(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.checkpoint_loader_simple",
                display_name="Load Checkpoint",
                category="model/loaders",
                description=(
                    "Loads a diffusion model checkpoint, "
                    "diffusion models are used to denoise latents."
                ),
                search_terms=(
                    "load model",
                    "checkpoint",
                    "model loader",
                    "load checkpoint",
                    "ckpt",
                    "model",
                ),
                body=(
                    _asset(
                        "ckpt_name",
                        "model/checkpoint",
                        label="ckpt",
                        doc="The name of the checkpoint (model) to load.",
                    ),
                    Output("MODEL", _MODEL, tooltip="The model used for denoising latents."),
                    Output("CLIP", _CLIP, tooltip="The CLIP model used for encoding text prompts."),
                    Output(
                        "VAE",
                        _VAE,
                        tooltip=(
                            "The VAE model used for encoding and decoding images "
                            "to and from latent space."
                        ),
                    ),
                ),
                occupies=("gpu",),
            ),
            "CheckpointLoaderSimple",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "CheckpointLoaderKJ",
                    source_body=(
                        _combo("ckpt_name", (), ""),
                        _combo(
                            "weight_dtype",
                            (
                                "default",
                                "fp8_e4m3fn",
                                "fp8_e4m3fn_fast",
                                "fp8_e5m2",
                                "fp16",
                                "bf16",
                                "fp32",
                            ),
                            "default",
                        ),
                        _combo("compute_dtype", ("default", "fp16", "bf16", "fp32"), "default"),
                        Input(
                            "patch_cublaslinear",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                        ),
                        _combo(
                            "sage_attention",
                            (
                                "disabled",
                                "auto",
                                "sageattn_qk_int8_pv_fp16_cuda",
                                "sageattn_qk_int8_pv_fp16_triton",
                                "sageattn_qk_int8_pv_fp8_cuda",
                                "sageattn_qk_int8_pv_fp8_cuda++",
                                "sageattn3",
                                "sageattn3_per_block_mean",
                            ),
                            "disabled",
                        ),
                        Input(
                            "enable_fp16_accumulation",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                        ),
                        *schema.outputs,
                    ),
                    migration=ReplacementMigration(
                        (
                            "ckpt_name",
                            "weight_dtype",
                            "compute_dtype",
                            "patch_cublaslinear",
                            "sage_attention",
                            "enable_fp16_accumulation",
                        )
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"ckpt_name": MappingSource.copy("ckpt_name")},
                            outputs={"MODEL": "MODEL", "CLIP": "CLIP", "VAE": "VAE"},
                            warning="The checkpoint uses the default load precision and attention.",
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, ckpt_name: object) -> Mapping[str, object]:
        path = _path(ckpt_name, "ckpt_name")
        initialize_inference_process()
        model, clip, vae, *_ = load_checkpoint_components(
            path, embedding_directory=_embedding_roots()
        )
        return cls.outputs(MODEL=model, CLIP=clip, VAE=vae)


class ControlNetLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.control_net_loader",
                display_name="Load ControlNet Model",
                category="model/loaders",
                body=(
                    _asset("control_net_name", "model/controlnet", label="ControlNet"),
                    Output("CONTROL_NET", _CONTROL_NET),
                ),
                search_terms=(
                    "controlnet",
                    "control net",
                    "cn",
                    "load controlnet",
                    "controlnet loader",
                ),
                occupies=("gpu",),
            ),
            "ControlNetLoader",
        )

    @classmethod
    def execute(cls, *, control_net_name: object) -> Mapping[str, object]:
        path = _path(control_net_name, "control_net_name")
        initialize_inference_process()
        controlnet = importlib.import_module("dinkster_inference.controlnet").load_controlnet(path)
        if controlnet is None:
            raise RuntimeError(
                "controlnet file is invalid and does not contain a valid controlnet model"
            )
        return cls.outputs(CONTROL_NET=controlnet)


class DiffControlNetLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.diff_control_net_loader",
                display_name="Load ControlNet Model (Difference)",
                category="model/loaders",
                body=(
                    Input("model", _MODEL),
                    _asset("control_net_name", "model/controlnet", label="ControlNet"),
                    Output("CONTROL_NET", _CONTROL_NET),
                ),
                occupies=("gpu",),
                search_terms=("Load ControlNet Model (diff)",),
            ),
            "DiffControlNetLoader",
        )

    @classmethod
    def execute(cls, *, model: object, control_net_name: object) -> Mapping[str, object]:
        path = _path(control_net_name, "control_net_name")
        initialize_inference_process()
        controlnet = importlib.import_module("dinkster_inference.controlnet").load_controlnet(
            path, model
        )
        return cls.outputs(CONTROL_NET=controlnet)


class UNETLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.unet_loader",
                display_name="Load Diffusion Model",
                category="model/loaders",
                body=(
                    _asset("unet_name", "model/diffusion", label="model"),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _combo(
                                "weight_dtype",
                                ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"),
                                "default",
                            ),
                            Input(
                                "dequant_dtype",
                                _COMBO,
                                default="automatic",
                                label="GGUF decode precision",
                                widget=ComboWidget(
                                    tuple(
                                        ComboOption(
                                            value,
                                            label="same as model" if value == "target" else None,
                                        )
                                        for value in (
                                            "automatic",
                                            "float16",
                                            "float32",
                                            "bfloat16",
                                            "target",
                                        )
                                    )
                                ),
                                visible=Formula(
                                    "known(filename(unet_name)) and "
                                    'endswith(lower(filename(unet_name)), ".gguf")'
                                ),
                            ),
                            Input(
                                "patch_dtype",
                                _COMBO,
                                default="automatic",
                                label="GGUF patch precision",
                                widget=ComboWidget(
                                    tuple(
                                        ComboOption(
                                            value,
                                            label="same as model" if value == "target" else None,
                                        )
                                        for value in (
                                            "automatic",
                                            "float32",
                                            "float16",
                                            "bfloat16",
                                            "target",
                                        )
                                    )
                                ),
                                visible=Formula(
                                    "known(filename(unet_name)) and "
                                    'endswith(lower(filename(unet_name)), ".gguf")'
                                ),
                            ),
                            Input(
                                "patch_on_device",
                                TypeExpr.concrete(CORE_BOOLEAN),
                                default=False,
                                label="Keep GGUF patches on device",
                                tooltip=(
                                    "On: keep prepared patches on the GPU to avoid repeated "
                                    "transfers. Off: save GPU memory by loading them as needed."
                                ),
                                visible=Formula(
                                    "known(filename(unet_name)) and "
                                    'endswith(lower(filename(unet_name)), ".gguf")'
                                ),
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                    Output("MODEL", _MODEL),
                ),
                occupies=("gpu",),
            ),
            "UNETLoader",
        )
        schema = with_gguf_replacement(schema, "UnetLoaderGGUF", ("unet_name",))
        schema = with_gguf_replacement(
            schema,
            "UnetLoaderGGUFAdvanced",
            ("unet_name", "dequant_dtype", "patch_dtype", "patch_on_device"),
            source_defaults={"dequant_dtype": "default", "patch_dtype": "default"},
            input_transforms={
                name: ValueTransform.enum_rename(
                    {
                        "default": default,
                        "target": "target",
                        "automatic": "automatic",
                        "float32": "float32",
                        "float16": "float16",
                        "bfloat16": "bfloat16",
                    }
                )
                for name, default in (("dequant_dtype", "float16"), ("patch_dtype", "float32"))
            },
        )
        weight_choices = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")
        supported_weight = ReplacementPredicate.all_of(
            ReplacementPredicate.not_(ReplacementPredicate.input_connected("weight_dtype")),
            ReplacementPredicate.any_of(
                *(
                    ReplacementPredicate.value_equals("weight_dtype", value)
                    for value in weight_choices
                )
            ),
        )
        extra_file = ReplacementPredicate.any_of(
            ReplacementPredicate.input_connected("extra_state_dict"),
            ReplacementPredicate.all_of(
                ReplacementPredicate.value_present("extra_state_dict"),
                ReplacementPredicate.not_(
                    ReplacementPredicate.value_equals("extra_state_dict", None)
                ),
            ),
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "DiffusionModelLoaderKJ",
                    source_body=(
                        _combo("model_name", (), ""),
                        _combo(
                            "weight_dtype", (*weight_choices, "fp16", "bf16", "fp32"), "default"
                        ),
                        _combo("compute_dtype", ("default", "fp16", "bf16", "fp32"), "default"),
                        Input("patch_cublaslinear", TypeExpr.concrete(CORE_BOOLEAN), default=False),
                        _combo(
                            "sage_attention",
                            (
                                "disabled",
                                "auto",
                                "sageattn_qk_int8_pv_fp16_cuda",
                                "sageattn_qk_int8_pv_fp16_triton",
                                "sageattn_qk_int8_pv_fp8_cuda",
                                "sageattn_qk_int8_pv_fp8_cuda++",
                                "sageattn3",
                                "sageattn3_per_block_mean",
                            ),
                            "disabled",
                        ),
                        Input(
                            "enable_fp16_accumulation",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                        ),
                        Input(
                            "extra_state_dict",
                            TypeExpr.concrete(CORE_STRING),
                            required=False,
                            default=None,
                            pin_first=True,
                        ),
                        Output("MODEL", _MODEL),
                    ),
                    migration=ReplacementMigration(
                        (
                            "model_name",
                            "weight_dtype",
                            "compute_dtype",
                            "patch_cublaslinear",
                            "sage_attention",
                            "enable_fp16_accumulation",
                        )
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                supported_weight
                                if preserve_weight
                                else ReplacementPredicate.not_(supported_weight),
                                extra_file if has_extra else ReplacementPredicate.not_(extra_file),
                            )
                            if preserve_weight or has_extra
                            else None,
                            inputs={
                                "unet_name": MappingSource.copy("model_name"),
                                "weight_dtype": MappingSource.from_value(
                                    "weight_dtype",
                                    ValueTransform.enum_rename(
                                        {value: value for value in weight_choices}
                                    ),
                                )
                                if preserve_weight
                                else MappingSource.constant("default"),
                            },
                            outputs={"MODEL": "MODEL"},
                            warning=(
                                (
                                    "The weight precision is replaced by the default. "
                                    if not preserve_weight
                                    else ""
                                )
                                + "Compute precision and attention choices are not preserved."
                                + (" An additional model file is not loaded." if has_extra else "")
                            ),
                        )
                        for preserve_weight in (True, False)
                        for has_extra in (True, False)
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        unet_name: object,
        weight_dtype: str,
        dequant_dtype: str = "automatic",
        patch_dtype: str = "automatic",
        patch_on_device: bool = False,
    ) -> Mapping[str, object]:
        path = _path(unet_name, "unet_name")
        with loading("diffusion model"):
            if weight_dtype == "default":
                native = load_native("diffusion", unet_name)
                if native is not None:
                    return cls.outputs(MODEL=native)
            initialize_inference_process()
            torch = importlib.import_module("torch")
            sd = importlib.import_module("dinkster_inference.sd")
            options: dict[str, object] = {}
            if weight_dtype == "fp8_e4m3fn":
                options["dtype"] = torch.float8_e4m3fn
            elif weight_dtype == "fp8_e4m3fn_fast":
                options.update(dtype=torch.float8_e4m3fn, fp8_optimizations=True)
            elif weight_dtype == "fp8_e5m2":
                options["dtype"] = torch.float8_e5m2
            for name, value in (("dequant_dtype", dequant_dtype), ("patch_dtype", patch_dtype)):
                if value == "automatic":
                    continue
                if value not in ("default", "target", "float32", "float16", "bfloat16"):
                    raise ValueError(f"Unknown GGUF {name}: {value}")
                options[f"gguf_{name}"] = (
                    value if value in ("default", "target") else getattr(torch, value)
                )
            if patch_on_device:
                options["gguf_patch_on_device"] = True
            model = sd.load_diffusion_model(path, model_options=options)
        return cls.outputs(MODEL=model)


class CLIPLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.clip_loader",
                display_name="Load CLIP",
                category="model/loaders",
                description=_CLIP_DESCRIPTION,
                body=(
                    _asset("clip_name", "model/text-encoder", label="CLIP"),
                    _combo("type", CLIP_TYPES, "stable_diffusion"),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "device",
                                _COMBO,
                                required=False,
                                default="default",
                                widget=ComboWidget((ComboOption("default"), ComboOption("cpu"))),
                            ),
                        ),
                    ),
                    Output("CLIP", _CLIP),
                ),
                occupies=("gpu",),
            ),
            "CLIPLoader",
        )
        return with_gguf_replacement(schema, "CLIPLoaderGGUF", ("clip_name", "type"))

    @classmethod
    def execute(
        cls, *, clip_name: object, type: str, device: str = "default"
    ) -> Mapping[str, object]:
        path = _path(clip_name, "clip_name")
        with loading("text encoder"):
            if device == "default":
                native = load_native(f"text-encoder/{type}", clip_name)
                if native is not None:
                    return cls.outputs(CLIP=native)
            initialize_inference_process()
            sd = importlib.import_module("dinkster_inference.sd")
            clip = sd.load_clip(
                ckpt_paths=[path],
                embedding_directory=_embedding_roots(),
                clip_type=_clip_type(type),
                model_options=_clip_options(device),
            )
        return cls.outputs(CLIP=clip)


class DualCLIPLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.dual_clip_loader",
                display_name="Load CLIP (Dual)",
                category="model/loaders",
                description=_DUAL_CLIP_DESCRIPTION,
                body=(
                    _asset("clip_name1", "model/text-encoder", label="CLIP 1"),
                    _asset("clip_name2", "model/text-encoder", label="CLIP 2"),
                    _combo("type", DUAL_CLIP_TYPES, "sdxl"),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "device",
                                _COMBO,
                                required=False,
                                default="default",
                                widget=ComboWidget((ComboOption("default"), ComboOption("cpu"))),
                            ),
                        ),
                    ),
                    Output("CLIP", _CLIP),
                ),
                occupies=("gpu",),
            ),
            "DualCLIPLoader",
        )
        return with_gguf_replacement(
            schema, "DualCLIPLoaderGGUF", ("clip_name1", "clip_name2", "type")
        )

    @classmethod
    def execute(
        cls, *, clip_name1: object, clip_name2: object, type: str, device: str = "default"
    ) -> Mapping[str, object]:
        paths = [_path(clip_name1, "clip_name1"), _path(clip_name2, "clip_name2")]
        with loading("text encoders"):
            initialize_inference_process()
            sd = importlib.import_module("dinkster_inference.sd")
            clip = sd.load_clip(
                ckpt_paths=paths,
                embedding_directory=_embedding_roots(),
                clip_type=_clip_type(type),
                model_options=_clip_options(device),
            )
        return cls.outputs(CLIP=clip)


class CLIPVisionLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.clip_vision_loader",
                display_name="Load CLIP Vision",
                category="model/loaders",
                body=(
                    _asset("clip_name", "model/clip-vision", label="CLIP"),
                    Output("CLIP_VISION", _CLIP_VISION),
                ),
                occupies=("gpu",),
            ),
            "CLIPVisionLoader",
        )

    @classmethod
    def execute(cls, *, clip_name: object) -> Mapping[str, object]:
        path = _path(clip_name, "clip_name")
        initialize_inference_process()
        clip_vision = importlib.import_module("dinkster_inference.clip_vision").load(path)
        if clip_vision is None:
            raise RuntimeError(
                "clip vision file is invalid and does not contain a valid vision model"
            )
        return cls.outputs(CLIP_VISION=clip_vision)


class StyleModelLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.style_model_loader",
                display_name="Load Style Model",
                category="model/loaders",
                body=(
                    _asset("style_model_name", "model/style", label="style"),
                    Output("STYLE_MODEL", _STYLE_MODEL),
                ),
                occupies=("gpu",),
            ),
            "StyleModelLoader",
        )

    @classmethod
    def execute(cls, *, style_model_name: object) -> Mapping[str, object]:
        path = _path(style_model_name, "style_model_name")
        initialize_inference_process()
        style_model = importlib.import_module("dinkster_inference.sd").load_style_model(path)
        return cls.outputs(STYLE_MODEL=style_model)
