"""Save native model and encoder weights through the public mount writer."""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO

from dinkster_api.v1 import (
    CLIP_TYPE,
    MODEL_TYPE,
    MOUNT_TYPE,
    VAE_TYPE,
    AssetError,
    AssetWriter,
    Editor,
    Input,
    MappingSource,
    MountSnapshotWriter,
    MountWidget,
    Node,
    NodeSchema,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    SaveTargetWidget,
    TypeExpr,
    attach_saved_artifact,
    current_export_snapshot,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import STRING as _STRING

_MOUNT = Input(
    "mount",
    TypeExpr.concrete(MOUNT_TYPE),
    required=False,
    default=None,
    widget=MountWidget(),
)


def _export_metadata() -> dict[str, str]:
    if importlib.import_module("dinkster_inference.cli_args").args.disable_metadata:
        return {}
    submitted = current_export_snapshot()
    metadata = {
        "prompt": json.dumps(dict(submitted.prompt))
        if submitted is not None and submitted.prompt is not None
        else ""
    }
    if submitted is not None and submitted.extra_pnginfo is not None:
        metadata.update({key: json.dumps(value) for key, value in submitted.extra_pnginfo.items()})
    return metadata


def _save_tensors(
    tensors: Mapping[str, Any], metadata: dict[str, str], prefix: str, mount: str | None
) -> None:
    snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
    if not snapshot:
        raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
    writer = AssetWriter(MountSnapshotWriter(snapshot))
    utils = importlib.import_module("dinkster_inference.utils")
    with tempfile.TemporaryDirectory(prefix="dinkster-model-save-") as directory:
        path = Path(directory) / "weights.safetensors"
        utils.save_torch_file(tensors, str(path), metadata={**metadata, **_export_metadata()})
        with path.open("rb") as source:
            ref = writer.save_stream(
                writer.output_target(prefix, mount=mount),
                source,
                suffix="_.safetensors",
                limit=path.stat().st_size,
            )
            attach_saved_artifact(ref.to_wire())


def _save_checkpoint(model: Any, clip: Any, vae: Any, prefix: str, mount: str | None) -> None:
    initialize_inference_process()
    snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
    if not snapshot:
        raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
    writer = AssetWriter(MountSnapshotWriter(snapshot))
    model_base = importlib.import_module("dinkster_inference.model_base")
    model_sampling = importlib.import_module("dinkster_inference.model_sampling")
    sd = importlib.import_module("dinkster_inference.sd")
    torch = importlib.import_module("torch")
    metadata: dict[str, str] = {}
    for model_class, architecture in (
        (model_base.SDXL_instructpix2pix, "stable-diffusion-xl-v1-edit"),
        (model_base.SDXL, "stable-diffusion-xl-v1-base"),
        (model_base.SDXLRefiner, "stable-diffusion-xl-v1-refiner"),
        (model_base.SVD_img2vid, "stable-video-diffusion-img2vid-v1"),
        (model_base.SD3, "stable-diffusion-v3-medium"),
    ):
        if isinstance(model.model, model_class):
            metadata["modelspec.architecture"] = architecture
            metadata["modelspec.sai_model_spec"] = "1.0.0"
            metadata["modelspec.implementation"] = "sgm"
            break
    extra_keys: dict[str, Any] = {}
    sampling = model.get_model_object("model_sampling")
    if isinstance(sampling, model_sampling.ModelSamplingContinuousEDM) and isinstance(
        sampling, model_sampling.V_PREDICTION
    ):
        extra_keys["edm_vpred.sigma_max"] = torch.tensor(sampling.sigma_max).float()
        extra_keys["edm_vpred.sigma_min"] = torch.tensor(sampling.sigma_min).float()
    if model.model.model_type == model_base.ModelType.EPS:
        metadata["modelspec.predict_key"] = "epsilon"
    elif model.model.model_type == model_base.ModelType.V_PREDICTION:
        metadata["modelspec.predict_key"] = "v"
        extra_keys["v_pred"] = torch.tensor([])
        if getattr(sampling, "zsnr", False):
            extra_keys["ztsnr"] = torch.tensor([])
    with (
        tempfile.TemporaryDirectory(prefix="dinkster-checkpoint-save-") as directory,
        ExitStack() as streams,
    ):
        path = Path(directory) / "checkpoint.safetensors"

        def encode(stem: str, counter: int) -> BinaryIO:
            if "modelspec.architecture" in metadata:
                metadata["modelspec.title"] = f"{stem} {counter}"
            metadata.update(_export_metadata())
            sd.save_checkpoint(
                str(path), model, clip, vae, metadata=metadata, extra_keys=extra_keys
            )
            return streams.enter_context(path.open("rb"))

        ref = writer.save_encoded(
            writer.output_target(prefix, mount=mount),
            encode,
            suffix="_.safetensors",
            limit=sys.maxsize,
        )
        attach_saved_artifact(ref.to_wire())


class CheckpointSave(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.checkpoint_save",
                display_name="Save Checkpoint",
                category="model/merging",
                body=(
                    Input("model", TypeExpr.concrete(MODEL_TYPE)),
                    Output("model", TypeExpr.concrete(MODEL_TYPE)),
                    Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                    Output("clip", TypeExpr.concrete(CLIP_TYPE)),
                    Input("vae", TypeExpr.concrete(VAE_TYPE)),
                    Output("vae", TypeExpr.concrete(VAE_TYPE)),
                    Row(
                        rows=(
                            Input("filename_prefix", _STRING, default="checkpoints/ComfyUI"),
                            _MOUNT,
                        )
                    ),
                    Editor(
                        "target",
                        SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                    ),
                ),
                output_node=True,
                idempotent=False,
                search_terms=("save model", "export checkpoint", "merge save"),
            ),
            "CheckpointSave",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        clip: Any,
        vae: Any,
        filename_prefix: str = "checkpoints/ComfyUI",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        _save_checkpoint(model, clip, vae, filename_prefix, mount)
        return cls.outputs(model=model, clip=clip, vae=vae)


class ModelSave(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.model_save",
                category="model/merging",
                body=(
                    Input("model", TypeExpr.concrete(MODEL_TYPE)),
                    Output("model", TypeExpr.concrete(MODEL_TYPE)),
                    Row(
                        rows=(
                            Input("filename_prefix", _STRING, default="diffusion_models/ComfyUI"),
                            _MOUNT,
                        )
                    ),
                    Editor(
                        "target",
                        SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                    ),
                ),
                output_node=True,
                idempotent=False,
                search_terms=("export model", "checkpoint save"),
                display_name="Model Save",
            ),
            "ModelSave",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "ModelSaveKJ",
                    migration=ReplacementMigration(("filename_prefix", "model_key_prefix")),
                    source_body=(
                        Input("model", TypeExpr.concrete(MODEL_TYPE)),
                        Input("filename_prefix", _STRING, default="diffusion_models/ComfyUI"),
                        Input("model_key_prefix", _STRING, default="model.diffusion_model."),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=when,
                            inputs={
                                "model": MappingSource.copy("model"),
                                "filename_prefix": MappingSource.copy("filename_prefix"),
                            },
                            outputs={},
                            warning=warning,
                        )
                        for when, warning in (
                            (
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected("model_key_prefix")
                                    ),
                                    ReplacementPredicate.value_equals(
                                        "model_key_prefix", "model.diffusion_model."
                                    ),
                                ),
                                "",
                            ),
                            (
                                None,
                                "The saved model uses the standard weight names instead of the "
                                "chosen prefix.",
                            ),
                        )
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        filename_prefix: str = "diffusion_models/ComfyUI",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        _save_checkpoint(model, None, None, filename_prefix, mount)
        return cls.outputs(model=model)


class CLIPSave(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.clip_save",
                category="model/merging",
                body=(
                    Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                    Output("clip", TypeExpr.concrete(CLIP_TYPE)),
                    Row(
                        rows=(
                            Input("filename_prefix", _STRING, default="clip/ComfyUI"),
                            _MOUNT,
                        )
                    ),
                    Editor(
                        "target",
                        SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                    ),
                ),
                output_node=True,
                idempotent=False,
                display_name="CLIP Save",
            ),
            "CLIPSave",
        )

    @classmethod
    def execute(
        cls, *, clip: Any, filename_prefix: str = "clip/ComfyUI", mount: str | None = None
    ) -> Mapping[str, object]:
        initialize_inference_process()
        utils = importlib.import_module("dinkster_inference.utils")
        clip.load_model()
        state = clip.state_dict_for_saving()
        for prefix in (
            "clip_l.",
            "clip_g.",
            "clip_h.",
            "t5xxl.",
            "pile_t5xl.",
            "mt5xl.",
            "umt5xxl.",
            "t5base.",
            "gemma2_2b.",
            "llama.",
            "hydit_clip.",
            "",
        ):
            selected = {key: state.pop(key) for key in list(state) if key.startswith(prefix)}
            if not selected:
                continue
            replacements = {prefix: ""} if prefix else {}
            replacements["transformer."] = ""
            selected = utils.state_dict_prefix_replace(selected, replacements)
            target_prefix = f"{filename_prefix}_{prefix[:-1]}" if prefix else filename_prefix
            metadata = (
                {}
                if importlib.import_module("dinkster_inference.cli_args").args.disable_metadata
                else {"format": "pt"}
            )
            metadata.update(clip.tokenizer_metadata)
            _save_tensors(selected, metadata, target_prefix, mount)
        return cls.outputs(clip=clip)


class VAESave(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.vae_save",
                category="model/merging",
                body=(
                    Input("vae", TypeExpr.concrete(VAE_TYPE)),
                    Output("vae", TypeExpr.concrete(VAE_TYPE)),
                    Row(
                        rows=(
                            Input("filename_prefix", _STRING, default="vae/ComfyUI_vae"),
                            _MOUNT,
                        )
                    ),
                    Editor(
                        "target",
                        SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                    ),
                ),
                output_node=True,
                idempotent=False,
                display_name="VAE Save",
            ),
            "VAESave",
        )

    @classmethod
    def execute(
        cls, *, vae: Any, filename_prefix: str = "vae/ComfyUI_vae", mount: str | None = None
    ) -> Mapping[str, object]:
        initialize_inference_process()
        _save_tensors(vae.get_sd(), {}, filename_prefix, mount)
        return cls.outputs(vae=vae)
