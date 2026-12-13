"""Load and save ComfyUI latent files through mounted assets."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    CORE_STRING,
    LATENT_TYPE,
    MOUNT_TYPE,
    AssetError,
    AssetRef,
    AssetWidget,
    AssetWriter,
    Editor,
    Input,
    LocalAssetRef,
    MountSnapshotWriter,
    MountWidget,
    MultiStreamLatent,
    Node,
    NodeSchema,
    Output,
    Row,
    SaveTargetWidget,
    SourceFilenameSpec,
    TypeExpr,
    attach_saved_artifact,
    current_export_snapshot,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.latent_description import latent_kind_facts, latent_metadata

_ASSET = TypeExpr.concrete(ASSET_TYPE)


_LATENT = TypeExpr.concrete(LATENT_TYPE)


_STRING = TypeExpr.concrete(CORE_STRING)


class LoadLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.load_latent",
                display_name="Load Latent",
                category="model/latent",
                search_terms=("import latent", "open latent"),
                body=(
                    Input(
                        "latent",
                        _ASSET,
                        widget=AssetWidget(
                            kind="data/latent", accept=(".latent",), allow_upload=True
                        ),
                        source_filename=SourceFilenameSpec("data/latent", "input"),
                    ),
                    Output("LATENT", _LATENT),
                ),
            ),
            "LoadLatent",
        )

    @classmethod
    def execute(cls, *, latent: AssetRef | LocalAssetRef) -> Mapping[str, object]:
        with importlib.import_module("safetensors").safe_open(
            str(latent.local_path()), framework="pt", device="cpu"
        ) as handle:
            tensors = {key: handle.get_tensor(key) for key in handle.keys()}
            metadata: dict[str, str] = handle.metadata() or {}
        stored = json.loads(metadata.get("dinkster_latent", "{}"))
        multiplier = 1.0 if "latent_format_version_0" in tensors else 1.0 / 0.18215
        result = dict(stored.get("metadata", {}))
        roles = stored.get("sample_roles")
        if roles:
            result["samples"] = MultiStreamLatent[Any].from_pairs(
                (
                    role,
                    tensors["latent_tensor" if index == 0 else f"latent_stream_{index}"].float()
                    * multiplier,
                )
                for index, role in enumerate(roles)
            )
        else:
            result["samples"] = tensors["latent_tensor"].float() * multiplier
        mask_roles = stored.get("mask_roles")
        if mask_roles:
            result["noise_mask"] = MultiStreamLatent[Any].from_pairs(
                (role, tensors[f"noise_mask_{index}"]) for index, role in enumerate(mask_roles)
            )
        elif "noise_mask" in tensors:
            result["noise_mask"] = tensors["noise_mask"]
        return cls.outputs(LATENT=result)


class SaveLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.save_latent",
                display_name="Save Latent",
                category="model/latent",
                search_terms=("export latent",),
                body=(
                    Input("samples", _LATENT),
                    Row(
                        rows=(
                            Input("filename_prefix", _STRING, default="latents/ComfyUI"),
                            Input(
                                "mount",
                                TypeExpr.concrete(MOUNT_TYPE),
                                required=False,
                                default=None,
                                widget=MountWidget(),
                            ),
                        )
                    ),
                    Editor(
                        "target",
                        SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                    ),
                    Output("samples", _LATENT, declared_facts=latent_kind_facts("samples")),
                ),
                idempotent=False,
                output_node=True,
            ),
            "SaveLatent",
        )

    @classmethod
    def execute(
        cls,
        *,
        samples: Any,
        filename_prefix: str = "latents/ComfyUI",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        latent = materialize_latent(samples)
        torch = importlib.import_module("torch")
        initialize_inference_process()
        metadata = None
        if not importlib.import_module("dinkster_inference.cli_args").args.disable_metadata:
            submitted = current_export_snapshot()
            metadata = {
                "prompt": json.dumps(dict(submitted.prompt))
                if submitted is not None and submitted.prompt is not None
                else ""
            }
            if submitted is not None and submitted.extra_pnginfo is not None:
                metadata.update(
                    {key: json.dumps(value) for key, value in submitted.extra_pnginfo.items()}
                )
        stored: dict[str, Any] = {"metadata": latent_metadata(latent)}
        tensors = {"latent_format_version_0": torch.tensor([])}
        value = latent["samples"]
        if isinstance(value, MultiStreamLatent):
            value = cast("MultiStreamLatent[Any]", value)
            stored["sample_roles"] = list(value.roles)
            for index, stream in enumerate(value.streams):
                key = "latent_tensor" if index == 0 else f"latent_stream_{index}"
                tensors[key] = stream.payload.contiguous()
        else:
            tensors["latent_tensor"] = value.contiguous()
        mask = latent.get("noise_mask")
        if isinstance(mask, MultiStreamLatent):
            mask = cast("MultiStreamLatent[Any]", mask)
            stored["mask_roles"] = list(mask.roles)
            for index, stream in enumerate(mask.streams):
                tensors[f"noise_mask_{index}"] = stream.payload.contiguous()
        elif mask is not None:
            tensors["noise_mask"] = mask.contiguous()
        if stored["metadata"] or "sample_roles" in stored or mask is not None:
            # Packing is required data even when exporting without workflow metadata.
            metadata = dict(metadata or {})
            metadata["dinkster_latent"] = json.dumps(stored)
        data = importlib.import_module("safetensors.torch").save(
            tensors,
            metadata=metadata,
        )
        snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
        if not snapshot:
            raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
        writer = AssetWriter(MountSnapshotWriter(snapshot))
        ref = writer.save_bytes(
            writer.output_target(filename_prefix, mount=mount),
            data,
            suffix="_.latent",
        )
        attach_saved_artifact(ref.to_wire())
        return cls.outputs(samples=samples)
