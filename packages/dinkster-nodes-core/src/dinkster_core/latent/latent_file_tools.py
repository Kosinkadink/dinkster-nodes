"""Load and save ComfyUI latent files through mounted assets."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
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
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import ASSET as _ASSET
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.latent_description import latent_metadata
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent
from dinkster_values.latent_codec import tensor_record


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
        native = importlib.util.find_spec("torch") is None
        with importlib.import_module("safetensors").safe_open(
            str(latent.local_path()), framework="numpy" if native else "pt", device="cpu"
        ) as handle:
            tensors = {key: handle.get_tensor(key) for key in handle.keys()}
            metadata: dict[str, str] = handle.metadata() or {}
        stored = json.loads(metadata.get("dinkster_latent", "{}"))
        multiplier = 1.0 if "latent_format_version_0" in tensors else 1.0 / 0.18215
        result = dict(stored.get("metadata", {}))

        def read(key: str, *, mask: bool = False) -> Any:
            value = tensors[key]
            if native:
                return tensor_record(value if mask else value.astype("float32") * multiplier)
            return value if mask else value.float() * multiplier

        def streams(pairs: tuple[tuple[str, Any], ...]) -> object:
            if native:
                return EncodedMultiStreamLatent(pairs)
            return MultiStreamLatent[Any].from_pairs(pairs)

        roles = stored.get("sample_roles")
        if roles:
            result["samples"] = streams(
                tuple(
                    (role, read("latent_tensor" if index == 0 else f"latent_stream_{index}"))
                    for index, role in enumerate(roles)
                )
            )
        else:
            result["samples"] = read("latent_tensor")
        mask_roles = stored.get("mask_roles")
        if mask_roles:
            result["noise_mask"] = streams(
                tuple(
                    (role, read(f"noise_mask_{index}", mask=True))
                    for index, role in enumerate(mask_roles)
                )
            )
        elif "noise_mask" in tensors:
            result["noise_mask"] = read("noise_mask", mask=True)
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
                    Output("samples", _LATENT),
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
        native = importlib.util.find_spec("torch") is None
        latent = samples if native else materialize_latent(samples)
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
        backend = importlib.import_module("numpy" if native else "torch")
        tensors = {"latent_format_version_0": backend.empty(0, dtype=backend.float32)}

        def contiguous(value: Any) -> Any:
            if isinstance(value, EncodedLatentTensor):
                return backend.frombuffer(value.data, dtype=value.dtype).reshape(value.shape)
            return backend.ascontiguousarray(value) if native else value.contiguous()

        mask = latent.get("noise_mask")
        for name, value in (("sample", latent["samples"]), ("mask", mask)):
            if value is None:
                continue
            if isinstance(value, EncodedMultiStreamLatent):
                pairs = value.streams
            elif isinstance(value, MultiStreamLatent):
                pairs = tuple(
                    (s.role, s.payload) for s in cast("MultiStreamLatent[Any]", value).streams
                )
            else:
                tensors["latent_tensor" if name == "sample" else "noise_mask"] = contiguous(value)
                continue
            stored[f"{name}_roles"] = [role for role, _ in pairs]
            for index, (_, payload) in enumerate(pairs):
                key = "latent_tensor" if index == 0 else f"latent_stream_{index}"
                tensors[key if name == "sample" else f"noise_mask_{index}"] = contiguous(payload)
        if stored["metadata"] or "sample_roles" in stored or mask is not None:
            # Packing is required data even when exporting without workflow metadata.
            metadata = dict(metadata or {})
            metadata["dinkster_latent"] = json.dumps(stored)
        data = importlib.import_module("safetensors.numpy" if native else "safetensors.torch").save(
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
