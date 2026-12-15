"""Native loaders for bound ComfyUI model assets."""

from __future__ import annotations

import importlib
from collections.abc import Mapping

from dinkster_api.v1 import (
    AssetRef,
    AssetWidget,
    Input,
    LocalAssetRef,
    Node,
    NodeSchema,
    Output,
    initialize_inference_process,
    mount_roots_for_kind,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import ASSET as _ASSET
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import CLIP_VISION as _CLIP_VISION
from dinkster_pack_helpers.declaration_types import GLIGEN as _GLIGEN
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.model_file_loaders import load_checkpoint_components


def _asset(name: str, kind: str, *, doc: str = "") -> Input:
    return Input(
        name,
        _ASSET,
        tooltip=doc,
        widget=AssetWidget(kind=kind, accept=("application/octet-stream",)),
    )


def _path(value: object, name: str) -> str:
    if not isinstance(value, (AssetRef, LocalAssetRef)):
        raise TypeError(f"{name} must be an AssetRef or LocalAssetRef")
    return str(value.local_path())


def _embedding_roots() -> list[str]:
    return [str(root) for root in mount_roots_for_kind("model/embedding")]


class unCLIPCheckpointLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.un_clip_checkpoint_loader",
            display_name="Load unCLIP Checkpoint",
            category="model/loaders",
            body=(
                _asset("ckpt_name", "model/checkpoint"),
                Output("MODEL", _MODEL),
                Output("CLIP", _CLIP),
                Output("VAE", _VAE),
                Output("CLIP_VISION", _CLIP_VISION),
            ),
        )
        return with_identity_replacement(schema, "unCLIPCheckpointLoader")

    @classmethod
    def execute(cls, *, ckpt_name: object) -> Mapping[str, object]:
        path = _path(ckpt_name, "ckpt_name")
        initialize_inference_process()
        model, clip, vae, clip_vision = load_checkpoint_components(
            path,
            output_clip=True,
            output_clipvision=True,
            embedding_directory=_embedding_roots(),
        )
        return cls.outputs(MODEL=model, CLIP=clip, VAE=vae, CLIP_VISION=clip_vision)


class GLIGENLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.gligen_loader",
            display_name="Load GLIGEN Model",
            category="model/loaders",
            body=(
                _asset("gligen_name", "model/gligen"),
                Output("GLIGEN", _GLIGEN),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "GLIGENLoader")

    @classmethod
    def execute(cls, *, gligen_name: object) -> Mapping[str, object]:
        path = _path(gligen_name, "gligen_name")
        initialize_inference_process()
        gligen = importlib.import_module("dinkster_inference.sd").load_gligen(path)
        return cls.outputs(GLIGEN=gligen)


class ImageOnlyCheckpointLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.image_only_checkpoint_loader",
            display_name="Load Checkpoint Image Only (img2vid model)",
            category="model/loaders",
            body=(
                _asset("ckpt_name", "model/checkpoint"),
                Output("MODEL", _MODEL),
                Output("CLIP_VISION", _CLIP_VISION),
                Output("VAE", _VAE),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "ImageOnlyCheckpointLoader")

    @classmethod
    def execute(cls, *, ckpt_name: object) -> Mapping[str, object]:
        path = _path(ckpt_name, "ckpt_name")
        initialize_inference_process()
        model, _, vae, vision = load_checkpoint_components(
            path,
            output_clip=False,
            output_clipvision=True,
            embedding_directory=_embedding_roots(),
        )
        return cls.outputs(MODEL=model, CLIP_VISION=vision, VAE=vae)
