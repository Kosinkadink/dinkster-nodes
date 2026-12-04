"""Model asset inputs and loading options shared by node packs."""

from __future__ import annotations

import importlib
import logging
import threading
from collections.abc import Iterable
from typing import Any

from dinkster_api.v1 import (
    ASSET_TYPE,
    BLOCKED,
    CORE_COMBO,
    AssetRef,
    AssetWidget,
    ComboOption,
    ComboWidget,
    Input,
    LocalAssetRef,
    TypeExpr,
    mount_roots_for_kind,
)

_ASSET = TypeExpr.concrete(ASSET_TYPE)
_COMBO = TypeExpr.concrete(CORE_COMBO)


def asset_input(name: str, kind: str, *, doc: str = "") -> Input:
    return Input(
        name,
        _ASSET,
        tooltip=doc,
        widget=AssetWidget(kind=kind, accept=("application/octet-stream",)),
    )


def asset_path(value: object, name: str) -> str:
    if not isinstance(value, (AssetRef, LocalAssetRef)):
        raise TypeError(f"{name} must be an AssetRef or LocalAssetRef")
    return str(value.local_path())


def embedding_roots() -> list[str]:
    return [str(root) for root in mount_roots_for_kind("model/embedding")]


def load_checkpoint_components(
    path: str,
    *,
    embedding_directory: Iterable[str],
    output_clip: bool = True,
    output_clipvision: bool = False,
) -> tuple[Any, Any, Any, Any]:
    sd = importlib.import_module("dinkster_inference.sd")
    thread = threading.get_ident()

    def keep_record(record: logging.LogRecord) -> bool:
        # Missing checkpoint components are blocked outputs, not loader warnings.
        # Leave unrelated warnings and concurrent invocations untouched.
        return not (
            record.thread == thread
            and record.module == "sd"
            and record.getMessage()
            in (
                "WARNING: No VAE weights detected, VAE not initalized.",
                "no CLIP/text encoder weights in checkpoint, "
                "the text encoder model will not be loaded.",
            )
        )

    logger = logging.getLogger()
    logger.addFilter(keep_record)
    try:
        model, clip, vae, vision = sd.load_checkpoint_guess_config(
            path,
            output_vae=True,
            output_clip=output_clip,
            output_clipvision=output_clipvision,
            embedding_directory=list(embedding_directory),
        )
    finally:
        logger.removeFilter(keep_record)
    if vae is None or vae.first_stage_model is None:
        vae = BLOCKED("This checkpoint has no VAE. Wire one from Load VAE.")
    if clip is None:
        clip = BLOCKED("This checkpoint has no CLIP. Wire one from Load CLIP.")
    return model, clip, vae, vision


def clip_options(device: str) -> dict[str, Any]:
    if device == "default":
        return {}
    torch = importlib.import_module("torch")
    return {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")}


def combo_input(
    name: str,
    options: tuple[str, ...],
    default: str,
) -> Input:
    return Input(
        name,
        _COMBO,
        default=default,
        widget=ComboWidget(tuple(ComboOption(option) for option in options)),
    )
