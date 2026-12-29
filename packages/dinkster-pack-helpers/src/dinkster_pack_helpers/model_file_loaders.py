"""Model asset inputs and loading options shared by node packs."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import threading
from collections.abc import Generator, Iterable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from dinkster_api.v1 import (
    BLOCKED,
    AssetRef,
    AssetWidget,
    ComboOption,
    ComboWidget,
    Input,
    LocalAssetRef,
    mount_roots_for_kind,
)

from .declaration_types import ASSET as _ASSET
from .declaration_types import COMBO as _COMBO


def asset_input(name: str, kind: str, *, label: str = "", doc: str = "") -> Input:
    return Input(
        name,
        _ASSET,
        label=label,
        tooltip=doc,
        widget=AssetWidget(kind=kind, accept=("application/octet-stream",)),
    )


def asset_path(value: object, name: str) -> str:
    if not isinstance(value, (AssetRef, LocalAssetRef)):
        raise TypeError(f"{name} must be an AssetRef or LocalAssetRef")
    return str(value.local_path())


def local_model_revision(asset: LocalAssetRef) -> tuple[Path, str]:
    """Recheck access before sharing weights across grants for one file revision."""
    resolve = getattr(asset, "local_revision", None)
    if resolve is None:
        # Older hosts only guarantee reuse within the same grant.
        return asset.local_path(), asset.binding
    path, revision = resolve()
    # Reservation metadata leaves the worker. Keep local paths private.
    metadata = json.dumps([str(path), revision]).encode()
    return path, hashlib.sha256(metadata).hexdigest()


def embedding_roots() -> list[str]:
    return [str(root) for root in mount_roots_for_kind("model/embedding")]


@contextmanager
def tracked_model_loading() -> Generator[None, None, None]:
    """Keep loaded and extracted source weights mutation-tracked without gradients."""
    torch = importlib.import_module("torch")
    with torch.inference_mode(False), torch.no_grad():
        yield


@contextmanager
def _legacy_checkpoint_warnings() -> Generator[None, None, None]:
    """Older inference wheels only report absent components through logging."""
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
        yield
    finally:
        logger.removeFilter(keep_record)


def load_checkpoint_components(
    path: str,
    *,
    embedding_directory: Iterable[str],
    output_clip: bool = True,
    output_clipvision: bool = False,
) -> tuple[Any, Any, Any, Any]:
    load = importlib.import_module("dinkster_inference.sd").load_checkpoint_guess_config
    missing: set[str] = set()
    structured = "on_missing_component" in inspect.signature(load).parameters
    with (
        tracked_model_loading(),
        nullcontext() if structured else _legacy_checkpoint_warnings(),
    ):
        model, clip, vae, vision = load(
            path,
            output_vae=True,
            output_clip=output_clip,
            output_clipvision=output_clipvision,
            embedding_directory=list(embedding_directory),
            **({"on_missing_component": missing.add} if structured else {}),
        )
    if "vae" in missing or vae is None or vae.first_stage_model is None:
        vae = BLOCKED("This checkpoint has no VAE")
    if "clip" in missing or clip is None:
        clip = BLOCKED("This checkpoint has no CLIP")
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
