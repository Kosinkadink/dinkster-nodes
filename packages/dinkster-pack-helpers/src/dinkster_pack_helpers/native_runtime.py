"""Which model families an install runs in the Rust runtime.

The choice is installed software. A private add-on distribution lists the routes it
turns on and the runtime version they were checked with. Without it every pack runs
its Python implementation and nothing here imports the runtime. Node signatures never
depend on it: the same saved graph loads with and without the add-on.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from typing import TYPE_CHECKING, Any, ClassVar

from dinkster_api.v1 import AssetRef, LocalAssetRef

ADDON = "dinkster_native_addon"
_PYTHON = "Run it on an install without the Rust add-on to use the Python implementation."

# A loader receives one asset, or for a node that selects several files, their tuple in
# the node's order. It returns a handle for a file of its family and None for any other.
type Loader = Callable[[str, Any], object | None]

# Every route an imported pack offers, by name or as "module:function" so that an
# install which does not list the route never imports its module.
_offered: dict[str, str | Loader] = {}


class UnsupportedNativeCapability(ValueError):
    """A graph asked the Rust runtime for something this install cannot do there."""


class _UnsupportedOperation(UnsupportedNativeCapability, AttributeError):
    # Probes such as getattr(value, name, None) keep their default.
    pass


def unsupported(route: str, capability: str, reason: str) -> UnsupportedNativeCapability:
    return UnsupportedNativeCapability(
        f"This install runs {route} in the Rust runtime, which cannot {capability}: "
        f"{reason}. {_PYTHON}"
    )


def missing_operation(value: object, route: str, name: str) -> UnsupportedNativeCapability:
    """The error for an attribute a Python node reached for on a Rust value."""
    return _UnsupportedOperation(
        f"This install runs {route} in the Rust runtime, which has no '{name}' operation "
        f"for this {type(value).__name__} value. {_PYTHON}"
    )


@dataclass(frozen=True)
class Selection:
    routes: frozenset[str]
    runtime: str


@cache
def selection() -> Selection | None:
    """The installed add-on's routes and runtime version, or None for a Python install."""
    try:
        addon = import_module(ADDON)
    except ModuleNotFoundError as error:
        if error.name != ADDON:
            raise
        return None
    return Selection(frozenset(addon.ROUTES), addon.RUNTIME)


@cache
def runtime_refusal() -> str | None:
    """Why the listed routes cannot run in this worker, or None when they can."""
    chosen = selection()
    if chosen is None:
        return "no Rust add-on is installed"
    try:
        runtime = import_module("dinkster_runtime")
    except ImportError as error:
        return f"the Rust runtime is not installed ({error})"
    if runtime.__version__ != chosen.runtime:
        return (
            f"the installed Rust runtime is {runtime.__version__} and the add-on was built "
            f"for {chosen.runtime}"
        )
    try:
        devices = runtime.cuda_visible_device_count()
    except OSError as error:
        return f"the Rust runtime library cannot be loaded ({error})"
    if not devices:
        return "this worker sees no CUDA device"
    return None


def offer_route(route: str, loader: str | Loader) -> None:
    """Name the loader a pack offers for its family. An install runs it only for a listed route."""
    _offered[route] = loader


def _loader(route: str) -> Loader:
    loader = _offered[route]
    if isinstance(loader, str):
        module, _, name = loader.partition(":")
        loader = _offered[route] = getattr(import_module(module), name)
    return loader


@cache
def _warn_unoffered(routes: frozenset[str]) -> None:
    if routes:
        logging.getLogger(__name__).warning(
            "The Rust add-on lists %s, which no pack in this worker offers. "
            "Files of those families load in Python here.",
            ", ".join(sorted(routes)),
        )


def load_native(kind: str, *assets: object) -> object | None:
    """A Rust handle for the selected files when a listed route takes them, else None."""
    chosen = selection()
    if chosen is None or not all(isinstance(a, (AssetRef, LocalAssetRef)) for a in assets):
        return None
    selected = assets[0] if len(assets) == 1 else assets
    refusal = runtime_refusal()
    _warn_unoffered(chosen.routes.difference(_offered))
    for route in sorted(chosen.routes & _offered.keys()):
        if refusal is None:
            handle = _loader(route)(kind, selected)
        else:
            # A runtime that cannot run may also be unable to read the file's family.
            try:
                handle = _loader(route)(kind, selected)
            except Exception as error:
                raise unsupported(route, f"load this {kind} file", refusal) from error
            if handle is not None:
                raise unsupported(route, f"load this {kind} file", refusal)
        if handle is not None:
            return handle
    return None


class NativeHandle:
    """A value a Rust route puts on a MODEL, CLIP or VAE link.

    Python nodes reach for attributes of the Torch objects those links usually carry.
    An attribute a handle lacks is an operation its route does not have.
    """

    native_route: ClassVar[str]

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            if name.startswith("_"):
                raise AttributeError(name)
            raise missing_operation(self, self.native_route, name)


def describe() -> dict[str, object]:
    """What this worker would run in the Rust runtime, for install checks."""
    chosen = selection()
    if chosen is None:
        return {"addon": None, "routes": {}}
    refusal = runtime_refusal()
    return {
        "addon": {"runtime": chosen.runtime},
        "refusal": refusal,
        "routes": {
            route: "active" if refusal is None else "refused" for route in sorted(chosen.routes)
        },
    }


if __name__ == "__main__":
    print(json.dumps(describe(), sort_keys=True))
