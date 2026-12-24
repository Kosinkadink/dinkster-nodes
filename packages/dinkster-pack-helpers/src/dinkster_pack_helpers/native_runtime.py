"""Which model families an install runs in the Rust runtime.

The choice is installed software. A private add-on distribution lists the routes it
turns on and the runtime version they were checked with. Without it every pack runs
its Python implementation and nothing here imports the runtime. Node signatures never
depend on it: the same saved graph loads with and without the add-on.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from importlib import import_module, metadata
from importlib.util import find_spec
from pathlib import Path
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
_needed: dict[str, tuple[str, ...]] = {}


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


def route_required(route: str, capability: str, instead: str) -> UnsupportedNativeCapability:
    """The error for a Rust-only node or input where no Rust model of the route is in use."""
    return UnsupportedNativeCapability(
        f"{capability} needs a model the {route} Rust route loaded. {instead}"
    )


@dataclass(frozen=True)
class Selection:
    routes: frozenset[str]
    runtime: str
    # The digest build_native_worker.py took of the runtime wheel's own files.
    build: str


@cache
def selection() -> Selection | None:
    """The installed add-on's routes and runtime version, or None for a Python install."""
    try:
        addon = import_module(ADDON)
    except ModuleNotFoundError as error:
        if error.name != ADDON:
            raise
        return None
    return Selection(frozenset(addon.ROUTES), addon.RUNTIME, addon.RUNTIME_BUILD)


def build_digest(records: Iterable[tuple[str, str]]) -> str:
    """Name a runtime build by its bindings and library, from (path, recorded hash) pairs.

    Builds can share a version, and the Python bindings only match the library they were
    built with. An installer copies a wheel's record, so the same digest comes from the
    wheel and from its install without reading the library again.
    """
    own = sorted(
        f"{path},{digest}"
        for path, digest in records
        if path.startswith("dinkster_runtime/") and "__pycache__" not in path and digest
    )
    return hashlib.sha256("\n".join(own).encode()).hexdigest()


def _installed_build() -> str | None:
    try:
        files = metadata.distribution("dinkster-runtime").files
    except metadata.PackageNotFoundError:
        return None
    return build_digest(
        (file.as_posix(), f"{file.hash.mode}={file.hash.value}" if file.hash else "")
        for file in files or ()
    )


def _load_cublas() -> None:
    """Load the cuBLAS of the NVIDIA wheel the add-on installs.

    The runtime library links cuBLAS by name. The runtime finds the wheel too, but adds it
    to the search path of the running process, which the dynamic loader does not read
    again. A library already loaded under that name satisfies the link.
    """
    try:
        spec = find_spec("nvidia.cu13")
    except ModuleNotFoundError:
        return
    for root in (spec.submodule_search_locations if spec else None) or ():
        for name in ("lib/libcublasLt.so.13", "bin/cublasLt64_13.dll"):
            if (library := Path(root, name)).is_file():
                ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
                return


@cache
def _route_refusal(route: str) -> str | None:
    """Why a listed route cannot run in this worker, or None when it can.

    The installed software is checked before the machine, so a worker that sees no device
    still names a runtime the add-on or the pack does not match.
    """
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
    if _installed_build() != chosen.build:
        return (
            f"the installed Rust runtime is another build of {chosen.runtime} than the one "
            "the add-on was built for"
        )
    missing = [name for name in _needed.get(route, ()) if not hasattr(runtime, name)]
    if missing:
        return (
            f"the installed Rust runtime has no {', '.join(missing)}, which this install's "
            f"{route} pack calls"
        )
    try:
        _load_cublas()
        devices = runtime.cuda_visible_device_count()
    except OSError as error:
        return f"the Rust runtime library cannot be loaded ({error})"
    if not devices:
        return "this worker sees no CUDA device"
    return None


def offer_route(route: str, loader: str | Loader, *, needs: tuple[str, ...] = ()) -> None:
    """Name the loader a pack offers for its family. An install runs it only for a listed route.

    `needs` names the runtime bindings the pack's code calls. A runtime without one is too
    old for this pack, and the route refuses instead of failing part way through a run.
    """
    _offered[route] = loader
    _needed[route] = needs
    _route_refusal.cache_clear()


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
    _warn_unoffered(chosen.routes.difference(_offered))
    for route in sorted(chosen.routes & _offered.keys()):
        refusal = _route_refusal(route)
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
    """What this process would run in the Rust runtime, for install checks.

    A pack offers its route when it is imported, and only then are the bindings it calls
    known. A listed route no imported pack offers is reported as unoffered.
    """
    chosen = selection()
    if chosen is None:
        return {"addon": None, "routes": {}}
    refusals = {route: _route_refusal(route) for route in sorted(chosen.routes)}
    return {
        "addon": {"runtime": chosen.runtime, "build": chosen.build},
        "refusal": next((reason for reason in refusals.values() if reason is not None), None),
        "routes": {
            route: "refused" if reason else "active" if route in _offered else "unoffered"
            for route, reason in refusals.items()
        },
    }


if __name__ == "__main__":
    # Arguments name the pack modules to import first, such as dinkster_minimax. They
    # offer their routes to the imported module, not to this script.
    for pack in sys.argv[1:]:
        import_module(pack)
    print(json.dumps(import_module(__spec__.name).describe(), sort_keys=True))
