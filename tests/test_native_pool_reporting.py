"""Packs that plan reservations report the native pool those reservations reuse."""

from __future__ import annotations

import importlib
import pathlib
import tomllib

from dinkster_pack_helpers.native_memory import native_pool


def test_reservation_planners_report_the_native_pool() -> None:
    # Packs in one worker share the native pool, and the engine learns its size only
    # from packs that declare it. A planning pack that leaves it out frees or fills
    # pages the engine never sees, so the next call is granted against a stale size.
    packages = pathlib.Path(__file__).resolve().parents[1] / "packages"
    planners = 0
    for manifest in sorted(packages.glob("*/dinkster-pack.toml")):
        entry = tomllib.loads(manifest.read_text("utf-8"))["pack"]["entry"]
        if "reservations" not in entry:
            continue
        planners += 1
        assert "consumers" in entry, manifest.parent.name
        module, name = entry["consumers"].split(":")
        declared = getattr(importlib.import_module(module), name)()
        assert any(pool is native_pool for pool in declared.values()), manifest.parent.name
    assert planners
