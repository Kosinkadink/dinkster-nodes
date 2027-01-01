"""Bulk media values a first-party pack produces can stay in its worker."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from dinkster_api.v1 import IMAGE_TYPE, LATENT_TYPE, MASK_TYPE, TypeRegistry
from dinkster_values import register_core_types
from dinkster_workers import load_manifest
from dinkster_workers.manifest import resolve_entry


def test_media_and_void_share_engine_owned_optical_flow() -> None:
    model = object()
    codecs = []
    for unit in ("media", "model-families"):
        manifest = load_manifest(Path(f"packages/dinkster-nodes-{unit}/dinkster-pack.toml"))
        assert manifest.types_entry is not None
        register = resolve_entry(manifest.types_entry)
        assert callable(register)
        registry = TypeRegistry()
        register_core_types(registry)
        with registry.registering_pack(
            manifest.execution_id, manifest.type_namespaces, allow_bare=True
        ):
            register(registry)
        assert registry.owner_of("OPTICAL_FLOW") == "core"
        codecs.append(registry.spec("OPTICAL_FLOW"))
    producer, consumer = codecs
    assert consumer.decode(producer.encode(model)) is model


@pytest.mark.parametrize(
    "manifest_path", sorted(Path("packages").glob("dinkster-nodes-*/dinkster-pack.toml"))
)
def test_first_party_bulk_types_declare_their_size(
    manifest_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A worker keeps an output in place only when the type states its size
    # without encoding it, so a pack loaded on its own must not register a
    # bulk type without the size declarations.
    manifest = load_manifest(manifest_path)
    if manifest.types_entry is None:
        return
    register = resolve_entry(manifest.types_entry)
    assert callable(register)
    registry = TypeRegistry()
    register_core_types(registry)
    host_media = {"IMAGE", "MASK", "LATENT", "AUDIO", "VIDEO", "SVG"}
    pack_registrations: list[tuple[str, str]] = []
    original_register = TypeRegistry.register
    packages = Path("packages").resolve()

    def track_register(self: TypeRegistry, type_id: str, **kwargs: Any) -> Any:
        caller = Path(sys._getframe(1).f_code.co_filename).resolve()
        if type_id in host_media and caller.is_relative_to(packages):
            pack_registrations.append((type_id, str(caller.relative_to(packages))))
        return original_register(self, type_id, **kwargs)

    monkeypatch.setattr(TypeRegistry, "register", track_register)
    with registry.registering_pack(
        manifest.execution_id,
        manifest.type_namespaces,
        allow_bare=manifest.publisher == "dinkster",
        uses=manifest.uses_types,
    ):
        register(registry)
    assert not pack_registrations, (
        f"{manifest.name} registers host-owned media types from pack code: {pack_registrations}; "
        "call the host registration helper instead"
    )
    undeclared = [
        type_id
        for type_id in (IMAGE_TYPE, MASK_TYPE, LATENT_TYPE)
        if type_id in registry
        and (
            registry.spec(type_id).prepare_buffer_encoding is None
            or registry.spec(type_id).meta is None
        )
    ]
    assert not undeclared, f"{manifest.name} registers {undeclared} without size declarations"
