from __future__ import annotations

import json
from typing import cast

import numpy as np
import pytest
from dinkster_image import register_types
from dinkster_image.image_compositor import ImageCompositor
from dinkster_image_document.compat import register_comfy_compositor, register_comfy_layers
from dinkster_image_document.document import (
    ImageDocument,
    append_raster,
    apply_commands,
    empty_document,
    flatten,
    raster_png,
)
from dinkster_image_document.format import (
    IMAGE_DOCUMENT_MEDIA_TYPE,
    InvalidDocument,
    canonical_json,
)
from dinkster_values import TypeRegistry, default_encode
from dinkster_workers.boundary import ValueCodec

pytestmark = pytest.mark.usefixtures("saved_artifact_context")


def document() -> ImageDocument:
    return append_raster(
        empty_document(2, 1),
        raster_png(np.array([[[1, 0, 0, 1], [0, 1, 0, 0.5]]], dtype=np.float32)),
    )


def test_layer_wire_preserves_canonical_document() -> None:
    value = document()
    registry = TypeRegistry()
    register_types(registry)
    register_comfy_layers(registry)
    spec = registry.spec("comfy.LAYERS")
    encoded = spec.encode(value)
    assert encoded == value.data
    assert cast(ImageDocument, spec.decode(encoded)).data == encoded
    record = value.to_record()
    record["canvas"]["width"] = 100
    assert value.to_record()["canvas"]["width"] == 2


def test_document_boundary_preserves_external_and_auxiliary_references(monkeypatch) -> None:
    from dinkster_assets import AssetRef, AssetVault, digest_bytes
    from dinkster_assets.value import value_asset_references

    record = append_raster(
        document(), raster_png(np.full((1, 2, 3), 0.25, dtype=np.float32))
    ).to_record()
    record["resources"]["r0"].pop("inline")
    orphan = dict(record["resources"]["r0"], id="r4", digest=digest_bytes(b"orphan"), byteSize=6)
    record["resources"]["r4"] = orphan
    record["allocation"]["nextOrdinal"] = 5
    expected = ImageDocument.from_record(record)

    def forbid_io(*args, **kwargs):
        pytest.fail("encoded document admission must not read, render or publish resources")

    monkeypatch.setattr(ImageDocument, "read_resource", forbid_io)
    monkeypatch.setattr(ImageDocument, "render", forbid_io)
    monkeypatch.setattr(AssetVault, "writer", forbid_io)
    registry = TypeRegistry()
    register_types(registry)
    register_comfy_layers(registry)
    wrapped = registry.wrap("comfy.LAYERS", expected)
    codec = ValueCodec(registry)
    blobs, segments = [], []
    wire, _ = codec.encode(wrapped, blobs, segments)
    auxiliary = AssetRef(digest_bytes(b"auxiliary"), "source.json", 9)
    entries = {
        **wrapped.meta.entries,
        "asset_refs": [
            auxiliary.to_wire(),
            *reversed(cast(list[object], wrapped.meta.get("asset_refs"))),
        ],
    }
    blobs[cast(int, wire["metaBlob"])] = default_encode(entries)
    received, _ = codec.decode(wire, blobs, [])
    assert cast(ImageDocument, received.resolve()).data == expected.data
    assert received.fingerprint == wrapped.fingerprint
    references = value_asset_references({"document": received})
    assert {digest: ref.size for digest, ref in references.items()} == {
        record["resources"]["r0"]["digest"]: record["resources"]["r0"]["byteSize"],
        orphan["digest"]: 6,
        auxiliary.digest: 9,
    }
    assert value_asset_references({"document": received}, complete_registry=registry) == references
    first = TypeRegistry()
    first_spec = first.register("comfy.LAYERS")
    register_types(first)
    register_comfy_layers(first)
    assert first.spec("comfy.LAYERS") is first_spec
    assert not first_spec.asset_references_complete


@pytest.mark.parametrize(
    "invalid",
    ["omitted", "last", "size", "digest", "conflict", "malformed", "noncanonical", "payload"],
)
def test_document_boundary_refuses_uncovered_resources_before_exposure(invalid) -> None:
    from dinkster_assets import digest_bytes
    from dinkster_workers.boundary import EncodedPayloadValidationError

    record = document().to_record()
    record["resources"]["r0"].pop("inline")
    record["resources"]["r2"] = dict(
        record["resources"]["r0"], id="r2", digest=digest_bytes(b"orphan"), byteSize=6
    )
    record["allocation"]["nextOrdinal"] = 3
    registry = TypeRegistry()
    register_types(registry)
    register_comfy_layers(registry)
    wrapped = registry.wrap("comfy.LAYERS", ImageDocument.from_record(record))
    codec = ValueCodec(registry)
    blobs, segments = [], []
    wire, _ = codec.encode(wrapped, blobs, segments)
    metadata = dict(wrapped.meta.entries)
    refs = [dict(ref) for ref in cast(list[dict[str, object]], metadata["asset_refs"])]
    if invalid == "omitted":
        refs.clear()
    elif invalid == "last":
        refs.pop()
    elif invalid == "size":
        refs[0]["size"] = cast(int, refs[0]["size"]) + 1
    elif invalid == "digest":
        refs[0]["digest"] = digest_bytes(b"wrong")
    elif invalid == "conflict":
        refs.append({**refs[0], "size": cast(int, refs[0]["size"]) + 1})
    elif invalid == "malformed":
        metadata["asset_refs"] = "not a list"
    else:
        payload = cast(dict[str, object], wire["payload"])
        blobs[cast(int, payload["blob"])] = (
            json.dumps(record, indent=2).encode()
            if invalid == "noncanonical"
            else b"not a document"
        )
    if invalid != "malformed":
        metadata["asset_refs"] = refs
    blobs[cast(int, wire["metaBlob"])] = default_encode(metadata)
    with pytest.raises(EncodedPayloadValidationError):
        codec.decode(wire, blobs, [])


def test_document_rendition_needs_no_raster_resources(monkeypatch) -> None:
    record = document().to_record()
    for resource in record["resources"].values():
        resource.pop("inline")
    expected = ImageDocument.from_record(record)

    def forbid_raster(*args, **kwargs):
        pytest.fail("document retrieval must not render or read raster resources")

    monkeypatch.setattr(ImageDocument, "render", forbid_raster)
    monkeypatch.setattr(ImageDocument, "read_resource", forbid_raster)
    registry = TypeRegistry()
    register_types(registry)
    register_comfy_layers(registry)
    register_comfy_layers(registry)
    spec = registry.spec("comfy.LAYERS")
    value = registry.wrap("comfy.LAYERS", spec.decode(spec.encode(expected)))
    rendition = registry.render(value, "document")
    assert rendition.mime == IMAGE_DOCUMENT_MEDIA_TYPE
    assert rendition.data == expected.data
    assert [s.kind for s in registry.renditions_of("comfy.LAYERS") if s.default] == ["document"]


def test_delta_codecs_bind_edits_and_reject_stale_documents() -> None:
    from dinkster_assets import digest_bytes
    from dinkster_image.layer_recipe import replay_compositor

    value = document()
    identifier = value.to_record()["rootLayerIds"][0]
    delta = {
        "version": 2,
        "documentDigest": digest_bytes(value.data),
        "commands": [{"op": "layer", "id": identifier, "changes": {"visible": False}}],
    }
    registry = TypeRegistry()
    register_types(registry)
    register_comfy_compositor(registry)
    for type_id in ("COMPOSITOR", "comfy.COMPOSITOR"):
        spec = registry.spec(type_id)
        decoded = spec.decode(spec.encode(delta))
        assert decoded == delta
        edited, stale = replay_compositor(value, decoded, value)
        assert not stale
        assert np.all(flatten(edited)[1] == 1)
        unchanged, stale = replay_compositor(edited, decoded, edited)
        assert stale and unchanged.data == edited.data


@pytest.mark.parametrize("type_id", ["COMPOSITOR", "comfy.COMPOSITOR"])
def test_compositor_boundary_retains_auxiliary_references_without_retrieving_document(
    type_id, monkeypatch
) -> None:
    from dinkster_assets import AssetRef, AssetVault, digest_bytes
    from dinkster_assets.value import value_asset_references
    from dinkster_image.layer_recipe import replay_compositor

    value = document()
    identifier = value.to_record()["rootLayerIds"][0]
    delta = {
        "version": 2,
        "documentDigest": digest_bytes(value.data),
        "commands": [{"op": "layer", "id": identifier, "changes": {"visible": False}}],
    }
    registry = TypeRegistry()
    register_types(registry)
    register_comfy_compositor(registry)
    codec = ValueCodec(registry)
    wrapped = registry.wrap(type_id, delta)
    blobs, segments = [], []
    wire, _ = codec.encode(wrapped, blobs, segments)
    expected = canonical_json(delta).encode()
    assert blobs[cast(int, cast(dict[str, object], wire["payload"])["blob"])] == expected
    auxiliary = AssetRef(digest_bytes(b"auxiliary"), "source.json", 9)
    blobs[cast(int, wire["metaBlob"])] = default_encode(
        {**wrapped.meta.entries, "asset_refs": [auxiliary.to_wire()]}
    )

    def forbid_io(*args, **kwargs):
        pytest.fail("compositor admission must not retrieve or publish a document")

    monkeypatch.setattr(ImageDocument, "read_resource", forbid_io)
    monkeypatch.setattr(AssetVault, "writer", forbid_io)
    received, _ = codec.decode(wire, blobs, [])
    assert received.fingerprint == wrapped.fingerprint
    assert received.resolve() == delta
    assert value_asset_references({"delta": received}, complete_registry=registry) == {
        auxiliary.digest: auxiliary
    }
    edited, stale = replay_compositor(value, received.resolve(), value)
    assert not stale
    assert edited.to_record()["layers"][identifier]["visible"] is False
    unchanged, stale = replay_compositor(edited, received.resolve(), edited)
    assert stale and unchanged.data == edited.data
    payload = cast(dict[str, object], wire["payload"])
    blobs[cast(int, payload["blob"])] = json.dumps(delta, indent=2).encode()
    noncanonical, _ = codec.decode(wire, blobs, [])
    assert noncanonical.resolve() == delta
    first = TypeRegistry()
    first_spec = first.register(type_id)
    register_types(first)
    register_comfy_compositor(first)
    assert first.spec(type_id) is first_spec
    assert not first_spec.asset_references_complete


@pytest.mark.parametrize("type_id", ["COMPOSITOR", "comfy.COMPOSITOR"])
@pytest.mark.parametrize("data", [b"not json", b"[]", b'{"unknown":true}'])
def test_compositor_boundary_refuses_invalid_encoding_before_exposure(type_id, data) -> None:
    from dinkster_workers.boundary import EncodedPayloadValidationError

    registry = TypeRegistry()
    register_types(registry)
    register_comfy_compositor(registry)
    codec = ValueCodec(registry)
    blobs, segments = [], []
    wire, _ = codec.encode(registry.wrap(type_id, {}), blobs, segments)
    payload = cast(dict[str, object], wire["payload"])
    blobs[cast(int, payload["blob"])] = data
    with pytest.raises(EncodedPayloadValidationError):
        codec.decode(wire, blobs, [])


@pytest.mark.parametrize("type_id", ["COMPOSITOR", "comfy.COMPOSITOR"])
@pytest.mark.parametrize(
    "recipe",
    [
        {},
        {"version": 1, "canvas": {"w": 3, "h": 2}, "inputs": [], "layers": []},
        {"version": 2, "documentDigest": None, "commands": [{"op": "unknown"}]},
    ],
)
def test_compositor_boundary_preserves_existing_legacy_and_deferred_command_forms(
    type_id, recipe
) -> None:
    from dinkster_assets.value import value_asset_references
    from dinkster_image.layer_recipe import replay_compositor

    registry = TypeRegistry()
    register_types(registry)
    register_comfy_compositor(registry)
    codec = ValueCodec(registry)
    expected = (
        {"version": 2, "documentDigest": None, "commands": []}
        if type_id == "COMPOSITOR" and recipe == {}
        else recipe
    )
    wrapped = registry.wrap(type_id, recipe)
    blobs, segments = [], []
    wire, _ = codec.encode(wrapped, blobs, segments)
    assert blobs[cast(int, cast(dict[str, object], wire["payload"])["blob"])] == (
        canonical_json(expected).encode()
    )
    received, _ = codec.decode(wire, blobs, [])
    assert received.resolve() == expected
    assert received.fingerprint == wrapped.fingerprint
    assert value_asset_references({"recipe": received}, complete_registry=registry) == {}
    if recipe.get("commands"):
        value = document()
        with pytest.raises(InvalidDocument, match="unknown document command"):
            replay_compositor(value, received.resolve(), value)


def test_compositor_preview_digest_binds_repeated_apply_to_input(monkeypatch) -> None:
    from dinkster_assets import digest_bytes
    from dinkster_image import image_compositor as module

    value = document()
    original = value.data
    identifier = value.to_record()["rootLayerIds"][0]
    events = []
    monkeypatch.setattr(module, "report_event", lambda name, data: events.append((name, data)))
    delta = {"version": 2, "documentDigest": None, "commands": []}
    for opacity in (65535, 32768, 16384):
        delta["commands"] = [{"op": "layer", "id": identifier, "changes": {"opacity": opacity}}]
        ImageCompositor.execute(layers=value, compositor=delta)
        name, state = events[-1]
        assert name == "dinkster.compositor.state"
        assert state["stale"] is False
        assert state["documentDigest"] == digest_bytes(original)
        assert state["document"]["layers"][identifier]["opacity"] == opacity
        delta["documentDigest"] = state["documentDigest"]
    assert value.data == original
    changed = apply_commands(value, [{"op": "layer", "id": identifier, "changes": {"name": "New"}}])
    ImageCompositor.execute(layers=changed, compositor=delta)
    state = events[-1][1]
    assert state["stale"] is True
    assert state["documentDigest"] == digest_bytes(changed.data)
    assert state["document"]["layers"][identifier]["opacity"] == 65535
