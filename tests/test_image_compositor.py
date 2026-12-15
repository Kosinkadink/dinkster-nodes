from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from dinkster_api.v1 import TypeRegistry, blend, linear_to_srgb
from dinkster_image import register_types
from dinkster_image.compositor_types import (
    BLEND_MODES,
    COMPOSITOR_TYPE,
    CompositorLayer,
    CompositorRecipe,
    CompositorSourceLayer,
    CompositorTransform,
    LayerStack,
    source_layer_fingerprint,
)
from dinkster_image.image_compositor import ImageCompositor


def test_pack_compositor_codec_is_independent_of_registration_order() -> None:
    from dinkster_inference_wire.types import register_inference_types

    registries = (TypeRegistry(), TypeRegistry())
    for registry, hooks in zip(
        registries,
        ((register_types, register_inference_types), (register_inference_types, register_types)),
        strict=True,
    ):
        for hook in hooks:
            hook(registry)
    value = {
        "version": 2,
        "documentDigest": "blake3:" + "a" * 64,
        "commands": [{"op": "layer", "id": "foreground", "changes": {"visible": False}}],
    }
    specs = tuple(registry.spec(COMPOSITOR_TYPE) for registry in registries)
    encoded = tuple(spec.encode(value) for spec in specs)
    assert encoded[0] == encoded[1]
    assert json.loads(encoded[0]) == value
    for spec, data in zip(specs, reversed(encoded), strict=True):
        assert spec.decode(data) == value
        assert spec.coerce is not None
        assert spec.coerce({}) == {"version": 2, "documentDigest": None, "commands": []}
        assert spec.meta is not None
        assert spec.meta(value) == {"version": 2}
        with pytest.raises(ValueError, match="invalid compositor document digest"):
            spec.encode({"version": 2, "documentDigest": "invalid", "commands": []})
        assert spec.validate_encoded is not None
        spec.validate_encoded(data, {"version": 2})
        with pytest.raises(ValueError, match="compositor commands must be an array"):
            spec.validate_encoded(b'{"version":2,"documentDigest":null,"commands":{}}', {})


def test_perceptual_and_linear_light_compositing_are_distinct_and_exact() -> None:
    from dinkster_image.layer_document import migrate_layers
    from dinkster_image_document.document import ImageDocument

    black = CompositorSourceLayer(np.zeros((1, 1, 1, 3)), None, "Black", 0, 0, 1, 1)
    white = replace(black, image=np.ones((1, 1, 1, 3)), name="White", opacity=0.5)
    document = migrate_layers(LayerStack((black, white)))
    perceptual = ImageCompositor.execute(layers=document)["IMAGE"]
    record = document.to_record()
    record["canvas"]["compositing"] = "linear-premultiplied-alpha"
    linear = ImageCompositor.execute(layers=ImageDocument.from_record(record))["IMAGE"]
    assert isinstance(perceptual, np.ndarray)
    assert isinstance(linear, np.ndarray)
    np.testing.assert_allclose(perceptual, 128 / 255, rtol=0, atol=1e-7)
    expected_linear = float(linear_to_srgb(np.asarray(0.5, dtype=np.float32)))
    np.testing.assert_allclose(linear, round(expected_linear * 255) / 255, rtol=0, atol=1e-6)
    assert expected_linear > 0.7


@pytest.mark.parametrize(
    ("mode", "expected"),
    (
        ("normal", (0.8, 0.4, 0.2)),
        ("multiply", (0.2, 0.2, 0.15)),
        ("screen", (0.85, 0.7, 0.8)),
        ("overlay", (0.4, 0.4, 0.6)),
        ("linear_dodge", (1.0, 0.9, 0.95)),
        ("linear_burn", (0.05, 0.0, 0.0)),
        ("difference", (0.55, 0.1, 0.55)),
        ("darken", (0.25, 0.4, 0.2)),
        ("lighten", (0.8, 0.5, 0.75)),
    ),
)
def test_representative_blend_mode_values(mode: str, expected: tuple[float, float, float]) -> None:
    bottom = np.asarray([[[0.25, 0.5, 0.75]]], dtype=np.float32)
    top = np.asarray([[[0.8, 0.4, 0.2]]], dtype=np.float32)
    np.testing.assert_allclose(
        blend(bottom, top, mode, seed=1),
        np.asarray([[expected]], dtype=np.float32),
        rtol=0,
        atol=1e-6,
    )


def test_every_blend_mode_is_finite_and_dissolve_is_deterministic() -> None:
    from dinkster_image.layer_document import migrate_layers

    colors = np.asarray([[[0.2, 0.5, 0.8]]], dtype=np.float32)
    for mode in BLEND_MODES:
        result = blend(colors, 1.0 - colors, mode, seed=7)
        assert result.shape == colors.shape
        assert np.isfinite(result).all()
        assert np.logical_and(result >= 0.0, result <= 1.0).all()
    black = CompositorSourceLayer(np.zeros((1, 16, 16, 3)), None, "Black", 0, 0, 16, 16)
    white = replace(
        black, image=np.ones((1, 16, 16, 3)), name="White", opacity=0.5, blend_mode="dissolve"
    )
    document = migrate_layers(LayerStack((black, white)))
    first = ImageCompositor.execute(layers=document)["IMAGE"]
    second = ImageCompositor.execute(layers=document)["IMAGE"]
    assert isinstance(first, np.ndarray)
    assert isinstance(second, np.ndarray)
    np.testing.assert_array_equal(first, second)
    assert set(np.unique(first)).issubset({0.0, 1.0})
    assert 0.0 in first and 1.0 in first


def test_migrated_legacy_recipe_preserves_stale_detection_and_mask_placement() -> None:
    from dinkster_image.layer_document import migrate_layers
    from dinkster_image.layer_recipe import replay_compositor

    source = CompositorSourceLayer(
        np.broadcast_to(np.array([1, 0, 0], dtype=np.float32), (1, 1, 2, 3)).copy(),
        np.array([[[0, 1]]], dtype=np.float32),
        "Layer",
        0,
        0,
        2,
        1,
    )
    value = migrate_layers(LayerStack((source,), canvas_width=4, canvas_height=1))
    recipe = CompositorRecipe(
        version=1,
        input_fingerprints=(source_layer_fingerprint(source),),
        canvas_width=4,
        canvas_height=1,
        background_color="#000000",
        background_opacity=0.0,
        background_visible=False,
        layers=(
            CompositorLayer(
                "layer",
                0,
                "Layer",
                True,
                1.0,
                "normal",
                CompositorTransform(2, 0, 2, 1, 0),
                False,
                False,
            ),
        ),
    )
    actual, stale = replay_compositor(value, recipe, value)
    assert not stale
    assert actual.render().pixels[0, :, 3].tolist() == [0, 0, 65535, 0]
    stale_recipe = replace(recipe, input_fingerprints=("0" * 64,))
    unchanged, stale = replay_compositor(value, stale_recipe, value)
    assert stale and unchanged.data == value.data
