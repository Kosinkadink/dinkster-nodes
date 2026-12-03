from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from dinkster_image.composition import (
    PORTER_DUFF_MODES,
    PorterDuffComposite,
)

GOLDEN = cast(
    "dict[str, object]",
    json.loads(
        (Path(__file__).parent / "goldens" / "image_geometry_e20d433a.json").read_text(
            encoding="utf-8"
        )
    ),
)
GOLDEN_CASES = cast("dict[str, object]", GOLDEN["cases"])


def _golden_array(name: str) -> np.ndarray:
    record = cast("dict[str, object]", GOLDEN_CASES[name])
    return np.asarray(cast("list[float]", record["values"]), dtype=np.float32).reshape(
        cast("list[int]", record["shape"])
    )


def _golden_source() -> np.ndarray:
    record = cast("dict[str, object]", GOLDEN["source"])
    return np.asarray(cast("list[float]", record["values"]), dtype=np.float32).reshape(
        cast("list[int]", record["shape"])
    )


def _solid(value: float, *, batch: int = 1, height: int = 2, width: int = 3) -> np.ndarray:
    return np.full((batch, height, width, 3), value, dtype=np.float32)


@pytest.mark.parametrize("mask_polarity", ["coverage", "transparency"])
def test_core_porter_duff_mappings_match_comfy_goldens(mask_polarity: str) -> None:
    destination = _golden_source()
    source = np.flip(destination[:, :2, :3, :], axis=(1, 2)).copy()
    source_alpha = np.asarray([[[0.0, 0.25, 0.5], [0.75, 1.0, 0.25]]], dtype=np.float32)
    destination_alpha = np.linspace(0.0, 1.0, 12, dtype=np.float32).reshape(1, 3, 4)
    result = PorterDuffComposite.execute(
        source=source,
        source_alpha_mask=1.0 - source_alpha if mask_polarity == "coverage" else source_alpha,
        destination=destination,
        destination_alpha_mask=1.0 - destination_alpha
        if mask_polarity == "coverage"
        else destination_alpha,
        mode="SRC_OVER",
        mask_polarity=mask_polarity,
        batch_policy="truncate_to_shortest",
    )
    # Cubic and premultiplied-alpha accumulation drift by 2.39e-7; 3e-7 leaves 6.1e-8.
    np.testing.assert_allclose(
        np.asarray(result["image"]),
        _golden_array("PorterDuffImageComposite:image"),
        rtol=0,
        atol=3e-7,
    )
    np.testing.assert_allclose(
        1.0 - np.asarray(result["alpha_mask"])
        if mask_polarity == "coverage"
        else np.asarray(result["alpha_mask"]),
        _golden_array("PorterDuffImageComposite:mask"),
        rtol=0,
        atol=3e-7,
    )


def test_core_porter_duff_center_crops_mismatched_aspects() -> None:
    result = PorterDuffComposite.execute(
        source=_golden_array("PorterDuffImageComposite:aspect-source"),
        source_alpha_mask=_golden_array("PorterDuffImageComposite:aspect-source-mask"),
        destination=_golden_array("PorterDuffImageComposite:aspect-destination"),
        destination_alpha_mask=_golden_array("PorterDuffImageComposite:aspect-destination-mask"),
        mode="SRC_OVER",
        mask_polarity="transparency",
        batch_policy="truncate_to_shortest",
    )
    # Center-crop, cubic, and alpha accumulation drift by 1.79e-7; 3e-7 leaves 1.21e-7.
    np.testing.assert_allclose(
        np.asarray(result["image"]),
        _golden_array("PorterDuffImageComposite:aspect-image"),
        rtol=0,
        atol=3e-7,
    )
    np.testing.assert_allclose(
        np.asarray(result["alpha_mask"]),
        _golden_array("PorterDuffImageComposite:aspect-mask"),
        rtol=0,
        atol=3e-7,
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("normal", 0.75),
        ("multiply", 0.1875),
        ("screen", 0.8125),
        ("overlay", 0.375),
        ("soft_light", 0.375),
        ("signed_difference", 0.0),
    ],
)
def _porter_duff_reference(
    source: float,
    source_opacity: float,
    destination: float,
    destination_opacity: float,
    mode: str,
) -> tuple[float, float]:
    source_color = source * source_opacity
    destination_color = destination * destination_opacity
    if mode == "ADD":
        alpha = min(source_opacity + destination_opacity, 1.0)
        color = min(source_color + destination_color, 1.0)
    elif mode == "CLEAR":
        alpha, color = 0.0, 0.0
    elif mode == "DARKEN":
        alpha = source_opacity + destination_opacity - source_opacity * destination_opacity
        color = (
            (1 - destination_opacity) * source_color
            + (1 - source_opacity) * destination_color
            + min(source_color, destination_color)
        )
    elif mode == "DST":
        alpha, color = destination_opacity, destination_color
    elif mode == "DST_ATOP":
        alpha = source_opacity
        color = source_opacity * destination_color + (1 - destination_opacity) * source_color
    elif mode == "DST_IN":
        alpha = source_opacity * destination_opacity
        color = destination_color * source_opacity
    elif mode == "DST_OUT":
        alpha = (1 - source_opacity) * destination_opacity
        color = (1 - source_opacity) * destination_color
    elif mode == "DST_OVER":
        alpha = destination_opacity + (1 - destination_opacity) * source_opacity
        color = destination_color + (1 - destination_opacity) * source_color
    elif mode == "LIGHTEN":
        alpha = source_opacity + destination_opacity - source_opacity * destination_opacity
        color = (
            (1 - destination_opacity) * source_color
            + (1 - source_opacity) * destination_color
            + max(source_color, destination_color)
        )
    elif mode == "MULTIPLY":
        alpha = source_opacity * destination_opacity
        color = source_color * destination_color
    elif mode == "OVERLAY":
        alpha = source_opacity + destination_opacity - source_opacity * destination_opacity
        color = (
            2 * source_color * destination_color
            if 2 * destination_color < destination_opacity
            else source_opacity * destination_opacity
            - 2 * (destination_opacity - source_color) * (source_opacity - destination_color)
        )
    elif mode == "SCREEN":
        alpha = source_opacity + destination_opacity - source_opacity * destination_opacity
        color = source_color + destination_color - source_color * destination_color
    elif mode == "SRC":
        alpha, color = source_opacity, source_color
    elif mode == "SRC_ATOP":
        alpha = destination_opacity
        color = destination_opacity * source_color + (1 - source_opacity) * destination_color
    elif mode == "SRC_IN":
        alpha = source_opacity * destination_opacity
        color = source_color * destination_opacity
    elif mode == "SRC_OUT":
        alpha = (1 - destination_opacity) * source_opacity
        color = (1 - destination_opacity) * source_color
    elif mode == "SRC_OVER":
        alpha = source_opacity + (1 - source_opacity) * destination_opacity
        color = source_color + (1 - source_opacity) * destination_color
    elif mode == "XOR":
        alpha = (1 - destination_opacity) * source_opacity + (
            1 - source_opacity
        ) * destination_opacity
        color = (1 - destination_opacity) * source_color + (1 - source_opacity) * destination_color
    else:
        raise AssertionError(mode)
    return (0.0 if alpha <= 1e-5 else min(max(color / alpha, 0.0), 1.0), alpha)


@pytest.mark.parametrize("mode", PORTER_DUFF_MODES)
def test_each_porter_duff_mode_matches_premultiplied_reference(mode: str) -> None:
    source, source_opacity = 0.8, 0.5
    destination, destination_opacity = 0.2, 0.25
    expected_image, expected_opacity = _porter_duff_reference(
        source, source_opacity, destination, destination_opacity, mode
    )
    result = PorterDuffComposite.execute(
        source=_solid(source, height=1, width=1),
        source_alpha_mask=np.full((1, 1, 1), source_opacity, np.float32),
        destination=_solid(destination, height=1, width=1),
        destination_alpha_mask=np.full((1, 1, 1), destination_opacity, np.float32),
        mode=mode,
        mask_polarity="coverage",
    )
    np.testing.assert_allclose(np.asarray(result["image"]), expected_image, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(result["alpha_mask"]), expected_opacity, rtol=0, atol=1e-6
    )


def test_porter_duff_transparency_polarity_and_batch_truncation() -> None:
    source = _solid(1.0, batch=3, height=1, width=1)
    destination = _solid(0.0, batch=2, height=1, width=1)
    source_transparency = np.zeros((1, 1, 1), dtype=np.float32)
    destination_transparency = np.ones((2, 1, 1), dtype=np.float32)
    result = PorterDuffComposite.execute(
        source=source,
        source_alpha_mask=source_transparency,
        destination=destination,
        destination_alpha_mask=destination_transparency,
        mode="SRC_OVER",
        batch_policy="truncate_to_shortest",
    )
    assert np.asarray(result["image"]).shape[0] == 1
    np.testing.assert_array_equal(result["image"], 1.0)
    np.testing.assert_array_equal(result["alpha_mask"], 0.0)
