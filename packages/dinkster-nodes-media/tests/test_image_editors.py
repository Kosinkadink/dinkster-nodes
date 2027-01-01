"""CPU preview and painter behavior."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    AssetError,
    AssetRef,
    Record,
)
from dinkster_assets import digest_file
from dinkster_media.image.ported.image_file_tools import Painter
from PIL import Image

from tests.lanczos import lanczos_pixels


def test_painter_no_paint_uses_background_or_only_first_base_frame() -> None:
    result = Painter.execute(width=3, height=2, bg_color="#1950c8")
    expected = torch.tensor([25, 80, 200], dtype=torch.float32).expand(1, 2, 3, 3) / 255
    torch.testing.assert_close(result["IMAGE"], expected, rtol=0, atol=0)
    assert torch.equal(result["MASK"], torch.zeros((1, 2, 3)))
    base = torch.arange(2 * 2 * 3 * 3, dtype=torch.float32).reshape(2, 2, 3, 3) / 36
    original = base.clone()
    result = Painter.execute(image=base, width=64, height=128, bg_color="not hex")
    torch.testing.assert_close(result["IMAGE"], base[:1], rtol=0, atol=0)
    assert torch.equal(result["MASK"], torch.zeros((1, 2, 3)))
    assert torch.equal(base, original)


@pytest.mark.parametrize("resize", (False, True))
def test_painter_granted_rgba_retains_alpha_resize_and_base(tmp_path: Path, resize: bool) -> None:
    pixels = np.array([[[23, 91, 207, 0], [219, 49, 103, 128], [33, 181, 71, 255]]], np.uint8)
    painted = Image.fromarray(pixels)
    path = tmp_path / "paint.png"
    painted.save(path)
    asset = AssetRef(
        digest_file(path),
        path.name,
        path.stat().st_size,
        resolver=SimpleNamespace(resolve=lambda _digest: path),
    )
    width, height = (5, 3) if resize else (3, 1)
    base = torch.linspace(0.1, 0.9, 2 * height * width * 3).reshape(2, height, width, 3)
    original = base.clone()
    expected_paint = pixels.astype(np.float32) / 255
    if resize:
        planes = torch.from_numpy(expected_paint).movedim(-1, 0)[None]
        expected_paint = lanczos_pixels(planes, height, width)[0].movedim(0, -1).numpy()
    alpha = expected_paint[..., 3:4]
    expected = expected_paint[..., :3] * alpha + base[0].numpy() * (1 - alpha)
    result = Painter.execute(
        mask=asset,
        image=base,
        width=64,
        height=128,
        if_sizes_differ=Record(
            "resize to the first", {"method": "lanczos", "antialias": False, "fit": "stretch"}
        ),
    )
    np.testing.assert_array_equal(result["IMAGE"].numpy(), expected[None])
    np.testing.assert_array_equal(result["MASK"].numpy(), expected_paint[None, ..., 3])
    assert torch.equal(base, original)
    with pytest.raises(TypeError):
        Painter.execute(mask=str(path), width=3, height=1)
    unbound = AssetRef(asset.digest, asset.name, asset.size)
    with pytest.raises(AssetError):
        Painter.execute(mask=unbound, width=3, height=1)
