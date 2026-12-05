"""CPU preview and painter behavior."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    IMAGE_TYPE,
    AssetError,
    AssetRef,
    materialize_image,
    register_media_types,
)
from dinkster_assets import digest_file
from dinkster_engine import Invocation
from dinkster_image.ported.image_file_tools import Painter, PreviewImage
from dinkster_schema import build_node_types, elaborate
from dinkster_values import TypeRegistry, make_list_value, register_core_types
from dinkster_workers import InProcessWorker
from PIL import Image


def test_preview_image_preserves_single_and_ordered_different_size_images() -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_media_types(registry)
        worker = InProcessWorker(build_node_types([PreviewImage]), registry)
        schema = PreviewImage.schema()
        images = [
            torch.full((batch, height, width, 3), level)
            for batch, height, width, level in ((2, 3, 7, 0.25), (1, 9, 2, 0.75), (3, 4, 5, 0.5))
        ]
        values = [registry.wrap(IMAGE_TYPE, image) for image in images]
        for variant, source, expected in (
            (None, values[0], images[:1]),
            ("many", make_list_value(IMAGE_TYPE, values), images),
            ("many", make_list_value(IMAGE_TYPE, []), []),
        ):
            result = await worker.invoke(
                Invocation(
                    invocation_id=f"preview-{variant}-{len(expected)}",
                    node_id="preview",
                    node_type=schema.node_type,
                    inputs={"images": source},
                    effective_schema=elaborate(
                        schema,
                        ["images"],
                        slot_variants={} if variant is None else {"images": variant},
                    ),
                )
            )
            assert result.error is None
            assert result.outputs is not None
            output = result.outputs["images"]
            assert output.type_id == (IMAGE_TYPE if variant is None else "list<IMAGE>")
            actual = output.resolve()
            actual_images = [actual] if variant is None else actual
            assert len(actual_images) == len(expected)
            for actual_image, expected_image in zip(actual_images, expected, strict=True):
                torch.testing.assert_close(
                    materialize_image(actual_image), expected_image, rtol=0, atol=0
                )

    asyncio.run(scenario())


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
    expected_paint = (
        np.array(
            painted.resize((width, height), Image.Resampling.LANCZOS) if resize else painted,
            dtype=np.float32,
        )
        / 255
    )
    alpha = expected_paint[..., 3:4]
    expected = expected_paint[..., :3] * alpha + base[0].numpy() * (1 - alpha)
    result = Painter.execute(mask=asset, image=base, width=64, height=128)
    np.testing.assert_array_equal(result["IMAGE"].numpy(), expected[None])
    np.testing.assert_array_equal(result["MASK"].numpy(), expected_paint[None, ..., 3])
    assert torch.equal(base, original)
    with pytest.raises(TypeError):
        Painter.execute(mask=str(path), width=3, height=1)
    unbound = AssetRef(asset.digest, asset.name, asset.size)
    with pytest.raises(AssetError):
        Painter.execute(mask=unbound, width=3, height=1)
