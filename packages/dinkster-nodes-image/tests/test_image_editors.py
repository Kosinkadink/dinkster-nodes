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
from dinkster_assets import MountDef, MountTable, digest_file
from dinkster_engine import Invocation
from dinkster_graph import Graph, GraphNode, Link
from dinkster_image.ported.image_file_tools import Painter, PreviewImage
from dinkster_schema import build_node_types, elaborate
from dinkster_values import TypeRegistry, make_list_value, register_core_types
from dinkster_workers import InProcessWorker
from PIL import Image

from dinkster.compose import PackSpec, ServingComposer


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


@pytest.mark.parametrize("in_process", (True, False))
def test_painter_ordinary_manifest_optional_empty_and_mounted_paint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_process: bool
) -> None:
    Image.new("RGBA", (64, 128), (32, 96, 208, 128)).save(tmp_path / "paint.png")
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot, index_root=tmp_path / "index")
    table.add(MountDef("paint", tmp_path, mode="readwrite"), kind="media/image")
    table.scan("paint")
    asset = table.bind_name("paint.png", "media/image")
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))

    async def scenario() -> None:
        native = Path(__file__).resolve().parents[1] / "dinkster-pack.toml"
        composer = ServingComposer(
            worker_env={"DINKSTER_ACCELERATOR": "cpu", "DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
        )
        try:
            await composer.add_pack(
                PackSpec(trust_reserved=True, manifest=native, in_process=in_process)
            )
            engine = composer.composition.make_engine(lambda _event: None)
            for _ in range(2):
                for paint in (False, True):
                    inputs = {"width": 64, "height": 128, "bg_color": "#1950c8"}
                    if paint:
                        inputs["mask"] = asset.to_wire()
                    result = await engine.run(
                        Graph(nodes={"p": GraphNode("dinkster.image.painter", inputs)}), ["p"]
                    )
                    outputs = result.outputs["p"]
                    expected_alpha = 128 / 255 if paint else 0.0
                    alpha = materialize_image(outputs["MASK"].resolve())
                    torch.testing.assert_close(
                        alpha, torch.full((1, 128, 64), expected_alpha), rtol=0, atol=0
                    )
                    background = torch.tensor([25, 80, 200], dtype=torch.float32) / 255
                    foreground = torch.tensor([32, 96, 208], dtype=torch.float32) / 255
                    coverage = torch.tensor(expected_alpha, dtype=torch.float32)
                    expected = foreground * coverage + background * (1 - coverage)
                    actual = materialize_image(outputs["IMAGE"].resolve())
                    torch.testing.assert_close(
                        actual, expected.expand(1, 128, 64, 3), rtol=0, atol=0
                    )
        finally:
            await composer.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("in_process", (True, False))
def test_exact_image_editors_execute_through_ordinary_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_process: bool
) -> None:
    Image.new("RGB", (3, 2), (32, 96, 208)).save(tmp_path / "input.png")
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot, index_root=tmp_path / "index")
    table.add(MountDef("editor", tmp_path, mode="readwrite"), kind="media/image")
    table.scan("editor")
    asset = table.bind_name("input.png", "media/image")
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))

    async def scenario() -> None:
        composer = ServingComposer(
            worker_env={"DINKSTER_ACCELERATOR": "cpu", "DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
        )
        try:
            await composer.add_pack(
                PackSpec(
                    Path(__file__).resolve().parents[1] / "dinkster-pack.toml",
                    in_process=in_process,
                    trust_reserved=True,
                )
            )
            engine = composer.composition.make_engine(lambda _event: None)
            graph = Graph(
                nodes={
                    "load": GraphNode("dinkster.image.load_image", {"image": asset.to_wire()}),
                    "shader": GraphNode(
                        "dinkster.image.glsl_shader",
                        {
                            "images.image0": Link("load", "images"),
                            # Exact transport checks require full-precision texture sampling.
                            "fragment_shader": """#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D u_image0;
in vec2 v_texCoord;
layout(location = 0) out vec4 fragColor0;
void main() { fragColor0 = texture(u_image0, v_texCoord); }
""",
                        },
                        slot_variants={"size_mode": "from_input"},
                    ),
                    "compare": GraphNode(
                        "dinkster.image.image_compare",
                        {
                            "image_a": Link("load", "images"),
                            "image_b": Link("shader", "IMAGE0"),
                        },
                    ),
                }
            )
            for _ in range(2):
                result = await engine.run(graph, ["shader", "compare"])
                actual = materialize_image(result.outputs["shader"]["IMAGE0"].resolve())
                expected = torch.tensor([32 / 255, 96 / 255, 208 / 255, 1], dtype=torch.float32)
                torch.testing.assert_close(actual, expected.expand(1, 2, 3, 4), rtol=0, atol=1e-6)
                for side, pixels in (("image_a", expected[:3]), ("image_b", expected)):
                    torch.testing.assert_close(
                        materialize_image(result.outputs["compare"][side].resolve()),
                        pixels.expand(1, 2, 3, len(pixels)),
                        rtol=0,
                        atol=1e-6,
                    )
        finally:
            await composer.close()

    asyncio.run(scenario())
