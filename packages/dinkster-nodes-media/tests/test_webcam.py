"""Camera frames use the reference schema and granted image decoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dinkster_api.v1 import TypeRegistry
from dinkster_assets import MountDef, MountTable
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, TypedLiteral
from dinkster_media.image import register_types
from dinkster_media.image.webcam import WebcamCapture
from dinkster_schema import build_node_types, build_schemas
from dinkster_values import register_core_types
from dinkster_workers import InProcessWorker
from PIL import Image

from tests.async_scenarios import run_scenario


@pytest.mark.parametrize("verified", [False, True])
def test_webcam_decodes_uploaded_frame_without_applying_browser_dimensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verified: bool
) -> None:
    pixels = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    frames = tmp_path / "frames"
    frames.mkdir()
    Image.fromarray(pixels).save(frames / "frame.png")
    table = MountTable(tmp_path / "mounts.json", index_root=tmp_path / "index")
    table.add(MountDef("frames", frames), kind="media/image")
    if verified:
        table.scan("frames")
    asset = table.bind_name("frame.png", "media/image")
    assert asset is not None
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(tmp_path / "mounts.json"))
    registry = TypeRegistry()
    register_core_types(registry)
    with registry.registering_pack(
        "dinkster-media",
        (),
        allow_bare=True,
    ):
        register_types(registry)

    async def scenario() -> None:
        nodes = (WebcamCapture,)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        result = await engine.run(
            Graph(
                nodes={
                    "camera": GraphNode(
                        "dinkster.image.webcam_capture",
                        {
                            "image": TypedLiteral("asset<IMAGE>", asset.to_wire()),
                            "width": 400,
                            "height": 200,
                            "capture_on_queue": False,
                        },
                    )
                }
            ),
            ["camera"],
        )
        image = result.outputs["camera"]["IMAGE"].resolve()
        np.testing.assert_allclose(image, pixels[None].astype(np.float32) / 255, rtol=0, atol=1e-7)

    run_scenario(scenario())
