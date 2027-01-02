"""Production video edits preserve lazy values across worker boundaries."""

from __future__ import annotations

import io
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import av
import numpy as np
import pytest
from dinkster_api.v1 import VIDEO_TYPE, edit_video, image_input
from dinkster_schema import elaborate
from dinkster_values import TypeRegistry, video_from_source

from tests.async_scenarios import run_scenario


def _source(*, depth: int = 8, b_frames: int = 0, container: str = "mp4", offset: int = 0) -> bytes:
    output = io.BytesIO()
    with av.open(output, "w", format=container) as opened:
        mux = cast(Any, opened)
        stream = mux.add_stream("libx264", rate=10)
        stream.width, stream.height = 64, 32
        stream.pix_fmt = "yuv420p10le" if depth == 10 else "yuv420p"
        stream.codec_context.thread_count = 1
        stream.codec_context.max_b_frames = b_frames
        stream.gop_size = 5
        stream.options = {"crf": "0", "x264-params": "scenecut=0"}
        if depth == 10:
            stream.codec_context.color_primaries = 9
            stream.codec_context.color_trc = 18
            stream.codec_context.colorspace = 9
            stream.codec_context.color_range = 1
        for i in range(20):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 64, 3), (i * 10 + offset) % 256, np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    return output.getvalue()


def test_get_video_frames_keeps_its_playable_preview_when_only_fps_is_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_assets import AssetRef, AssetVault, digest_bytes
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_graph import Graph, GraphNode, Link
    from dinkster_media.video import register_types
    from dinkster_media.video.video_load_preview import LoadVideoPreview
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import register_core_types
    from dinkster_video_runtime import disassemble_video
    from dinkster_workers import InProcessWorker

    source = _source()
    digest = digest_bytes(source)
    vault = AssetVault(tmp_path / "vault")
    with vault.writer(digest) as writer:
        writer.write(source)
        writer.commit()
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault.root))
    asset = AssetRef(digest, "source.mp4", len(source), "video/mp4")

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        nodes = (LoadVideoPreview,)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            nodes={
                "source": GraphNode(
                    "dinkster.video.load_video_preview",
                    {"file": asset.to_wire()},
                    slot_variants={"unit": "time", "frames": "off"},
                ),
                "frames": GraphNode(
                    "dinkster.video.load_video_preview",
                    {
                        "file": Link("source", "video"),
                        "frames.start_frame": 3,
                        "frames.frame_count": 5,
                    },
                    slot_variants={
                        "unit": "time",
                        "frames": "window",
                        "frames.pick": "every-frame",
                        "frames.fit_to": "nothing",
                        "frames.load_as": "images",
                    },
                ),
            }
        )
        result = await engine.run(graph, ["frames"], requested_outputs={"frames": ["frames.fps"]})
        frames = result.outputs["frames"]
        assert frames["frames.fps"].resolve() == 10.0
        pictures = cast(np.ndarray, disassemble_video(frames["video"].resolve())["images"])
        assert pictures.shape == (5, 32, 64, 3)
        np.testing.assert_allclose(pictures[:, 0, 0, 0], [30, 40, 50, 60, 70], atol=2)

    run_scenario(scenario())


def test_native_video_chain_matches_across_worker_shared_memory() -> None:
    from dinkster_media.video import NODES, register_types
    from dinkster_protocol import Invocation
    from dinkster_schema import build_node_types
    from dinkster_values import register_core_types
    from dinkster_workers import BoundaryDiagnostic, InProcessWorker, IsolatedWorker

    source = video_from_source(_source(depth=10))
    trimmed = edit_video(source, {"trim": {"start_time": 0.5, "duration": 1.0}})

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)

        async def run(worker: InProcessWorker | IsolatedWorker) -> np.ndarray:
            frames = await worker.invoke(
                Invocation(
                    invocation_id="frames",
                    node_id="frames",
                    node_type="dinkster.video.load_video_preview",
                    inputs={"file": registry.wrap(VIDEO_TYPE, trimmed)},
                    effective_schema=elaborate(
                        worker.schemas["dinkster.video.load_video_preview"],
                        (),
                        slot_variants={
                            "unit": "time",
                            "frames": "on",
                            "frames.pick": "every-frame",
                            "frames.fit_to": "nothing",
                            "frames.load_as": "images",
                        },
                    ),
                )
            )
            assert frames.error is None
            assert frames.outputs is not None
            assert frames.outputs["frames.frame_count"].resolve() == 10
            return cast(np.ndarray, image_input(frames.outputs["frames.images"].resolve()))

        expected = await run(InProcessWorker(build_node_types(NODES), registry))
        diagnostics: list[BoundaryDiagnostic] = []
        manifest = (
            Path(__file__).resolve().parents[1] / "packages/dinkster-nodes-media/dinkster-pack.toml"
        )
        worker = IsolatedWorker(
            manifest, registry, shm_threshold=64, on_diagnostic=diagnostics.append
        )
        await worker.start()
        try:
            actual = await run(worker)
            np.testing.assert_array_equal(actual, expected)
            assert [
                crossing.transport
                for diagnostic in diagnostics
                for crossing in diagnostic.inputs
                if crossing.type_id == VIDEO_TYPE
            ] == ["shm"]
        finally:
            await worker.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    "strategy,indices", [(None, list(range(20))), ("head", [0, 1, 2]), ("tail", [17, 18, 19])]
)
def test_video_imports_preserve_consecutive_frames(
    strategy: str | None, indices: list[int]
) -> None:
    from dinkster_api.v1 import Node, NodeSchema, Output, TypeExpr
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
    from dinkster_media.video import NODES, register_types
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_utilities import NODES as UTILITY_NODES
    from dinkster_values import register_core_types
    from dinkster_video_runtime import disassemble_video
    from dinkster_workers import InProcessWorker

    source = video_from_source(_source())
    expected = cast(np.ndarray, image_input(disassemble_video(source)["images"]))[indices]

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.video_source",
                body=(Output("video", TypeExpr.concrete(VIDEO_TYPE)),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(video=source)

    async def scenario() -> None:
        nodes = (*NODES, *UTILITY_NODES, Source)
        schemas = build_schemas(nodes)
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            {
                "source": GraphNode("test.video_source", {}),
                "imported": GraphNode(
                    "GetVideoComponents" if strategy is None else "VideoFrameSample",
                    {
                        "video": Link("source", "video"),
                        **({"num_frames": 3, "strategy": strategy, "seed": 0} if strategy else {}),
                    },
                ),
                **(
                    {
                        "frames": GraphNode(
                            "dinkster.video.load_video_preview",
                            {"file": Link("imported", "video")},
                            slot_variants={
                                "unit": "time",
                                "frames": "on",
                                "frames.pick": "every-frame",
                                "frames.fit_to": "nothing",
                                "frames.load_as": "images",
                            },
                        )
                    }
                    if strategy
                    else {}
                ),
            }
        )
        graph = migrate_node_replacements(graph, schemas)
        target = "frames" if strategy else "imported"
        result = await engine.run(graph, [target])
        actual = image_input(result.outputs[target]["frames.images"].resolve())
        np.testing.assert_array_equal(actual, expected)
        assert result.outputs[target]["frames.fps"].resolve() == 10

    run_scenario(scenario())
