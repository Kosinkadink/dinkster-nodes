"""Production video edits preserve lazy values across worker boundaries."""

from __future__ import annotations

import io
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import av
import numpy as np
from dinkster_api.v1 import VIDEO_TYPE, edit_video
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


def test_native_video_chain_matches_across_worker_shared_memory() -> None:
    from dinkster_protocol import Invocation
    from dinkster_schema import build_node_types
    from dinkster_values import register_core_types
    from dinkster_video import NODES, register_types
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
                    node_type="dinkster.video.get_video_frames",
                    inputs={"video": registry.wrap(VIDEO_TYPE, trimmed)},
                    effective_schema=elaborate(
                        worker.schemas["dinkster.video.get_video_frames"],
                        (),
                        slot_variants={"pick": "every-nth", "fit_to": "nothing"},
                    ),
                )
            )
            assert frames.error is None
            assert frames.outputs is not None
            assert frames.outputs["frame_count"].resolve() == 10
            return cast(np.ndarray, frames.outputs["images"].resolve())

        expected = await run(InProcessWorker(build_node_types(NODES), registry))
        diagnostics: list[BoundaryDiagnostic] = []
        manifest = (
            Path(__file__).resolve().parents[1] / "packages/dinkster-nodes-video/dinkster-pack.toml"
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
