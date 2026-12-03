"""Measure Linux process peak RSS with only Get Video Components fps wired.

Run each measurement in a fresh process. --node-source accepts an unchanged
video_components.py from the baseline revision for the same graph and clip.
"""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import resource
from pathlib import Path

import av
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("video", type=Path)
parser.add_argument("--generate", action="store_true", help="Create a 120-frame 640x360 H.264 clip")
parser.add_argument(
    "--node-source",
    type=Path,
    default=Path(__file__).resolve().parents[1]
    / "packages/dinkster-nodes-video/src/dinkster_video/video_components.py",
)
args = parser.parse_args()
video_path = args.video
if args.generate:
    with av.open(str(video_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height = 640, 360
        stream.pix_fmt = "yuv420p"
        for index in range(120):
            pixels = np.full((360, 640, 3), index % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    print(
        json.dumps(
            {
                "bytes": video_path.stat().st_size,
                "sha256": hashlib.sha256(video_path.read_bytes()).hexdigest(),
            }
        )
    )
else:
    from dinkster_api.v1 import (
        AUDIO_TYPE,
        CORE_FLOAT,
        VIDEO_TYPE,
        Input,
        Node,
        NodeSchema,
        Output,
        TypeExpr,
        register_audio_value_type,
        register_media_types,
        register_video_value_type,
        video_from_source,
    )
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_graph import Graph, GraphNode, Link
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import TypeRegistry, register_core_types
    from dinkster_workers import InProcessWorker

    source = args.node_source
    spec = importlib.util.spec_from_file_location("measured_video_components", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    video = video_from_source(video_path.read_bytes())

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "measurement.source", body=(Output("video", TypeExpr.concrete(VIDEO_TYPE)),)
            )

        @classmethod
        def execute(cls):
            return cls.outputs(video=video)

    class Rate(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "measurement.rate",
                body=(
                    Input("fps", TypeExpr.concrete(CORE_FLOAT)),
                    Output("fps", TypeExpr.concrete(CORE_FLOAT)),
                ),
            )

        @classmethod
        def execute(cls, fps):
            return cls.outputs(fps=fps)

    async def run():
        registry = TypeRegistry()
        register_core_types(registry)
        register_video_value_type(registry, VIDEO_TYPE)
        register_audio_value_type(registry, AUDIO_TYPE)
        register_media_types(registry)
        nodes = [Source, module.GetVideoComponents, Rate]
        events = []
        worker = InProcessWorker(build_node_types(nodes), registry)
        try:
            engine = Engine(
                schemas=build_schemas(nodes),
                worker=worker,
                registry=registry,
                cache=MemoryLRUCache(),
                on_event=events.append,
            )
            result = await engine.run(
                Graph(
                    {
                        "source": GraphNode("measurement.source"),
                        "components": GraphNode(
                            "dinkster.video.get_video_components",
                            {"video": Link("source", "video")},
                        ),
                        "rate": GraphNode("measurement.rate", {"fps": Link("components", "fps")}),
                    }
                ),
                ["rate"],
                cache_enabled=False,
            )
            rate = result.outputs["rate"]["fps"].resolve()
            assert rate == 24.0
            observation = next(
                event.detail
                for event in events
                if event.kind == "node_finished" and event.node_id == "components"
            )
            print(
                json.dumps(
                    {
                        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                        "video_sha256": hashlib.sha256(video_path.read_bytes()).hexdigest(),
                        "outputs": observation["outputs"],
                        "unmadeOutputs": observation["unmadeOutputs"],
                        "fps": rate,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    }
                )
            )
        finally:
            await worker.close()

    asyncio.run(run())
