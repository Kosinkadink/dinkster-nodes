"""The unified saver writes playable files from either supported input."""

import json
from pathlib import Path

import av
import numpy as np
import pytest
from dinkster_api.v1 import (
    CORE_INT,
    Record,
    SlotValue,
    assemble_video,
    edited_image_from_array,
    select_range_edit,
)
from dinkster_image.size import ImageInfo
from dinkster_protocol import ExportSnapshot, use_export_snapshot
from dinkster_schema import elaborate
from dinkster_schema.reporting import use_reporter
from dinkster_video.video_save import SaveVideo
from PIL import Image


@pytest.mark.usefixtures("saved_artifact_context")
@pytest.mark.parametrize("codec", ["h265", "av1"])
@pytest.mark.parametrize("depth", [None, "8-bit", "10-bit"])
@pytest.mark.parametrize("translucent", [False, True])
@pytest.mark.parametrize("source", ["images", "10-bit video"])
def test_save_video_depth_default_and_successful_transparency_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    codec: str,
    depth: str | None,
    translucent: bool,
    source: str,
) -> None:
    schema = elaborate(
        SaveVideo.define_schema(),
        {"video": None},
        slot_variants={"video": "images", "format": codec},
    )
    field = schema.input("format.bit_depth")
    assert field is not None and field.default == "same as the video"
    assert field.widget is not None
    assert field.widget.options == ("same as the video", "8-bit", "10-bit")
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(tmp_path), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    images = np.ones((2, 64, 96, 4), dtype=np.float32)
    images[..., :3] = [0.2, 0.4, 0.6]
    if translucent:
        images[1, ..., 3] = 0.25
    logs = []
    with use_reporter(lambda name, data, blob: logs.append(data) if name == "log" else None):
        SaveVideo.execute(
            video=SlotValue("images", images, {"fps": 5})
            if source == "images"
            else SlotValue("video", assemble_video(images, fps=5, bit_depth="10")),
            format=Record(codec, {} if depth is None else {"bit_depth": depth}),
            filename_prefix="chosen",
        )
    assert [log["level"] for log in logs] == (["info"] if translucent else [])
    if translucent:
        assert logs[0]["code"] == "transparency_over_black"
        assert logs[0]["message"] == "See-through parts were saved over black in the chosen format."
    path = next(tmp_path.glob("chosen_*"))
    with av.open(path) as saved:
        stream = saved.streams.video[0]
        assert stream.codec_context.codec.canonical_name == ("hevc" if codec == "h265" else "av1")
        assert stream.codec_context.format.components[0].bits == (
            10 if depth == "10-bit" or depth is None and source == "10-bit video" else 8
        )
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in saved.decode(video=0)])
    np.testing.assert_allclose(frames / 255, images[..., :3] * images[..., 3:], atol=0.025)


@pytest.mark.usefixtures("saved_artifact_context")
def test_save_video_empty_images_write_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(output), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    images = np.zeros((0, 7, 11, 3), dtype=np.float32)
    selected = edited_image_from_array(
        np.ones((3, 7, 11, 3), dtype=np.float32), edits=(select_range_edit(0, 0),)
    )
    for value in (images, selected):
        for codec in ("gif", "ffv1"):
            result = SaveVideo.execute(
                video=SlotValue("images", value, {"fps": 7.0}),
                format=Record(codec, {}),
                filename_prefix="empty",
            )
            assert result["result"] is value
            assert list(output.iterdir()) == []


@pytest.mark.usefixtures("saved_artifact_context")
@pytest.mark.parametrize(("count", "duration_ms"), ((5, 200), (20, 50)))
def test_save_video_accepts_image_count_as_runtime_frame_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, duration_ms: int
) -> None:
    schema = elaborate(
        SaveVideo.define_schema(),
        {"video": None},
        slot_variants={"video": "images", "format": "gif"},
    )
    fps = schema.input("video.fps")
    assert fps is not None and fps.type.accepts_concrete(CORE_INT)
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(tmp_path), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    images = np.broadcast_to(
        np.arange(count, dtype=np.float32)[:, None, None, None] / count, (count, 16, 24, 3)
    ).copy()
    runtime_count = ImageInfo.execute(image=images)["count"]
    SaveVideo.execute(
        video=SlotValue("images", images, {"fps": runtime_count}),
        format=Record("gif", {"loop": "once"}),
        filename_prefix="count-fps",
    )
    with Image.open(tmp_path / "count-fps_00001.gif") as saved:
        assert saved.n_frames == count
        durations = []
        for index in range(saved.n_frames):
            saved.seek(index)
            durations.append(saved.info["duration"])
        assert durations == [duration_ms] * count
        assert sum(durations) == 1000


@pytest.mark.usefixtures("saved_artifact_context")
def test_save_video_preserves_frames_and_timing_from_images_or_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(output), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    images = np.zeros((3, 64, 96, 3), dtype=np.float32)
    images[0, :, :, 0] = 0.7501
    images[1, :, :, 1] = 0.5
    images[2, :, :, 2] = 0.25
    video = assemble_video(images, fps=6)
    for name, extension, expected_codec, depth in (
        ("auto", "mp4", "h264", ""),
        ("h264", "mp4", "h264", ""),
        ("h265", "mp4", "hevc", ""),
        ("av1", "webm", "av1", ""),
        ("vp9", "webm", "vp9", ""),
        ("prores", "mov", "prores", ""),
        ("ffv1", "mkv", "ffv1", "8-bit"),
        ("ffv1", "mkv", "ffv1", "16-bit"),
    ):
        for kind, value, options in (("images", images, {"fps": 6.0}), ("video", video, {})):
            prefix = f"{name}-{kind}-{depth}"
            result = SaveVideo.execute(
                video=SlotValue(kind, value, options),
                format=Record(name, {"bit_depth": depth} if depth else {}),
                filename_prefix=prefix,
            )
            assert result["result"] is value
            path = next(output.glob(f"{prefix}_*.{extension}"))
            with av.open(path) as container:
                stream = container.streams.video[0]
                assert stream.codec_context.codec.canonical_name == expected_codec
                assert (stream.width, stream.height, float(stream.average_rate)) == (96, 64, 6.0)
                high_depth = depth == "16-bit"
                if name == "ffv1":
                    assert stream.pix_fmt == ("gbrp16le" if high_depth else "bgr0")
                frames = np.stack(
                    [
                        frame.to_ndarray(format="rgb48le" if high_depth else "rgb24")
                        for frame in container.decode(stream)
                    ]
                )
            if name == "ffv1":
                np.testing.assert_array_equal(
                    frames[:, 0, 0],
                    [[49158, 0, 0], [0, 32768, 0], [0, 0, 16384]]
                    if high_depth
                    else [[191, 0, 0], [0, 128, 0], [0, 0, 64]],
                )
            else:
                np.testing.assert_allclose(frames / 255, images, atol=0.035, rtol=0)


@pytest.mark.usefixtures("saved_artifact_context")
def test_save_video_trims_images_to_sound_only_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(output), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    images = np.zeros((12, 32, 48, 3), dtype=np.float32)
    audio = {"waveform": np.zeros((1, 1, 36000), dtype=np.float32), "sample_rate": 48000}
    for index, (kind, trim, sound, count) in enumerate(
        (
            ("images", False, audio, 12),
            ("images", True, audio, 3),
            ("images", True, None, 12),
            ("video", True, audio, 12),
        )
    ):
        value = images if kind == "images" else assemble_video(images, fps=4, audio=sound)
        options = {"fps": 4.0, "audio": sound} if kind == "images" else {}
        result = SaveVideo.execute(
            video=SlotValue(kind, value, options),
            format=Record("ffv1", {}),
            trim_to_audio=trim,
            filename_prefix=f"trim-{index}",
        )
        assert result["result"] is value
        path = next(output.glob(f"trim-{index}_*.mkv"))
        with av.open(path) as container:
            assert len(list(container.decode(video=0))) == count


@pytest.mark.usefixtures("saved_artifact_context")
def test_save_video_writes_animated_images_with_frames_timing_and_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(tmp_path), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
    images = np.zeros((3, 16, 24, 3), dtype=np.float32)
    for index, color in enumerate(colors):
        images[index] = np.array(color) / 255
    video = assemble_video(images, fps=5)
    for name in ("gif", "webp", "png", "avif"):
        for kind, value, options in (("images", images, {"fps": 5.0}), ("video", video, {})):
            for loop, plays in (("forever", 0), ("once", 1), ("set number", 2), ("set number", 3)):
                prefix = f"{name}-{kind}-{plays}"
                result = SaveVideo.execute(
                    video=SlotValue(kind, value, options),
                    format=Record(name, {"loop": loop, "plays": plays, "quality": 100}),
                    filename_prefix=prefix,
                )
                assert result["result"] is value
                path = tmp_path / f"{prefix}_00001.{name}"
                with Image.open(path) as saved:
                    assert saved.n_frames == 3
                    for index, color in enumerate(colors):
                        saved.seek(index)
                        pixel = saved.convert("RGB").getpixel((12, 8))
                        np.testing.assert_allclose(pixel, color, atol=40)
                        if name in ("gif", "png"):
                            assert saved.info["duration"] == 200
                if name == "avif":
                    data = path.read_bytes()
                    flags = data[data.index(b"elst") + 7]
                    assert flags == (0 if plays == 1 else 1)
                    if plays:
                        # Three 200 ms frames per play at the movie's 1000 Hz clock.
                        track = data.index(b"tkhd")
                        assert int.from_bytes(data[track + 24 : track + 28], "big") == 600 * plays
                elif name == "gif":
                    with Image.open(path) as saved:
                        assert saved.info.get("loop") == {0: 0, 1: None, 2: 1, 3: 2}[plays]
                else:
                    with Image.open(path) as saved:
                        assert saved.info["loop"] == plays
    SaveVideo.execute(
        video=SlotValue("images", images, {"fps": 5.0}),
        format=Record("avif", {"loop": "forever"}),
        avif_color_space="HDR (PQ)",
        filename_prefix="hdr",
    )
    with av.open(str(tmp_path / "hdr_00001.avif")) as container:
        context = container.streams.video[-1].codec_context
        assert (context.pix_fmt, context.color_trc, context.color_primaries) == (
            "yuv420p10le",
            16,
            9,
        )
        assert container.streams.video[-1].frames == 3


@pytest.mark.usefixtures("saved_artifact_context")
@pytest.mark.parametrize(
    ("name", "count", "expected", "loops"),
    [
        (name, 5, [0, 50, 110, 180, 250, 180, 110, 50], 0)
        for name in ("gif", "webp", "png", "avif", "h264", "ffv1")
    ]
    + [("png", 1, [0], 0), ("png", 2, [0, 50], 0)]
    + [(name, 5, [0, 50, 110, 180, 250, 180, 110, 50] * 3, 2) for name in ("h264", "ffv1")],
)
def test_save_video_ping_pong_plays_interior_pictures_backward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    count: int,
    expected: list[int],
    loops: int,
) -> None:
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(tmp_path), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    images = np.empty((count, 32, 48, 3), dtype=np.float32)
    for position, level in enumerate([0, 50, 110, 180, 250][:count]):
        images[position] = level / 255
    result = SaveVideo.execute(
        video=SlotValue("images", images, {"fps": 5.0}),
        format=Record(name, {"quality": 100}),
        ping_pong=True,
        loop_count=loops,
        filename_prefix="ping-pong",
    )
    assert result["result"] is images
    extension = {"h264": "mp4", "ffv1": "mkv"}.get(name, name)
    path = tmp_path / f"ping-pong_00001.{extension}"
    if name in ("h264", "ffv1"):
        with av.open(path) as container:
            pixels = [
                frame.to_ndarray(format="rgb24")[8, 12] for frame in container.decode(video=0)
            ]
    else:
        with Image.open(path) as saved:
            pixels = []
            for position in range(saved.n_frames):
                saved.seek(position)
                pixels.append(saved.convert("RGB").getpixel((12, 8)))
    np.testing.assert_allclose(pixels, np.repeat(np.array(expected)[:, None], 3, axis=1), atol=10)


@pytest.mark.usefixtures("saved_artifact_context")
def test_imported_vhs_png_frames_preserve_whole_batch_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from collections.abc import Mapping, Sequence

    from dinkster_api.v1 import Node, NodeSchema, Output, TypeExpr
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine, ExecutionRuntime
    from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
    from dinkster_image import register_types
    from dinkster_image.image_files import SaveImage
    from dinkster_image.media_batch import EditBatch
    from dinkster_protocol import SavedArtifact
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_utilities.math import ComfyMathExpression
    from dinkster_utilities.primitive import PrimitiveInt
    from dinkster_values import TypeRegistry, register_core_types
    from dinkster_workers import InProcessWorker
    from dinkster_workers.saved_artifacts import SavedArtifactAuthority

    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(tmp_path), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    expected = np.zeros((3, 2, 5, 3), dtype=np.uint8)
    for frame in range(3):
        expected[frame, :, frame : frame + 2, frame] = 255
    images = expected.astype(np.float32) / 255
    repeats = 0

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.png_frames",
                body=(
                    Output("images", TypeExpr.concrete("IMAGE")),
                    Output("repeats", TypeExpr.concrete("INT")),
                ),
            )

        @classmethod
        def execute(cls) -> dict[str, object]:
            return cls.outputs(images=images, repeats=repeats)

    classes = (Source, SaveVideo, SaveImage, EditBatch, PrimitiveInt, ComfyMathExpression)
    schemas = build_schemas(classes)
    registry = TypeRegistry()
    register_core_types(registry)
    register_types(registry)
    worker = InProcessWorker(build_node_types(classes), registry)

    async def validate_saved(
        node_id: str, claims: Sequence[Mapping[str, object]], started_at_ns: int
    ) -> tuple[SavedArtifact, ...]:
        return SavedArtifactAuthority(snapshot).capture_mounted(claims, node_id, started_at_ns)

    runtime = ExecutionRuntime(worker=worker, validate_saved_artifacts=validate_saved)
    engine = Engine(
        schemas=schemas,
        registry=registry,
        worker=worker,
        pin_execution=lambda: runtime,
        cache=MemoryLRUCache(),
    )
    for depth in (8, 16):
        for wired in (False, True):
            for repeats in (2, 0):
                prefix = f"frames-{depth}-{wired}-{repeats}"
                source = GraphNode(
                    "VHS_VideoCombine",
                    {
                        "images": Link("source", "images"),
                        "format": f"video/{depth}bit-png",
                        "save_output": True,
                        "pingpong": False,
                        "loop_count": Link("source", "repeats") if wired else repeats,
                        "filename_prefix": prefix,
                    },
                )
                graph = migrate_node_replacements(
                    Graph({"source": GraphNode("test.png_frames"), "save": source}), schemas
                )
                asyncio.run(engine.run(graph, ["save"], cache_enabled=False))
                files = sorted(tmp_path.glob(f"{prefix}_*.png"))
                assert len(files) == 3 * (repeats + 1)
                for index, path in enumerate(files):
                    with av.open(path) as container:
                        frame = next(container.decode(video=0))
                        saved = frame.to_ndarray(format="rgb24" if depth == 8 else "rgb48le")
                    pixels = expected[index % 3].astype(np.uint16)
                    np.testing.assert_array_equal(saved, pixels * (1 if depth == 8 else 257))
                refused = migrate_node_replacements(
                    Graph(
                        {
                            "source": GraphNode("test.png_frames"),
                            "save": GraphNode(
                                source.node_type, {**source.inputs, "pingpong": True}
                            ),
                        }
                    ),
                    schemas,
                )
                assert refused.nodes["save"].node_type == "VHS_VideoCombine"
                assert refused.nodes["save"].inputs == source.inputs | {"pingpong": True}


def test_video_combine_caps_only_live_crf_at_runtime() -> None:
    from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
    from dinkster_schema import build_schemas
    from dinkster_utilities.math import ComfyMathExpression
    from dinkster_utilities.primitive import PrimitiveInt

    schemas = build_schemas((SaveVideo, PrimitiveInt, ComfyMathExpression))
    for source, default, ceiling in (
        ("h264-mp4", 19, 51),
        ("h265-mp4", 22, 51),
        ("av1-webm", 23, 63),
        ("webm", 20, 63),
        ("nvenc_h264-mp4", 18, 51),
        ("nvenc_hevc-mp4", 18, 51),
        ("nvenc_av1-mp4", 24, 63),
    ):
        inputs = {"format": f"video/{source}"}
        for value in (None, 0, 19, ceiling, ceiling + 1, 100):
            fields = inputs if value is None else {**inputs, "crf": value}
            graph = Graph({"save": GraphNode("VHS_VideoCombine", fields)})
            saved = migrate_node_replacements(graph, schemas)
            assert set(saved.nodes) == {"save"}
            save = saved.nodes["save"]
            schema = elaborate(
                schemas[save.node_type], save.inputs, slot_variants=save.slot_variants
            )
            crf = schema.input("format.crf")
            assert crf is not None
            assert save.inputs.get("format.crf", crf.default) == (
                default if value is None else min(value, ceiling)
            )

        wire = Link("source", "INT")
        graph = Graph(
            {
                "source": GraphNode("dinkster.utilities.primitive_int", {"value": 19}),
                "save": GraphNode("VHS_VideoCombine", {**inputs, "crf": wire}),
            }
        )
        saved = migrate_node_replacements(graph, schemas)
        (cap,) = set(saved.nodes) - {"source", "save"}
        assert saved.nodes[cap].inputs["values.a"] == wire
        assert saved.nodes[cap].inputs["expression"] == f"min(a, {ceiling})"
        assert saved.nodes["save"].inputs["format.crf"] == Link(cap, "FLOAT")


def test_animated_and_advanced_saves_import_with_their_settings() -> None:
    from dinkster_graph import Graph, GraphNode, Link, TypedLiteral, migrate_node_replacements
    from dinkster_image.image_files import SaveImage
    from dinkster_latent.vae import VAEDecode
    from dinkster_utilities.preview import Preview
    from dinkster_video.video_components import CreateVideo

    schemas = {
        s.node_type: s
        for s in (
            CreateVideo.define_schema(),
            SaveImage.define_schema(),
            SaveVideo.define_schema(),
            VAEDecode.define_schema(),
            Preview.define_schema(),
        )
    }

    def imported(node_type: str, slots: dict[str, str], **values: object) -> GraphNode:
        node = GraphNode(node_type, {"images": Link("up", "IMAGE"), **values}, slot_variants=slots)
        return migrate_node_replacements(Graph({"n": node}), schemas).nodes["n"]

    png = imported("SaveImageAdvanced", {"format": "png"}, **{"format.bit_depth": "16-bit"})
    assert png.node_type == "dinkster.image.save_image"
    assert png.inputs["png_bit_depth"] == "16-bit"
    avif = imported(
        "SaveImageAdvanced",
        {"format": "avif", "format.save_mode": "still images"},
        **{"format.crf": 18, "format.input_color_space": "HDR PQ", "format.bit_depth": "auto"},
    )
    assert (avif.node_type, avif.slot_variants["format"]) == ("dinkster.image.save_image", "avif")
    assert avif.inputs["format.quality"] == 82
    assert avif.inputs["avif_color_space"] == "HDR (PQ)"
    animated = imported(
        "SaveImageAdvanced",
        {"format": "avif", "format.save_mode": "animated"},
        **{"format.crf": 30, "format.save_mode.fps": 12.0, "format.save_mode.loop_count": 1},
    )
    assert animated.node_type == "dinkster.video.save_video"
    assert dict(animated.slot_variants) == {"video": "images", "format": "avif"}
    assert animated.inputs["video"] == Link("up", "IMAGE")
    assert (animated.inputs["video.fps"], animated.inputs["format.loop"]) == (
        TypedLiteral("FLOAT", 12.0),
        "once",
    )
    assert animated.inputs["format.quality"] == 70
    webp = imported("SaveAnimatedWEBP", {}, fps=8.0, quality=55, lossless=False, method="slowest")
    assert webp.node_type == "dinkster.video.save_video"
    assert webp.slot_variants["format"] == "webp"
    assert (webp.inputs["format.quality"], webp.inputs["format.lossless"]) == (55, False)
    assert webp.inputs["format.loop"] == "forever"
    gif = imported(
        "dinkster.image.save_animated_image",
        {"format": "gif"},
        fps=5.0,
        loop=0,
        **{"format.colors": 16, "format.dither": False},
    )
    assert gif.slot_variants["format"] == "gif"
    assert (gif.inputs["format.colors"], gif.inputs["format.loop"]) == (16, "forever")

    for values, expected in (
        ({}, "16-bit"),
        ({"pix_fmt": "rgba64le"}, "16-bit"),
        ({"pix_fmt": "bgra", "input_color_depth": "16bit"}, "8-bit"),
    ):
        combined = imported("VHS_VideoCombine", {}, format="video/ffv1-mkv", **values)
        assert combined.node_type == "dinkster.video.save_video"
        assert combined.inputs["format.bit_depth"] == expected
    for field, default, unsupported in (
        ("level", "3", "1"),
        ("coder", "1", "2"),
        ("context", "1", "0"),
        ("gop_size", 1, 2),
        ("slices", "16", "4"),
        ("slicecrc", "1", "0"),
        ("pix_fmt", "rgba64le", "yuv420p"),
        ("input_color_depth", "16bit", "8bit"),
    ):
        supported = imported("VHS_VideoCombine", {}, format="video/ffv1-mkv", **{field: default})
        assert supported.node_type == "dinkster.video.save_video"
        for value in (unsupported, Link("control", "value")):
            retained = imported("VHS_VideoCombine", {}, format="video/ffv1-mkv", **{field: value})
            assert retained.node_type == "VHS_VideoCombine"
            assert retained.inputs[field] == value

    for count, expected in ((0, "forever"), (1, "once"), (3, "set number")):
        for codec in ("gif", "webp", "png"):
            legacy = imported("dinkster.image.save_animated_image", {"format": codec}, loop=count)
            assert legacy.node_type == "dinkster.video.save_video"
            assert legacy.inputs["format.loop"] == expected
            if count == 3:
                assert legacy.inputs["format.plays"] == (4 if codec == "gif" else 3)
        avif = imported(
            "SaveImageAdvanced",
            {"format": "avif", "format.save_mode": "animated"},
            **{"format.save_mode.loop_count": count},
        )
        assert avif.inputs["format.loop"] == expected
        if count == 3:
            assert avif.inputs["format.plays"] == 3
        for codec in ("gif", "webp"):
            combined = imported(
                "VHS_VideoCombine", {}, format=f"image/{codec}", loop_count=count, save_output=True
            )
            assert combined.node_type == "dinkster.video.save_video"
            assert combined.slot_variants["format"] == codec
            assert combined.inputs["format.loop"] == (
                "set number" if codec == "gif" and count == 1 else expected
            )
            if count and (codec == "gif" or count > 1):
                assert combined.inputs["format.plays"] == (count + 1 if codec == "gif" else count)

    # A live count can alternate forever/finite; a static choice cannot preserve it.
    wired = Link("count", "INT")
    for source, slots, values in (
        ("VHS_VideoCombine", {}, {"format": "image/gif", "loop_count": wired, "save_output": True}),
        (
            "VHS_VideoCombine",
            {},
            {"format": "image/webp", "loop_count": wired, "save_output": True},
        ),
        ("dinkster.image.save_animated_image", {"format": "gif"}, {"loop": wired}),
        (
            "SaveImageAdvanced",
            {"format": "avif", "format.save_mode": "animated"},
            {"format.save_mode.loop_count": wired},
        ),
    ):
        retained = imported(source, slots, **values)
        assert retained.node_type == source
        assert wired in retained.inputs.values()

    # Executable links lack saved types; a connected VAE cannot distinguish
    # an IMAGE tensor (ignored VAE) from a LATENT dictionary (decoded VAE).
    for saving in (False, True):
        retained = imported(
            "VHS_VideoCombine",
            {},
            format="image/gif",
            save_output=saving,
            vae=Link("model", "VAE"),
        )
        assert retained.node_type == "VHS_VideoCombine"
        assert retained.inputs["vae"] == Link("model", "VAE")
        assert retained.inputs["images"] == Link("up", "IMAGE")

    for connected in (
        {"frame_rate": Link("rate", "FLOAT")},
        {"audio": Link("sound", "AUDIO")},
        {"frame_rate": Link("rate", "FLOAT"), "audio": Link("sound", "AUDIO")},
    ):
        source = GraphNode(
            "VHS_VideoCombine",
            {
                "images": Link("up", "IMAGE"),
                "frame_rate": 7.5,
                "save_output": False,
                "pingpong": True,
                "loop_count": 3,
                **connected,
            },
        )
        graph = migrate_node_replacements(Graph({"n": source}), schemas)
        preview = graph.nodes["n"]
        assert preview.node_type == "dinkster.utilities.preview"
        video_link = preview.inputs["input"]
        assert isinstance(video_link, Link)
        assert video_link.output_id == "video"
        video = graph.nodes[video_link.node_id]
        assert video.node_type == "dinkster.video.create_video"
        assert video.inputs["images"] == source.inputs["images"]
        assert video.inputs["fps"] == source.inputs["frame_rate"]
        if "audio" in connected:
            assert video.inputs["audio"] == connected["audio"]


@pytest.mark.usefixtures("saved_artifact_context")
def test_save_video_metadata_switch_controls_the_embedded_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(tmp_path), "mode": "readwrite"}],
            }
        ),
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    workflow = {"nodes": [{"id": 7, "type": "SaveVideo"}], "links": []}
    submitted = ExportSnapshot(
        prompt={"7": {"class_type": "SaveVideo"}}, extra_pnginfo={"workflow": workflow}
    )
    images = np.zeros((2, 32, 48, 3), dtype=np.float32)
    for switch in (True, False):
        with use_export_snapshot(submitted):
            SaveVideo.execute(
                video=SlotValue("images", images, {"fps": 6.0}),
                format=Record("h264", {}),
                metadata=switch,
                filename_prefix=f"metadata-{switch}",
            )
        with av.open(next(tmp_path.glob(f"metadata-{switch}_*.mp4"))) as container:
            tags = dict(container.metadata)
        if switch:
            assert json.loads(tags["workflow"]) == workflow
        else:
            assert not {"workflow", "prompt", "comment", "dinkster_metadata"} & tags.keys()


@pytest.mark.usefixtures("saved_artifact_context")
def test_save_video_and_create_video_stream_edited_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from io import BytesIO

    from dinkster_api.v1 import (
        EditedImage,
        edited_image_from_array,
        materialize_media,
        video_from_source,
    )
    from dinkster_video.video_components import CreateVideo, PreviewVideo
    from dinkster_video.video_frames import GetVideoFrames

    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(tmp_path), "mode": "readwrite"}],
            }
        ),
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))

    # Keep frames file-backed through GetVideoFrames -> edits -> SaveVideo.
    y = np.arange(32, dtype=np.uint16)[:, None]
    x = np.arange(48, dtype=np.uint16)[None, :]
    src_frames = np.empty((6, 32, 48, 3), dtype=np.uint8)
    for i in range(6):
        src_frames[i, :, :, 0] = (x * 5 + i * 19) % 256
        src_frames[i, :, :, 1] = (y * 7 + i * 29) % 256
        src_frames[i, :, :, 2] = (x + y + i * 37) % 256
    buf = BytesIO()
    with av.open(buf, "w", format="matroska") as out:
        stream = out.add_stream("libx264rgb", rate=30)
        stream.width, stream.height, stream.pix_fmt = 48, 32, "rgb24"
        stream.options = {"crf": "0", "preset": "ultrafast", "threads": "1"}
        for i in range(6):
            vf = av.VideoFrame.from_ndarray(src_frames[i], format="rgb24")
            for pkt in stream.encode(vf):
                out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)

    extracted = GetVideoFrames.execute(video=video_from_source(buf.getvalue()))
    edited = extracted["images"]
    assert isinstance(edited, EditedImage)
    assert edited.source_kind == "video"
    edited = (
        edited.with_edit({"op": "crop", "x": 4, "y": 4, "width": 32, "height": 24})
        .with_edit({"op": "flip", "horizontal": True, "vertical": False})
        .with_edit({"op": "select_range", "start": 0, "stop": 6, "step": 2})
    )

    # CreateVideo and PreviewVideo retain EditedImage without materializing.
    created = CreateVideo.execute(images=edited, fps=30.0)["video"]
    assert isinstance(created["components"]["images"], EditedImage)
    previewed = PreviewVideo.execute(video=SlotValue("images", edited, {"fps": 30.0}))["video"]
    assert isinstance(previewed["components"]["images"], EditedImage)

    # SaveVideo streams EditedImage (file-backed and array-backed) directly into lossless FFV1.
    out_file = SaveVideo.execute(
        video=SlotValue("images", edited, {"fps": 30.0}),
        format=Record("ffv1", {"bit_depth": "8-bit"}),
        metadata=False,
        filename_prefix="streamed-file",
    )
    assert out_file["result"] is edited
    saved_path = next(tmp_path.glob("streamed-file_*.mkv"))
    with av.open(saved_path) as container:
        decoded = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
    expected = materialize_media(edited, normalize=False)
    np.testing.assert_array_equal(decoded, expected)

    # Array-backed EditedImage uses the same streaming sink.
    arr_edited = edited_image_from_array(src_frames).with_edit(
        {"op": "flip", "horizontal": False, "vertical": True}
    )
    SaveVideo.execute(
        video=SlotValue("images", arr_edited, {"fps": 30.0}),
        format=Record("ffv1", {"bit_depth": "8-bit"}),
        metadata=False,
        filename_prefix="streamed-array",
    )
    saved_arr = next(tmp_path.glob("streamed-array_*.mkv"))
    with av.open(saved_arr) as container:
        decoded_arr = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
    np.testing.assert_array_equal(decoded_arr, src_frames[:, ::-1, :, :])
