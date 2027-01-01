"""CreateVideo and concatenation preserve public VIDEO components."""

from __future__ import annotations

import asyncio
import io
import json
import os
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from dinkster_api.v1 import (
    AUDIO_TYPE,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_STRING,
    IMAGE_TYPE,
    VIDEO_TYPE,
    EditedImage,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    concatenate_video,
    disassemble_video,
    edited_image_from_array,
    effective_video_facts,
    video_from_source,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral, migrate_node_replacements
from dinkster_media.video.video_components import CreateVideo
from dinkster_schema import build_node_types, build_schemas
from dinkster_utilities.preview import Preview
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker
from video_pack_fixtures import compose_video_packs, register_video_types

from dinkster.compose import ServingComposer
from tools.cpu_environment import CPU_CUDA_VISIBLE_DEVICES

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_AUDIO = TypeExpr.concrete(AUDIO_TYPE)
_COMBO = TypeExpr.concrete(CORE_COMBO)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_STRING = TypeExpr.concrete(CORE_STRING)
_VIDEO = TypeExpr.concrete(VIDEO_TYPE)
_FLOAT64 = np.dtype(np.float64)


def _images() -> np.ndarray:
    return np.array(
        [
            [
                [[0.03125, 0.125, 0.875], [0.15625, 0.25, 0.75]],
                [[0.28125, 0.375, 0.625], [0.40625, 0.5, 0.5]],
            ],
            [
                [[0.90625, 0.0625, 0.1875], [0.78125, 0.1875, 0.3125]],
                [[0.65625, 0.3125, 0.4375], [0.53125, 0.4375, 0.5625]],
            ],
        ],
        dtype=np.float64,
    )


def _audio() -> dict[str, object]:
    return {
        "waveform": np.array([[[0.125, -0.25, 0.375, -0.5, 0.625]]], dtype=np.float64),
        "sample_rate": 48_000,
    }


def _assert_components(
    images: object,
    audio: object,
    fps: object,
    bit_depth: object,
    color_space: object,
    *,
    expected_depth: int = 8,
    expected_color_space: str = "sRGB",
    image_dtype: np.dtype[Any] = _FLOAT64,
) -> None:
    assert isinstance(images, np.ndarray)
    assert images.dtype == image_dtype
    np.testing.assert_array_equal(images, _images().astype(image_dtype))
    assert isinstance(audio, Mapping)
    source = audio["source"]
    assert isinstance(source, Mapping)
    waveform = source["pcm"]
    assert isinstance(waveform, np.ndarray)
    assert waveform.dtype == np.float32
    np.testing.assert_array_equal(waveform, np.asarray(_audio()["waveform"], dtype=np.float32))
    assert audio["sample_rate"] == 48_000
    assert type(fps) is float
    assert fps == float(Fraction(30_000, 1_001))
    assert type(bit_depth) is int
    assert bit_depth == expected_depth
    assert type(color_space) is str
    assert color_space == expected_color_space


@pytest.mark.parametrize(
    ("bit_depth", "color_space", "expected_depth"),
    (
        ("auto", "sRGB", 8),
        ("auto", "HDR", 10),
        ("auto", "HDR PQ", 10),
        (8, "HDR", 8),
        (10, "sRGB", 10),
    ),
)
def test_create_preserves_inputs_without_encoding(
    bit_depth: str | int, color_space: str, expected_depth: int
) -> None:
    images = _images()
    audio = _audio()
    images_before = images.copy()
    audio_before = np.asarray(audio["waveform"]).copy()
    video = CreateVideo.execute(
        images=images,
        fps=Fraction(30_000, 1_001),
        audio=audio,
        bit_depth=bit_depth,
        color_space=color_space,
        codec="none",
    )["video"]
    np.testing.assert_array_equal(video["components"]["images"], images)
    np.testing.assert_array_equal(
        video["components"]["audio"]["source"]["pcm"],
        np.asarray(audio["waveform"], dtype=np.float32),
    )
    assert video["components"]["fps"] == Fraction(30_000, 1_001)
    assert video["components"]["bit_depth"] == expected_depth
    assert video["components"]["color_space"] == color_space
    assert video["edits"] == []
    np.testing.assert_array_equal(images, images_before)
    np.testing.assert_array_equal(audio["waveform"], audio_before)

    result = disassemble_video(video)
    _assert_components(
        result["images"],
        result["audio"],
        result["fps"],
        result["bit_depth"],
        result["color_space"],
        expected_depth=expected_depth,
        expected_color_space=color_space,
    )
    assert result["bit_depth"] == expected_depth
    assert result["color_space"] == color_space


def test_create_allows_no_audio_without_mutating_images() -> None:
    images = _images()
    before = images.copy()
    video = CreateVideo.execute(images=images, fps=24.0)["video"]
    result = disassemble_video(video)
    np.testing.assert_array_equal(result["images"], images)
    assert result["audio"] is None
    assert result["fps"] == 24.0
    assert result["bit_depth"] == 8
    assert result["color_space"] == "sRGB"
    np.testing.assert_array_equal(images, before)


@pytest.mark.parametrize("fps", (None, 0.125, 240.0, Link("source", "fps")))
@pytest.mark.parametrize("images", ("linked", "literal", "edited"))
def test_retired_preview_video_preserves_linked_rate_and_video_consumers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fps: float | Link | None,
    images: str,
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
        )
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))

    async def scenario() -> None:
        classes = (ComponentSource, CreateVideo, Preview)
        schemas = build_schemas(classes)
        registry = TypeRegistry()
        register_core_types(registry)
        register_video_types(registry)
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(classes), registry),
            cache=MemoryLRUCache(),
        )
        source = Graph(
            {
                "source": GraphNode("video-components-public.source"),
                "images": GraphNode(
                    "dinkster.video.preview_video",
                    {
                        "video": TypedLiteral(IMAGE_TYPE, _images().tolist())
                        if images == "literal"
                        else Link("source", "edited_images" if images == "edited" else "images"),
                        **({} if fps is None else {"video.fps": fps}),
                    },
                    slot_variants={"video": "images"},
                ),
                "video": GraphNode(
                    "dinkster.video.preview_video", {"video": Link("images", "video")}
                ),
                "consumer": GraphNode(
                    "dinkster.utilities.preview", {"input": Link("video", "video")}
                ),
            }
        )
        migrated = migrate_node_replacements(source, schemas)
        assert migrated.nodes["images"].inputs["fps"] == (24.0 if fps is None else fps)
        result = await engine.run(migrated, ["images", "consumer"])
        passed = result.outputs["consumer"]["output"]
        assert passed.type_id == VIDEO_TYPE
        assert passed.fingerprint == result.outputs["images"]["video"].fingerprint
        parts = disassemble_video(passed.resolve())
        expected_fps = float(Fraction(30_000, 1_001)) if isinstance(fps, Link) else fps or 24.0
        assert parts["fps"] == expected_fps
        expected_images = _images()[:, :, 1:2, :] if images == "edited" else _images()
        np.testing.assert_array_equal(parts["images"], expected_images.astype(np.float32))
        if images == "edited":
            assert isinstance(passed.resolve()["components"]["images"], EditedImage)
        assert effective_video_facts(passed.resolve())["duration"] == Fraction(2) / Fraction(
            expected_fps
        )
        assert list(output.iterdir()) == []

    asyncio.run(scenario())


def test_h264_create_encodes_then_extracts_real_components() -> None:
    images = np.zeros((3, 16, 16, 3), dtype=np.float32)
    images[0, 2:6, 2:6, 0] = 1.0
    images[1, 6:10, 6:10, 1] = 1.0
    images[2, 10:14, 10:14, 2] = 1.0
    video = CreateVideo.execute(images=images, fps=Fraction(30_000, 1_001), codec="h264")["video"]
    assert "components" not in video
    assert video["probe"]["container"] == "mkv"
    assert video["probe"]["video_codec"] == "h264"
    result = disassemble_video(video)
    decoded = result["images"]
    assert isinstance(decoded, np.ndarray)
    assert decoded.shape == (3, 16, 16, 3)
    assert result["audio"] is None
    assert result["fps"] == float(Fraction(2997, 100))
    assert result["bit_depth"] == 8
    assert result["color_space"] == "sRGB"
    expected = io.BytesIO()
    with av.open(expected, mode="w", format="matroska") as output:
        stream = output.add_stream("libx264", rate=Fraction(2997, 100))
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        stream.codec_context.color_primaries = 1
        stream.codec_context.color_trc = 13
        stream.codec_context.colorspace = 1
        stream.codec_context.color_range = 1
        for samples in images:
            frame = av.VideoFrame.from_ndarray(
                np.clip(samples * 255, 0, 255).astype(np.uint8), format="rgb24"
            ).reformat(format="yuv420p", dst_colorspace=1)
            frame.color_primaries = 1
            frame.color_trc = 13
            frame.colorspace = 1
            frame.color_range = 1
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    np.testing.assert_array_equal(
        decoded, disassemble_video(video_from_source(expected.getvalue()))["images"]
    )
    for index, channel in enumerate((0, 1, 2)):
        means = decoded[index].mean(axis=(0, 1))
        assert int(np.argmax(means)) == channel


class ComponentSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="video-components-public.source",
            body=(
                Output("images", _IMAGE),
                Output("edited_images", _IMAGE),
                Output("audio", _AUDIO),
                Output("fps", _FLOAT),
                Output("bit_depth", _COMBO),
                Output("color_space", _COMBO),
            ),
        )

    @classmethod
    def execute(cls) -> dict[str, object]:
        return cls.outputs(
            images=_images(),
            edited_images=edited_image_from_array(_images().astype(np.float32)).with_edit(
                {"op": "crop", "x": 1, "y": 0, "width": 1, "height": 2}
            ),
            audio=_audio(),
            fps=float(Fraction(30_000, 1_001)),
            bit_depth="auto",
            color_space="sRGB",
        )


class ComponentConsumer(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="video-components-public.consumer",
            body=(
                Input("images", _IMAGE),
                Input("audio", _AUDIO),
                Input("fps", _FLOAT),
                Input("bit_depth", _COMBO),
                Input("color_space", _COMBO),
                Output("summary", _STRING),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        images: object,
        audio: object,
        fps: object,
        bit_depth: object,
        color_space: object,
    ) -> dict[str, object]:
        _assert_components(
            images,
            audio,
            fps,
            bit_depth,
            color_space,
            image_dtype=np.dtype(np.float32),
        )
        return cls.outputs(summary="components-preserved")


class ConcatenateSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="video-components-public.concatenate-source",
            body=(
                Output("first", TypeExpr.list_of(_VIDEO)),
                Output("second", TypeExpr.list_of(_VIDEO)),
                Output("replacement", _AUDIO),
                Output("expected_with_audio", _VIDEO),
                Output("expected_without_audio", _VIDEO),
            ),
        )

    @classmethod
    def execute(cls) -> dict[str, object]:
        replacement = {
            "waveform": np.tile(
                np.array([[[0.125, -0.25, 0.375, -0.5]]], dtype=np.float64), (1, 1, 6_000)
            ),
            "sample_rate": 48_000,
        }

        def video(colors: list[tuple[float, float, float]]) -> object:
            images = np.asarray([np.full((2, 2, 3), color, dtype=np.float32) for color in colors])
            return CreateVideo.execute(images=images, fps=12.0, codec="none")["video"]

        first = [
            video([(1.0, 0.0, 0.0)]),
            video([(0.0, 1.0, 0.0)] * 2),
        ]
        second = [video([(0.0, 0.0, 1.0)] * 3)]
        ordered = [*first, *second]
        return cls.outputs(
            first=first,
            second=second,
            replacement=replacement,
            expected_with_audio=concatenate_video(ordered, complete_audio=replacement),
            expected_without_audio=concatenate_video(ordered),
        )


class ConcatenateConsumer(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="video-components-public.concatenate-consumer",
            body=(
                Input("video", _VIDEO),
                Input("expected", _VIDEO),
                Output("summary", _STRING),
            ),
        )

    @classmethod
    def execute(cls, *, video: object, expected: object) -> dict[str, object]:
        components = disassemble_video(video)
        expected_components = disassemble_video(expected)
        images = components["images"]
        expected_images = expected_components["images"]
        assert isinstance(images, np.ndarray)
        assert isinstance(expected_images, np.ndarray)
        assert images.shape == (6, 2, 2, 3)
        np.testing.assert_array_equal(images, expected_images)
        assert components["fps"] == 12.0
        facts = effective_video_facts(video)
        assert facts["frame_count"] == effective_video_facts(expected)["frame_count"]
        assert facts["duration"] == effective_video_facts(expected)["duration"]
        audio = components["audio"]
        expected_audio = expected_components["audio"]
        if expected_audio is None:
            assert audio is None
            return cls.outputs(summary="concatenated-in-document-order")
        assert isinstance(audio, Mapping)
        assert isinstance(expected_audio, Mapping)
        assert audio["sample_rate"] == expected_audio["sample_rate"] == 48_000
        source = audio["source"]
        expected_source = expected_audio["source"]
        assert isinstance(source, Mapping)
        assert isinstance(expected_source, Mapping)
        np.testing.assert_array_equal(source["pcm"], expected_source["pcm"])
        return cls.outputs(summary="concatenated-in-document-order")


@pytest.mark.parametrize("in_process", (True, False))
def test_native_concatenate_video_cross_public_hosts_twice(
    tmp_path: Path, in_process: bool
) -> None:
    async def scenario() -> None:
        package = Path(__file__).resolve().parents[1]
        checkout = package.parents[1]
        native = package / "dinkster-pack.toml"
        native_bytes = native.read_bytes()
        module = "video_components_concat_fixture"
        (tmp_path / f"{module}.py").write_text(
            "from pathlib import Path\n"
            "import dinkster_media.video.video_components as native\n"
            "from test_video_components import (\n"
            "    ComponentConsumer, ComponentSource, ConcatenateConsumer, ConcatenateSource,\n"
            ")\n"
            "assert Path(native.__file__).resolve() == "
            f"Path({str(package / 'src/dinkster_media/video/video_components.py')!r})\n"
            "from video_pack_fixtures import register_video_types\n"
            "NODES = (ComponentSource, ComponentConsumer, "
            "ConcatenateSource, ConcatenateConsumer)\n",
            encoding="ascii",
        )
        fixture = tmp_path / "video-components-public-dinkster-pack.toml"
        fixture.write_text(
            "[pack]\n"
            'name = "video-components-public-fixture"\n'
            'publisher = "dinkster"\n'
            'namespaces = ["video-components-public"]\n\n'
            '[pack.dependencies]\ndinkster-media = ">=0.0.1"\n'
            "[pack.entry]\n"
            f'nodes = "{module}:NODES"\n'
            f'types = "{module}:register_video_types"\n',
            encoding="ascii",
        )
        paths = (
            tmp_path,
            package / "tests",
            checkout / "src",
            *sorted(checkout.glob("packages/*/src")),
        )
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        composer = ServingComposer(
            cache_mode="layered",
            cache_dir=tmp_path / "cache",
            worker_env={
                "CUDA_VISIBLE_DEVICES": CPU_CUDA_VISIBLE_DEVICES,
                "DINKSTER_ACCELERATOR": "cpu",
                "DINKSTER_PACK_SCRATCH": str(scratch),
                "PYTHONPATH": os.pathsep.join(map(str, paths)),
            },
        )
        try:
            await compose_video_packs(
                composer,
                native,
                fixture,
                in_process=in_process,
                worker_group="video-components-public",
            )
            graph = Graph(
                nodes={
                    "source": GraphNode("video-components-public.concatenate-source"),
                    "concatenate_with_audio": GraphNode(
                        "dinkster.video.concatenate_video",
                        {
                            "videos.video2": Link("source", "first"),
                            "videos.video0": Link("source", "second"),
                            "complete_audio": Link("source", "replacement"),
                        },
                    ),
                    "concatenate_without_audio": GraphNode(
                        "dinkster.video.concatenate_video",
                        {
                            "videos.video2": Link("source", "first"),
                            "videos.video0": Link("source", "second"),
                        },
                    ),
                    "with_audio": GraphNode(
                        "video-components-public.concatenate-consumer",
                        {
                            "video": Link("concatenate_with_audio", "video"),
                            "expected": Link("source", "expected_with_audio"),
                        },
                    ),
                    "without_audio": GraphNode(
                        "video-components-public.concatenate-consumer",
                        {
                            "video": Link("concatenate_without_audio", "video"),
                            "expected": Link("source", "expected_without_audio"),
                        },
                    ),
                }
            )
            engine = composer.composition.make_engine(lambda _event: None)
            for attempt in range(2):
                result = await engine.run(graph, ["with_audio", "without_audio"])
                assert (
                    result.outputs["with_audio"]["summary"].resolve()
                    == "concatenated-in-document-order"
                )
                assert (
                    result.outputs["without_audio"]["summary"].resolve()
                    == "concatenated-in-document-order"
                )
                assert set(result.cached) == (set() if attempt == 0 else set(graph.nodes))
        finally:
            await composer.close()
        assert native.read_bytes() == native_bytes

    asyncio.run(scenario())
