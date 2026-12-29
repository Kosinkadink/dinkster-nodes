"""LoadVideo admits indexed video assets without copying their source bytes."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from dinkster_api.v1 import (
    AssetError,
    AssetIntegrityError,
    AssetRef,
    Record,
    disassemble_video,
    image_input,
)
from dinkster_assets import LocalAssetRef, MountDef, MountTable, digest_file
from dinkster_schema.execution import use_needed_outputs
from dinkster_values import video_source
from dinkster_video.video_load import LoadVideo


def _frames() -> np.ndarray:
    return np.array(
        [
            [
                [[3, 17, 29], [41, 53, 67], [71, 83, 97]],
                [[101, 113, 127], [131, 149, 157], [163, 173, 181]],
            ],
            [
                [[191, 199, 211], [223, 227, 229], [233, 239, 241]],
                [[251, 2, 5], [7, 11, 13], [19, 23, 31]],
            ],
        ],
        dtype=np.uint8,
    )


def _write_clip(path: Path) -> tuple[bytes, np.ndarray]:
    frames = _frames()
    with av.open(path, "w") as container:
        stream = container.add_stream("huffyuv", rate=Fraction(30_000, 1_001))
        stream.width = frames.shape[2]
        stream.height = frames.shape[1]
        stream.pix_fmt = "rgb24"
        for pixels in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path.read_bytes(), frames


def _asset(
    tmp_path: Path, *, indexed: bool
) -> tuple[MountTable, AssetRef | LocalAssetRef, bytes, np.ndarray]:
    source = tmp_path / "source"
    source.mkdir()
    path = source / "asymmetric.avi"
    original, frames = _write_clip(path)
    table = MountTable(tmp_path / "mounts.json", index_root=tmp_path / "index")
    table.add(MountDef(id="video", path=source), kind="media/video")
    if indexed:
        table.scan("video")
    asset = table.bind_name(path.name, "media/video")
    assert isinstance(asset, AssetRef if indexed else LocalAssetRef)
    return table, asset, original, frames


def _decoded_pixels(video: object) -> np.ndarray:
    source = video_source(video)
    with source.open() as handle, av.open(handle) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])


def test_load_video_admits_granted_sources_without_copying_and_rejects_untrusted_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table, local, original, expected = _asset(tmp_path, indexed=False)
    path = tmp_path / "source" / "asymmetric.avi"
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
    monkeypatch.setenv("DINKSTER_PACK_SCRATCH", str(tmp_path / "scratch"))

    with pytest.raises(AssetError, match="must be indexed"):
        LoadVideo.execute(file=local)
    with pytest.raises(TypeError, match="AssetRef or LocalAssetRef"):
        LoadVideo.execute(file=path)
    with pytest.raises(TypeError, match="AssetRef or LocalAssetRef"):
        LoadVideo.execute(file=str(path))

    table.scan("video")
    selected = table.bind_name(path.name, "media/video")
    assert isinstance(selected, AssetRef)
    loaded_from_local = LoadVideo.execute(file=local)["video"]
    loaded = LoadVideo.execute(file=selected)["video"]
    assert LoadVideo.execute(file=selected, frames=Record("off", {}))["video"] == loaded
    assert LoadVideo.execute(file=loaded)["video"] == loaded
    assert video_source(loaded_from_local).digest == selected.digest
    source = video_source(loaded)
    assert isinstance(source, AssetRef)
    assert source.digest == digest_file(path)
    assert source.local_path() == path
    assert source.read_bytes() == original
    np.testing.assert_array_equal(_decoded_pixels(loaded), expected)
    assert loaded["probe"]["fps"] == Fraction(30_000, 1_001)
    assert loaded["probe"]["width"] == 3
    assert loaded["probe"]["height"] == 2
    assert loaded["probe"]["frame_count"] == 2
    assert not (tmp_path / "vault").exists()
    assert not (tmp_path / "scratch").exists()
    assert path.read_bytes() == original

    extracted = LoadVideo.execute(file=selected, frames=Record("on", {"start_frame": 1}))
    np.testing.assert_array_equal(
        image_input(extracted["frames"]["images"]), expected[1:].astype(np.float32) / 255
    )
    np.testing.assert_array_equal(disassemble_video(extracted["video"])["images"], expected[1:])
    with use_needed_outputs(("video", "frames.fps", "frames.frame_count")):
        metadata = LoadVideo.execute(file=selected, frames=Record("on", {"frame_count": 1}))
    assert set(metadata["frames"]) == {"fps", "frame_count"}
    assert metadata["frames"]["frame_count"] == 1

    with av.open(path) as container:
        ffmpeg_expected = (
            np.stack(
                [
                    frame.to_ndarray(format="rgba64le")[..., :3]
                    for frame in container.decode(video=0)
                ]
            ).astype(np.float32)
            / 65535
        )
    assert not np.array_equal(ffmpeg_expected, expected.astype(np.float32) / 255)
    ffmpeg_frames = LoadVideo.execute(
        file=selected, frames=Record("on", {"method": "bicubic (ffmpeg)"})
    )
    np.testing.assert_array_equal(image_input(ffmpeg_frames["frames"]["images"]), ffmpeg_expected)
    np.testing.assert_array_equal(
        image_input(disassemble_video(ffmpeg_frames["video"])["images"]), ffmpeg_expected
    )

    path.write_bytes(original + b"changed")
    with pytest.raises(AssetIntegrityError):
        LoadVideo.execute(file=selected)


def test_vhs_import_keeps_wired_window_and_consumers() -> None:
    from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
    from dinkster_schema import build_schemas
    from dinkster_video import NODES

    inputs = {
        "force_rate": "fps",
        "custom_width": "width",
        "custom_height": "height",
        "skip_first_frames": "start_frame",
        "frame_load_cap": "frame_count",
        "select_every_nth": "pick.nth",
        "vae": "load_as.vae",
    }
    outputs = {
        "IMAGE": "frames.load_as.latent",
        "audio": "frames.audio",
        "frame_count": "frames.frame_count",
        "video_info": "video",
    }
    graph = Graph(
        {
            "load": GraphNode("VHS_LoadVideo", {key: Link(key, "value") for key in inputs}),
            "use": GraphNode("Consumer", {key: Link("load", key) for key in outputs}),
        }
    )
    nodes = migrate_node_replacements(graph, build_schemas(NODES)).nodes
    assert nodes["load"].slot_variants["frames.pick"] == "every-nth"
    assert nodes["load"].slot_variants["frames.load_as"] == "latent"
    for old, new in inputs.items():
        assert nodes["load"].inputs["frames." + new] == Link(old, "value")
    assert nodes["use"].inputs == {old: Link("load", new) for old, new in outputs.items()}


@pytest.mark.parametrize(
    "source,start",
    [
        ("VHS_LoadVideo", 0),
        ("VHS_LoadVideoPath", 0),
        ("VHS_LoadVideoFFmpeg", 0),
        ("VHS_LoadVideoFFmpeg", 0.5),
        ("VHS_LoadVideoFFmpegPath", 0),
        ("VHS_LoadVideoFFmpegPath", 0.5),
    ],
)
@pytest.mark.parametrize("width", [None, 0, 34, "wired"])
def test_video_import_preserves_model_fit(
    source: str, start: float, width: int | str | None
) -> None:
    from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
    from dinkster_schema import build_schemas
    from dinkster_video import NODES

    schemas = build_schemas(NODES)
    for saved, expected in (
        (None, "AnimateDiff"),
        ("None", "nothing"),
        ("AnimateDiff", "AnimateDiff"),
        ("Mochi", "Mochi"),
        ("LTXV", "LTXV"),
        ("Hunyuan", "Hunyuan"),
        ("Cosmos", "Cosmos"),
        ("Wan", "Wan"),
        ("H3", "MiniMax H3"),
        ("external model", None),
        (Link("format", "value"), None),
    ):
        original = GraphNode(
            source,
            {
                "video": "clip.mp4",
                "start_time": start,
                **(
                    {"custom_width": Link("width", "INT") if width == "wired" else width}
                    if width is not None
                    else {}
                ),
                "frame_load_cap": 19,
                "select_every_nth": 3,
                **({"format": saved} if saved is not None else {}),
            },
        )
        migrated = migrate_node_replacements(Graph({"load": original}), schemas)
        if expected is None or ("FFmpeg" in source and width == "wired" and saved != "None"):
            assert migrated.nodes["load"] == original
            continue
        assert migrated.nodes["load"].node_type == "dinkster.video.load_video"
        if "FFmpeg" in source and start:
            frames = next(
                node
                for node in migrated.nodes.values()
                if node.node_type == "dinkster.video.get_video_frames"
            )
            prefix = ""
        else:
            frames = migrated.nodes["load"]
            prefix = "frames."
        if "FFmpeg" in source and (not width or width == "wired"):
            assert frames.slot_variants[prefix + "fit_to"] == "custom"
            assert frames.inputs[prefix + "fit_to.size_multiple"] == 1
            step, extra = {
                "nothing": (1, 0),
                "AnimateDiff": (1, 0),
                "Mochi": (6, 1),
                "LTXV": (8, 1),
                "Hunyuan": (4, 1),
                "Cosmos": (8, 1),
                "Wan": (4, 1),
                "MiniMax H3": (17, 5),
            }[expected]
            assert frames.inputs[prefix + "fit_to.frame_step"] == step
            assert frames.inputs[prefix + "fit_to.frame_extra"] == extra
        else:
            assert frames.slot_variants[prefix + "fit_to"] == expected
        if width is not None:
            assert frames.inputs[prefix + "width"] == (
                Link("width", "INT") if width == "wired" else width
            )
        assert frames.inputs[prefix + "frame_count"] == 19
        assert frames.inputs[prefix + "method"] == (
            "bicubic (ffmpeg)" if "FFmpeg" in source else "lanczos"
        )
        if "FFmpeg" not in source:
            assert frames.slot_variants[prefix + "pick"] == "every-nth"
            assert frames.inputs[prefix + "pick.nth"] == 3
