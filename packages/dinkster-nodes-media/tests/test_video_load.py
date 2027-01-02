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
from dinkster_media.video.video_load_preview import LoadVideoPreview
from dinkster_schema.execution import use_needed_outputs
from dinkster_values import video_source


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
        LoadVideoPreview.execute(file=local)
    with pytest.raises(TypeError, match="AssetRef or LocalAssetRef"):
        LoadVideoPreview.execute(file=path)
    with pytest.raises(TypeError, match="AssetRef or LocalAssetRef"):
        LoadVideoPreview.execute(file=str(path))

    table.scan("video")
    selected = table.bind_name(path.name, "media/video")
    assert isinstance(selected, AssetRef)
    with use_needed_outputs(("video",)):
        loaded_from_local = LoadVideoPreview.execute(file=local)["video"]
        loaded = LoadVideoPreview.execute(file=selected)["video"]
        assert LoadVideoPreview.execute(file=selected, frames=Record("off", {}))["video"] == loaded
        assert LoadVideoPreview.execute(file=loaded)["video"] == loaded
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

    extracted = LoadVideoPreview.execute(file=selected, frames=Record("window", {"start_frame": 1}))
    np.testing.assert_array_equal(
        image_input(extracted["frames"]["images"]), expected[1:].astype(np.float32) / 255
    )
    np.testing.assert_array_equal(disassemble_video(extracted["video"])["images"], expected[1:])
    with use_needed_outputs(("video", "frames.fps", "frames.frame_count")):
        metadata = LoadVideoPreview.execute(
            file=selected, frames=Record("window", {"frame_count": 1})
        )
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
    ffmpeg_frames = LoadVideoPreview.execute(
        file=selected, frames=Record("on", {"method": "bicubic (ffmpeg)"})
    )
    np.testing.assert_array_equal(image_input(ffmpeg_frames["frames"]["images"]), ffmpeg_expected)
    np.testing.assert_array_equal(
        image_input(disassemble_video(ffmpeg_frames["video"])["images"]), ffmpeg_expected
    )

    path.write_bytes(original + b"changed")
    with pytest.raises(AssetIntegrityError):
        LoadVideoPreview.execute(file=selected)


def test_video_imports_share_one_loader_and_preserve_connections() -> None:
    from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
    from dinkster_media.video import NODES
    from dinkster_schema import build_schemas

    schemas = build_schemas(NODES)
    loader = "dinkster.video.load_video_preview"
    assert {"dinkster.video.load_video", "dinkster.video.get_video_frames"}.isdisjoint(schemas)
    graph = Graph(
        {
            "clip": GraphNode("LoadVideo", {"file": "clip.mp4"}),
            "frames": GraphNode(
                "dinkster.video.get_video_frames",
                {"video": Link("clip", "VIDEO")},
                slot_variants={"fit_to": "MiniMax H3", "pick": "every-frame", "load_as": "images"},
            ),
            "vhs": GraphNode(
                "VHS_LoadVideoFFmpeg",
                {
                    "video": "second.mp4",
                    "start_time": Link("offset", "FLOAT"),
                    "vae": Link("encoder", "VAE"),
                    "frame_load_cap": 17,
                    "format": "H3",
                },
            ),
            "sink": GraphNode(
                "test.sink",
                {
                    "image": Link("frames", "images"),
                    "latent": Link("vhs", "IMAGE"),
                    "video": Link("vhs", "video_info"),
                    "audio": Link("vhs", "audio"),
                },
            ),
        }
    )
    nodes = migrate_node_replacements(graph, schemas).nodes
    assert all(nodes[key].node_type == loader for key in ("clip", "frames", "vhs"))
    assert nodes["frames"].inputs["file"] == Link("clip", "video")
    assert nodes["frames"].slot_variants["frames.fit_to"] == "MiniMax H3"
    assert nodes["vhs"].inputs["unit.start_time"] == Link("offset", "FLOAT")
    assert nodes["vhs"].inputs["frames.load_as.vae"] == Link("encoder", "VAE")
    assert nodes["sink"].inputs == {
        "image": Link("frames", "frames.images"),
        "latent": Link("vhs", "frames.load_as.latent"),
        "video": Link("vhs", "video"),
        "audio": Link("vhs", "frames.audio"),
    }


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
    from dinkster_media.video import NODES
    from dinkster_schema import build_schemas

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
        assert len(migrated.nodes) == 1
        frames = migrated.nodes["load"]
        assert frames.node_type == "dinkster.video.load_video_preview"
        assert frames.slot_variants["frames"] == "window"
        if "FFmpeg" in source:
            assert frames.inputs["unit.start_time"] == start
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
