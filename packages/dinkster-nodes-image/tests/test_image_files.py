"""Image file nodes preserve pixels, ordering and mounted export names."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from dinkster_api.v1 import Record
from dinkster_assets import MountDef, MountTable
from dinkster_image.image_files import LoadImage, LoadImages, SaveAnimatedImage, SaveImage
from dinkster_schema.reporting import capture_saved_artifacts
from PIL import Image


@pytest.fixture(autouse=True)
def _invocation_artifacts() -> Iterator[None]:
    with capture_saved_artifacts():
        yield


def _mount(root: Path, monkeypatch: pytest.MonkeyPatch) -> MountTable:
    snapshot = root / "mounts.json"
    table = MountTable(snapshot, index_root=root / "index")
    table.add(MountDef("images", root, mode="readwrite", kind="media/image"))
    table.scan("images")
    table.select_output_mount("images")
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    return table


def test_load_image_returns_rgb_and_selected_mask() -> None:
    rgba = torch.tensor([[[[0.1, 0.6, 0.8, 0.25], [0.9, 0.3, 0.2, 0.75]]]])
    for channel, expected in (
        ("alpha", 1 - rgba[..., 3]),
        ("red", rgba[..., 0]),
        ("green", rgba[..., 1]),
        ("blue", rgba[..., 2]),
    ):
        result = LoadImage.execute(image=rgba, mask_from=channel)
        torch.testing.assert_close(result["images"], rgba[..., :3])
        torch.testing.assert_close(result["mask"], expected)


def test_load_images_reads_current_place_and_applies_folder_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Image.new("RGB", (3, 2), (23, 81, 219)).save(tmp_path / "b.png")
    Image.new("RGB", (5, 4), (191, 37, 11)).save(tmp_path / "a.png")
    child = tmp_path / "child"
    child.mkdir()
    Image.new("RGB", (2, 7), (61, 149, 7)).save(child / "c.png")
    _mount(tmp_path, monkeypatch)
    result = LoadImages.execute(place="mounts/images", start=1, limit=1)
    assert result["file_names"] == ["b.png"]
    np.testing.assert_array_equal(
        result["images"][0][0].numpy() * 255, np.full((2, 3, 3), (23, 81, 219))
    )
    recursive = LoadImages.execute(place="mounts/images", include_subfolders=True)
    assert recursive["file_names"] == ["a.png", "b.png", "c.png"]


def test_save_image_writes_formats_names_metadata_and_captions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mount(tmp_path, monkeypatch)
    pixels = torch.tensor([[[[0.2, 0.6, 0.9], [0.8, 0.1, 0.4]]]])
    for format in ("png", "jpeg", "webp", "avif", "exr"):
        result = SaveImage.execute(
            images=pixels,
            format=Record(format, {}),
            filename_prefix=format,
            digits=3,
            counter="before the name",
            captions=["a caption"],
            workflow=False,
        )
        assert result["images"] is pixels
        path = tmp_path / f"001_{format}.{format}"
        assert path.is_file()
        assert path.with_suffix(".txt").read_text() == "a caption"
        if format == "png":
            with Image.open(path) as saved:
                np.testing.assert_array_equal(np.array(saved), [[[51, 153, 229], [204, 25, 102]]])
        if format == "exr":
            continue
        with Image.open(path) as saved:
            assert saved.format == format.upper()
    SaveImage.execute(
        images=pixels,
        format=Record("png", {}),
        filename_prefix="copy",
        file_names=["original.webp"],
        workflow=False,
    )
    assert (tmp_path / "original_00001.png").is_file()


def test_save_animated_image_keeps_frame_order_timing_and_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mount(tmp_path, monkeypatch)
    frames = torch.tensor([[[[1.0, 0.0, 0.0]]], [[[0.0, 1.0, 0.0]]], [[[0.0, 0.0, 1.0]]]])
    for format in ("webp", "png", "gif"):
        SaveAnimatedImage.execute(
            images=frames, format=Record(format, {}), fps=5, loop=2, filename_prefix=format
        )
        with Image.open(tmp_path / f"{format}_00001.{format}") as saved:
            assert saved.n_frames == 3
            assert saved.info["loop"] == 2
            for index, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
                saved.seek(index)
                assert saved.convert("RGB").getpixel((0, 0)) == color
                if format != "webp":
                    assert saved.info["duration"] == 200
