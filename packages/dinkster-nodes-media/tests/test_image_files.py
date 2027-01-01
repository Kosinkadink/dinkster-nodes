"""Image file nodes preserve pixels, ordering and mounted export names."""

import asyncio
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    AssetRef,
    ExportSnapshot,
    Input,
    Members,
    Node,
    NodeSchema,
    Output,
    Record,
    SlotValue,
    TypeExpr,
    annotate_image,
    edited_image_from_array,
    media_semantics,
)
from dinkster_assets import MountDef, MountTable, digest_file
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, ExecutionRuntime
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_media.image import register_types
from dinkster_media.image.image_files import LoadImage, LoadImages, SaveImage
from dinkster_media.image.paste import CompositeImages
from dinkster_media.image.ported.compositing import JoinImageWithAlpha
from dinkster_media.image.size import ImageInfo
from dinkster_memory import GovernorReservationService, MemoryGovernor
from dinkster_protocol import use_export_snapshot
from dinkster_schema import build_node_types, build_schemas
from dinkster_schema.execution import use_needed_outputs
from dinkster_schema.reporting import capture_saved_artifacts
from dinkster_values import ASSET_TYPE, TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker
from dinkster_workers.saved_artifacts import SavedArtifactAuthority
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tests.lanczos import lanczos_pixels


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


def test_load_image_keeps_alpha_independent_of_selected_mask(tmp_path: Path) -> None:
    path = tmp_path / "transparent.png"
    pixels = np.array([[[251, 17, 39, 0], [23, 81, 191, 128], [5, 11, 7, 255]]], dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    asset = AssetRef(
        digest_file(path),
        path.name,
        path.stat().st_size,
        resolver=SimpleNamespace(resolve=lambda _digest: path),
    )
    loaded = LoadImage.execute(image=asset)
    rgba = torch.from_numpy(pixels[None]).float() / 255
    torch.testing.assert_close(loaded["images"], rgba)
    torch.testing.assert_close(loaded["mask"], 1 - rgba[..., 3])
    color = {"primaries": 9, "transfer": 16, "matrix": 0, "range": 2}
    wired = annotate_image(loaded["images"], color=color)
    for channel, expected in (
        ("alpha", 1 - rgba[..., 3]),
        ("red", rgba[..., 0]),
        ("green", rgba[..., 1]),
        ("blue", rgba[..., 2]),
    ):
        for mode, pixels_out in (("Keep source alpha", rgba), ("RGB only", rgba[..., :3])):
            result = LoadImage.execute(image=wired, mask_from=channel, channels=mode)
            torch.testing.assert_close(result["images"], pixels_out)
            assert media_semantics(result["images"])["color"] == color
            torch.testing.assert_close(result["mask"], expected)


@pytest.mark.parametrize(
    ("high_bit", "color"),
    (
        (False, None),
        (True, None),
        (False, (1, 13)),
        (False, (2, 2)),
        (False, (9, 14)),
        (False, (9, 16)),
        (False, (9, 18)),
    ),
)
@pytest.mark.parametrize("batch", (False, True))
def test_storage_load_save_keeps_eight_bit_levels_and_protects_high_bit_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    high_bit: bool,
    color: tuple[int, int] | None,
    batch: bool,
) -> None:
    levels = np.arange(256, dtype=np.uint8)
    original = np.stack((levels, levels[::-1], np.roll(levels, 37)), axis=-1)[None]
    path = tmp_path / "levels.png"
    if high_bit:
        original = original.astype(np.uint16) * 251
        assert cv2.imwrite(str(path), original[..., ::-1])
    else:
        metadata = PngInfo()
        if color is not None:
            metadata.add(b"cICP", bytes([*color, 0, 1]))
        Image.fromarray(original).save(path, pnginfo=metadata)
    _mount(tmp_path, monkeypatch)
    protected = high_bit or color not in (None, (1, 13))
    expected_pixels = original.astype(np.float32) / (65535 if high_bit else 255)
    expected_saved = np.rint(expected_pixels * 255).astype(np.uint8)
    asset = AssetRef(
        digest_file(path),
        path.name,
        path.stat().st_size,
        resolver=SimpleNamespace(resolve=lambda _digest: path),
    )

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.image-file", body=(Output("file", TypeExpr.concrete(ASSET_TYPE)),)
            )

        @classmethod
        def execute(cls):
            return cls.outputs(file=asset)

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        nodes = (Source, LoadImage, LoadImages, SaveImage)
        worker = InProcessWorker(
            build_node_types(nodes),
            registry,
            reservations=GovernorReservationService(MemoryGovernor({"ram": 1024 * 1024})),
        )

        async def validate_saved(node_id, claims, started_at_ns):
            return SavedArtifactAuthority(tmp_path / "mounts.json").capture_mounted(
                claims, node_id, started_at_ns
            )

        runtime = ExecutionRuntime(worker=worker, validate_saved_artifacts=validate_saved)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
            pin_execution=lambda: runtime,
        )
        full_precision = None
        full_saved = None
        output = "load_as.images" if batch else "images"
        for compact in (False, True):
            graph = Graph(
                {
                    "source": GraphNode("test.image-file"),
                    "load": GraphNode(
                        "dinkster.image.load_images",
                        {"place": "mounts/images", "limit": 1},
                        slot_variants={"load_as": "batch", "pick": "every-file"},
                    )
                    if batch
                    else GraphNode(
                        "dinkster.image.load_image",
                        {
                            "image": Link("source", "file"),
                        },
                    ),
                    "save": GraphNode(
                        "dinkster.image.save_image",
                        {
                            "images": Link("load", output),
                            "filename_prefix": f"roundtrip-{compact}",
                        },
                        slot_variants={"format": "png", "images": "one"},
                    ),
                }
            )
            result = await engine.run(graph, ["load", "save"], image_storage_float16=compact)
            assert not result.diagnostics, result.diagnostics
            assert result.outputs["load"][output].meta.get("storage_dtype") == (
                "fp16" if compact and not protected else "fp32"
            )
            pixels = result.outputs["load"][output].resolve()
            if color is not None:
                assert media_semantics(pixels)["color"] == {
                    "primaries": color[0],
                    "transfer": color[1],
                    "matrix": 0,
                    "range": 2,
                }
            if protected:
                if not compact:
                    full_precision = np.asarray(pixels).copy()
                np.testing.assert_array_equal(pixels, full_precision)
            with Image.open(tmp_path / f"roundtrip-{compact}_00001.png") as saved:
                if not compact:
                    full_saved = np.asarray(saved).copy()
                np.testing.assert_array_equal(
                    np.asarray(saved), full_saved if protected else expected_saved
                )

    asyncio.run(scenario())


def test_repeated_small_blends_keep_the_measured_storage_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mount(tmp_path, monkeypatch)
    levels = np.arange(256, dtype=np.float32) / 255
    pixels = np.broadcast_to(
        np.stack((levels, levels[::-1], np.roll(levels, 73)), axis=-1), (1, 64, 256, 3)
    ).copy()

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.blend-source",
                body=(
                    Output("image", TypeExpr.concrete("IMAGE"), preserve_precision=False),
                    Output("white", TypeExpr.concrete("IMAGE"), preserve_precision=False),
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(image=pixels.copy(), white=np.ones_like(pixels))

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        classes = (Source, CompositeImages, SaveImage)
        worker = InProcessWorker(
            build_node_types(classes),
            registry,
            reservations=GovernorReservationService(MemoryGovernor({"ram": 128 * 1024**2})),
        )

        async def validate_saved(node_id, claims, started_at_ns):
            return SavedArtifactAuthority(tmp_path / "mounts.json").capture_mounted(
                claims, node_id, started_at_ns
            )

        engine = Engine(
            schemas=build_schemas(classes),
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
            pin_execution=lambda: ExecutionRuntime(
                worker=worker, validate_saved_artifacts=validate_saved
            ),
        )
        nodes = {"source": GraphNode("test.blend-source")}
        previous = Link("source", "image")
        for index in range(128):
            key = f"blend-{index}"
            nodes[key] = GraphNode(
                "dinkster.image.composite_images",
                {
                    "background": previous,
                    "foreground": Link("source", "white"),
                    "opacity": 0.0002,
                    "blend_mode": "normal",
                },
                slot_variants={"at": "position"},
            )
            previous = Link(key, "image")
        saved_pixels = []
        for compact in (False, True):
            graph = Graph(
                {
                    **nodes,
                    "save": GraphNode(
                        "dinkster.image.save_image",
                        {"images": previous, "filename_prefix": f"blends-{compact}"},
                        slot_variants={"format": "png", "images": "one"},
                    ),
                }
            )
            result = await engine.run(graph, [key, "save"], image_storage_float16=compact)
            assert not result.diagnostics, result.diagnostics
            assert result.outputs[key]["image"].meta.get("storage_dtype") == (
                "fp16" if compact else "fp32"
            )
            with Image.open(tmp_path / f"blends-{compact}_00001.png") as saved:
                saved_pixels.append(np.asarray(saved).astype(np.int16))
        full, reduced = saved_pixels
        expected = np.rint((1 - (1 - pixels.astype(np.float64)) * 0.9998**128) * 255)
        np.testing.assert_array_equal(full, expected[0])
        assert full[0, 128, 0] == 131
        assert reduced[0, 128, 0] == 128
        assert np.abs(full - reduced).max() == 4

    asyncio.run(scenario())


def test_single_and_folder_loads_budget_decoder_separately_from_retained_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_media.image import image_batch_loading
    from dinkster_pack_helpers import image_file_tools

    monkeypatch.setattr(image_file_tools, "IMAGE_WORKING_SET_LIMIT_BYTES", 6 * 1024**2)
    monkeypatch.setattr(image_batch_loading, "IMAGE_WORKING_SET_LIMIT_BYTES", 6 * 1024**2)
    for name in ("a.png", "b.png"):
        Image.new("RGBA", (384, 216), (12, 34, 56, 77)).save(tmp_path / name)
    table = _mount(tmp_path, monkeypatch)
    single = LoadImage.execute(image=table.ref("mounts/images/a.png"))
    listed = LoadImages.execute(place="mounts/images", limit=1)["load_as"]
    batch = Record("batch", {})
    grouped = LoadImages.execute(place="mounts/images", limit=1, load_as=batch)["load_as"]
    for images, masks in (
        (single["images"], single["mask"]),
        (listed["images"][0], listed["masks"][0]),
        (grouped["images"], grouped["masks"]),
    ):
        torch.testing.assert_close(images[0, -1, -1], torch.tensor([12, 34, 56, 77]) / 255)
        assert masks[0, -1, -1].item() == pytest.approx(1 - 77 / 255)
    with pytest.raises(ValueError, match="batch exceeds"):
        LoadImages.execute(place="mounts/images", load_as=batch)

    monkeypatch.setattr(image_file_tools, "IMAGE_WORKING_SET_LIMIT_BYTES", 256 * 1024)
    monkeypatch.setattr(image_batch_loading, "IMAGE_WORKING_SET_LIMIT_BYTES", 256 * 1024)
    frames = [Image.new("RGB", (32, 16), (index * 7, 41, 97)) for index in range(24)]
    for name, count in (("short.gif", 2), ("long.gif", 24)):
        frames[0].save(tmp_path / name, save_all=True, append_images=frames[1:count], duration=100)
    table.scan("images")
    short = LoadImage.execute(image=table.ref("mounts/images/short.gif"))["images"]
    assert short.shape[:3] == (2, 16, 32)
    torch.testing.assert_close(short[1, -1, -1], torch.tensor([7, 41, 97, 255]) / 255)
    for operation in (
        lambda: LoadImage.execute(image=table.ref("mounts/images/long.gif")),
        lambda: image_batch_loading.load_image_batch(
            [table.ref("mounts/images/long.gif")], include_masks=True, keep_alpha=False
        ),
    ):
        with pytest.raises(ValueError, match="Reduce the frame count.*Load Video and Trim Video"):
            operation()


def test_load_images_masks_follow_files_and_batch_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Image.new("RGB", (4, 2), (17, 83, 209)).save(tmp_path / "a.png")
    rgba = np.full((2, 8, 4), (31, 151, 67, 255), dtype=np.uint8)
    rgba[:, 2:6, 3] = 51
    Image.fromarray(rgba).save(tmp_path / "b.png")
    _mount(tmp_path, monkeypatch)
    listed = LoadImages.execute(place="mounts/images")["load_as"]
    assert [image.shape[-1] for image in listed["images"]] == [3, 4]
    assert listed["masks"][0].shape == (1, 64, 64)
    torch.testing.assert_close(listed["masks"][0], torch.zeros((1, 64, 64)))
    torch.testing.assert_close(listed["masks"][1][0, :, 2:6], torch.full((2, 4), 0.8))
    opaque = LoadImages.execute(place="mounts/images", limit=1, load_as=Record("batch", {}))[
        "load_as"
    ]
    torch.testing.assert_close(opaque["masks"], torch.zeros((1, 64, 64)))
    torch.testing.assert_close(opaque["images"], listed["images"][0])
    transparent = LoadImages.execute(place="mounts/images", start=1, load_as=Record("batch", {}))[
        "load_as"
    ]
    torch.testing.assert_close(transparent["masks"], listed["masks"][1])
    torch.testing.assert_close(transparent["images"], listed["images"][1])
    batched = LoadImages.execute(place="mounts/images", load_as=Record("batch", {}))["load_as"]
    torch.testing.assert_close(batched["images"][0, ..., :3], listed["images"][0][0])
    torch.testing.assert_close(batched["images"][..., 3], 1 - batched["masks"])
    torch.testing.assert_close(
        batched["masks"], torch.stack((torch.zeros((2, 4)), torch.full((2, 4), 0.8)))
    )
    with use_needed_outputs(("load_as.images",)):
        unwired = LoadImages.execute(place="mounts/images")["load_as"]
    assert "masks" not in unwired

    metadata = PngInfo()
    metadata.add(b"cICP", bytes([9, 16, 0, 1]))
    Image.fromarray(rgba).save(tmp_path / "b.png", pnginfo=metadata)
    with pytest.raises(ValueError, match="different color semantics"):
        LoadImages.execute(place="mounts/images", load_as=Record("batch", {}))


def test_load_images_batch_resizes_color_with_opacity_before_inverting_alpha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    originals = []
    for index, (width, height) in enumerate(((4, 2), (8, 4), (4, 2))):
        y, x = np.indices((height, width))
        rgba = np.stack(
            (
                (x * 71 + y * 43 + index * 37) % 256,
                (x * 19 + y * 97 + index * 61) % 256,
                (x * 137 + y * 11 + index * 83) % 256,
                (x * 53 + y * 31 + index * 29) % 256,
            ),
            axis=-1,
        ).astype(np.uint8)
        originals.append(torch.from_numpy(rgba).float() / 255)
        Image.fromarray(rgba).save(tmp_path / f"{index:02}.png")
    _mount(tmp_path, monkeypatch)
    result = LoadImages.execute(place="mounts/images", load_as=Record("batch", {}))["load_as"]
    if hasattr(torch.ops.aten, "_upsample_lanczos2d_aa"):
        middle = lanczos_pixels(originals[1].movedim(-1, 0)[None], 2, 4)[0].movedim(0, -1)
    else:
        # Pinned VHS 775ae691 folder-loader output for Pillow's byte RGBA path.
        middle = (
            torch.tensor(
                [
                    [
                        [132, 125, 154, 71],
                        [139, 142, 170, 186],
                        [127, 150, 130, 98],
                        [122, 88, 56, 121],
                    ],
                    [
                        [165, 114, 188, 145],
                        [72, 91, 112, 168],
                        [111, 146, 63, 80],
                        [104, 159, 92, 195],
                    ],
                ],
                dtype=torch.float32,
            )
            / 255
        )
    expected = torch.stack((originals[0], middle, originals[2]))
    torch.testing.assert_close(result["images"], expected, rtol=0, atol=0)
    torch.testing.assert_close(result["masks"], 1 - expected[..., 3], rtol=0, atol=0)
    with use_needed_outputs(("load_as.images",)):
        unwired = LoadImages.execute(place="mounts/images", load_as=Record("batch", {}))["load_as"]
    np.testing.assert_array_equal(unwired["images"].numpy(), result["images"].numpy())
    assert "masks" not in unwired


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
        result["load_as"]["images"][0][0].numpy() * 255, np.full((2, 3, 3), (23, 81, 219))
    )
    recursive = LoadImages.execute(place="mounts/images", include_subfolders=True)
    assert recursive["file_names"] == ["a.png", "b.png", "c.png"]


@pytest.mark.parametrize("mode", ("list", "batch"))
def test_load_images_picks_files_before_decoding_and_limits_the_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    Image.new("RGB", (3, 2), (7, 13, 23)).save(tmp_path / "0.png")
    Image.new("RGBA", (3, 2), (31, 73, 127, 51)).save(tmp_path / "1.png")
    (tmp_path / "2.png").write_bytes(b"not a picture")
    Image.new("RGBA", (3, 2), (191, 107, 43, 204)).save(tmp_path / "3.png")
    (tmp_path / "4.png").write_bytes(b"also not a picture")
    _mount(tmp_path, monkeypatch)
    result = LoadImages.execute(
        place="mounts/images",
        start=1,
        limit=2,
        pick=Record("every-nth", {"nth": 2}),
        load_as=Record(mode, {}),
        channels="RGB only",
    )
    assert result["file_names"] == ["1.png", "3.png"]
    images, masks = result["load_as"]["images"], result["load_as"]["masks"]
    if mode == "list":
        images, masks = torch.cat(images), torch.cat(masks)
    expected = torch.tensor([(31, 73, 127), (191, 107, 43)])[:, None, None, :]
    torch.testing.assert_close(images * 255, expected.expand(2, 2, 3, 3).float())
    torch.testing.assert_close(masks, torch.tensor([0.8, 0.2])[:, None, None].expand(2, 2, 3))
    for pick in (Record("every-file", {}), Record("every-nth", {"nth": 1})):
        all_files = LoadImages.execute(place="mounts/images", limit=2, pick=pick)
        assert all_files["file_names"] == ["0.png", "1.png"]


@pytest.mark.parametrize("wired", (False, True))
def test_imported_vhs_folder_preserves_selected_pixels_masks_and_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wired: bool
) -> None:
    folder = tmp_path / "frames"
    folder.mkdir()
    for index in range(6):
        if index in (2, 4):
            (folder / f"{index}.png").write_bytes(b"unselected corrupt picture")
        else:
            Image.new("RGBA", (3, 2), (index * 31, 73, 127, index * 40)).save(
                folder / f"{index}.png"
            )
    table = _mount(tmp_path, monkeypatch)
    table.add(MountDef("input", tmp_path, mode="readwrite", kind="media/image"))
    table.scan("input")

    class Values(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.folder_values",
                body=tuple(
                    Output(name, TypeExpr.concrete("INT")) for name in ("cap", "nth", "start")
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(cap=cap, nth=2, start=1)

    observed = {}

    class Observe(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.folder_observe",
                body=tuple(
                    Input(name, TypeExpr.concrete(kind))
                    for name, kind in (("image", "IMAGE"), ("mask", "MASK"), ("count", "INT"))
                ),
            )

        @classmethod
        def execute(cls, **inputs):
            observed.update(inputs)
            return {}

    nodes = (LoadImages, ImageInfo, Values, Observe)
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
    for cap, selected in ((2, [1, 3]), (0, [1, 3, 5])):
        graph = migrate_node_replacements(
            Graph(
                {
                    "values": GraphNode("test.folder_values"),
                    "load": GraphNode(
                        "VHS_LoadImages",
                        {
                            "directory": "frames",
                            "skip_first_images": Link("values", "start") if wired else 1,
                            "select_every_nth": Link("values", "nth") if wired else 2,
                            "image_load_cap": Link("values", "cap") if wired else cap,
                        },
                    ),
                    "observe": GraphNode(
                        "test.folder_observe",
                        {
                            name: Link("load", port)
                            for name, port in (
                                ("image", "IMAGE"),
                                ("mask", "MASK"),
                                ("count", "frame_count"),
                            )
                        },
                    ),
                }
            ),
            schemas,
        )
        asyncio.run(engine.run(graph, ["observe"], cache_enabled=False))
        assert observed["count"] == len(selected)
        colors = np.array([(index * 31, 73, 127) for index in selected], dtype=np.float32) / 255
        np.testing.assert_array_equal(
            observed["image"], np.broadcast_to(colors[:, None, None, :], (len(selected), 2, 3, 3))
        )
        masks = 1 - np.array(selected, dtype=np.float32) * 40 / 255
        np.testing.assert_array_equal(
            observed["mask"], np.broadcast_to(masks[:, None, None], (len(selected), 2, 3))
        )


@pytest.mark.parametrize("format", ("webp", "png"))
def test_load_images_batch_fits_to_first_and_keeps_animated_frame_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, format: str
) -> None:
    metadata = PngInfo()
    if format == "png":
        metadata.add(b"cICP", bytes([9, 16, 0, 1]))
    Image.new("RGB", (4, 2), (17, 83, 209)).save(tmp_path / "a.png", pnginfo=metadata)
    # The wide picture's outer red columns are cropped, not stretched into the batch.
    wide = np.full((2, 8, 3), (211, 11, 37), dtype=np.uint8)
    wide[:, 2:6] = (31, 151, 67)
    Image.fromarray(wide).save(tmp_path / "b.png", pnginfo=metadata)
    frames = [Image.new("RGB", (4, 2), color) for color in [(19, 41, 101), (167, 59, 13)]]
    frames[0].save(
        tmp_path / f"c.{format}",
        save_all=True,
        append_images=frames[1:],
        lossless=True,
        pnginfo=metadata,
    )
    _mount(tmp_path, monkeypatch)
    result = LoadImages.execute(place="mounts/images", load_as=Record("batch", {}))
    images = result["load_as"]["images"]
    expected = torch.tensor([(17, 83, 209), (31, 151, 67), (19, 41, 101), (167, 59, 13)])
    torch.testing.assert_close(images * 255, expected[:, None, None, :].expand(4, 2, 4, 3).float())
    torch.testing.assert_close(result["load_as"]["masks"], torch.zeros((4, 64, 64)))
    assert result["file_names"] == ["a.png", "b.png", f"c.{format}"]
    if format == "png":
        assert media_semantics(images)["color"] == {
            "primaries": 9,
            "transfer": 16,
            "matrix": 0,
            "range": 2,
        }
    assert LoadImages.execute(place="mounts/images", start=3)["load_as"]["images"] == []
    with pytest.raises(ValueError, match="No pictures in this folder"):
        LoadImages.execute(place="mounts/images", start=3, load_as=Record("batch", {}))


def test_load_images_batch_keeps_multi_page_tiff_depth_and_rgb_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bgr = np.array(
        [[(1000, 17000, 40000), (65535, 32768, 7)], [(512, 64000, 93), (251, 500, 640)]],
        dtype=np.uint16,
    )
    cv2.imwritemulti(str(tmp_path / "a.tiff"), [bgr, bgr[::-1].copy()])
    gray = [Image.fromarray(np.full((2, 2), value, dtype=np.float32)) for value in (0.125, 1.75)]
    gray[0].save(tmp_path / "b.tiff", save_all=True, append_images=gray[1:])
    _mount(tmp_path, monkeypatch)
    images = LoadImages.execute(place="mounts/images", load_as=Record("batch", {}))["load_as"][
        "images"
    ]
    expected_rgb = torch.from_numpy(bgr[..., ::-1].copy()).float() / 65535
    torch.testing.assert_close(images[0], expected_rgb)
    torch.testing.assert_close(images[1], expected_rgb.flip(0))
    torch.testing.assert_close(images[2], torch.full((2, 2, 3), 0.125))
    torch.testing.assert_close(images[3], torch.full((2, 2, 3), 1.75))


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
                np.testing.assert_array_equal(np.array(saved), [[[51, 153, 230], [204, 26, 102]]])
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


def test_png_budget_is_per_frame_for_plain_and_edited_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_pack_helpers import image_file_tools

    _mount(tmp_path, monkeypatch)
    # Scale the 4K case and working budget down by the same area factor.
    monkeypatch.setattr(image_file_tools, "IMAGE_WORKING_SET_LIMIT_BYTES", 512 * 1024**2 // 100)
    pixels = np.zeros((4, 216, 384, 4), dtype=np.float32)
    pixels[:, -1, -1] = [[i / 255, 0.5, 1, 0.25] for i in range(4)]
    for name, source in (
        ("plain", torch.from_numpy(pixels)),
        ("edited", edited_image_from_array(pixels)),
    ):
        SaveImage.execute(images=source, format=Record("png", {}), filename_prefix=name)
        for i in range(4):
            with Image.open(tmp_path / f"{name}_{i + 1:05d}.png") as saved:
                assert saved.getpixel((383, 215)) == (i, 128, 255, 64)


@pytest.mark.parametrize(
    ("format", "depth", "repeats"),
    [
        ("png", "auto", 60),
        ("png", "16-bit", 2),
        ("jpeg", "auto", 2),
        ("webp", "auto", 2),
        ("avif", "auto", 2),
        ("avif", "10-bit", 2),
        ("exr", "32-bit float", 2),
    ],
)
def test_save_image_lazy_batches_preserve_order_names_and_file_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, format: str, depth: str, repeats: int
) -> None:
    _mount(tmp_path, monkeypatch)
    rng = np.random.default_rng(2493)
    sources = [
        rng.random((2, 256, 256, 3), dtype=np.float32),
        rng.random((3, 16, 24, 3), dtype=np.float32),
    ]
    lazy = [
        edited_image_from_array(source, edits=({"op": "repeat", "times": repeats},))
        for source in sources
    ]
    options = dict(
        format=Record(format, {}),
        png_bit_depth=depth if format == "png" else "auto",
        avif_bit_depth=depth if format == "avif" else "auto",
        exr_bit_depth=depth if format == "exr" else "auto",
        counter="before the name",
        digits=3,
        workflow=False,
        settings_text=True,
        prompt="an asymmetric batch",
        seed=17,
        extra=Members([Record("1", {"name": "note", "value": "kept verbatim"})]),
    )
    expected_names = []
    for source, name, caption in zip(sources, ("wide", "small"), ("first", "second"), strict=True):
        for index in range(len(source) * repeats):
            SaveImage.execute(
                images=source[index % len(source) : index % len(source) + 1],
                filename_prefix="expected/prefix",
                file_names=[name],
                captions=[caption],
                **options,
            )
            expected_names.append(f"{index + 1:03d}_{name}.{format}")
    with capture_saved_artifacts() as saved:
        result = SaveImage.execute(
            images=SlotValue("many", lazy),
            filename_prefix="actual/prefix",
            file_names=["wide.webp", "small.jpg"],
            captions=["first", "second"],
            **options,
        )
    assert result["images"] is lazy
    assert [ref["name"] for ref in saved] == expected_names
    expected = {path.name: path.read_bytes() for path in (tmp_path / "expected").iterdir()}
    actual = {path.name: path.read_bytes() for path in (tmp_path / "actual").iterdir()}
    assert actual == expected


def test_imported_alpha_save_preserves_resized_bytes_and_shorter_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mount(tmp_path, monkeypatch)
    classes = (SaveImage, JoinImageWithAlpha)
    graph = migrate_node_replacements(
        Graph(
            {
                "source": GraphNode("source"),
                "save": GraphNode(
                    "SaveImageWithAlpha",
                    {"images": Link("source", "images"), "mask": Link("source", "mask")},
                ),
            }
        ),
        {cls.schema().node_type: cls.schema() for cls in classes},
    )
    join = next(
        node
        for node in graph.nodes.values()
        if node.node_type == "dinkster.image.join_image_with_alpha"
    )
    policy = Record(
        join.slot_variants["if_sizes_differ"],
        {
            key.split(".", 1)[1]: value
            for key, value in join.inputs.items()
            if key.startswith("if_sizes_differ.")
        },
    )
    images = torch.full((2, 512, 512, 3), 0.2)
    masks = torch.from_numpy(np.random.default_rng(0).random((2, 64, 64), dtype=np.float32))
    alpha = Image.fromarray((255 * (1 - masks[0])).numpy()).resize(
        (512, 512), Image.Resampling.LANCZOS
    )
    expected = np.full((512, 512, 4), 51, dtype=np.uint8)
    expected[..., 3] = np.rint(np.clip(np.asarray(alpha), 0, 255)).astype(np.uint8)
    for image_count, mask_count in ((2, 1), (1, 2), (1, 0)):
        prefix = f"alpha-{image_count}-{mask_count}"
        joined = JoinImageWithAlpha.execute(
            image=images[:image_count],
            alpha=masks[:mask_count],
            if_sizes_differ=policy,
            if_counts_differ=join.inputs["if_counts_differ"],
        )["IMAGE"]
        SaveImage.execute(images=joined, format=Record("png", {}), filename_prefix=prefix)
        files = list(tmp_path.glob(f"{prefix}_*.png"))
        assert len(files) == min(image_count, mask_count)
        if files:
            with Image.open(files[0]) as saved:
                np.testing.assert_array_equal(np.asarray(saved), expected)


def test_save_image_writes_automatic1111_settings_text_beside_the_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mount(tmp_path, monkeypatch)
    pixels = torch.full((1, 2, 3, 3), 0.5)
    submitted = ExportSnapshot(prompt={"5": {}}, extra_pnginfo={"workflow": {"id": 7}})

    def save(name: str, format: str, **settings: object) -> Path:
        with use_export_snapshot(submitted):
            SaveImage.execute(
                images=pixels, format=Record(format, {}), filename_prefix=name, **settings
            )
        return tmp_path / f"{name}_00001.{format}"

    # Prompts are never quoted; no scheduler was found, so its key is left out.
    png = save(
        "png",
        "png",
        settings_text=True,
        prompt="a cat, on a mat",
        negative_prompt="blurry",
        seed=1234567,
        steps=23,
        cfg=6.5,
        sampler="euler_ancestral",
    )
    with Image.open(png) as saved:
        assert saved.info["workflow"] == '{"id": 7}'
        assert saved.info["parameters"] == (
            "a cat, on a mat\nNegative prompt: blurry\n"
            "Steps: 23, Sampler: euler_ancestral, CFG scale: 6.5, Seed: 1234567, Size: 3x2"
        )
    with Image.open(save("off", "png", prompt="a cat", steps=23)) as saved:
        assert "parameters" not in saved.info and saved.info["workflow"] == '{"id": 7}'

    jpeg = save(
        "jpeg",
        "jpeg",
        settings_text=True,
        prompt="caf\u00e9",
        steps=30,
        cfg=7.0,
        sampler="dpmpp_2m",
        scheduler="karras",
    )
    with Image.open(jpeg) as saved:
        exif = saved.getexif()
        comment = exif.get_ifd(0x8769)[0x9286]
        assert comment[:8] == b"UNICODE\x00"
        assert comment[8:].decode("utf-16-be") == (
            "caf\u00e9\nSteps: 30, Sampler: dpmpp_2m, Schedule type: karras, CFG scale: 7, "
            "Size: 3x2"
        )
        assert exif[0x010F] == 'workflow:{"id": 7}'
        assert exif[0x0110] == 'prompt:{"5": {}}'


def test_save_image_writes_the_chosen_bit_depth_and_color_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mount(tmp_path, monkeypatch)
    pixels = torch.full((1, 16, 16, 3), 0.5)
    pixels[..., 0] = 0.3
    pixels[0, 0, :11] = torch.tensor(
        [
            -0.2,
            0.49 / 65535,
            0.51 / 65535,
            1.49 / 65535,
            1.51 / 65535,
            0.49 / 255,
            0.51 / 255,
            1.49 / 255,
            1.51 / 255,
            0.5,
            1.2,
        ]
    )[:, None]

    def save(name: str, format: str, rows: dict[str, str], **options: object) -> Path:
        SaveImage.execute(
            images=pixels,
            format=Record(format, options),
            **{f"{format}_{row}": value for row, value in rows.items()},
            filename_prefix=name,
            workflow=False,
            extra=Members([Record("1", {"name": "note", "value": "kept"})]),
        )
        return tmp_path / f"{name}_00001.{format}"

    def decoded(path: Path, pixel_format: str) -> tuple[av.VideoFrame, np.ndarray]:
        with av.open(str(path)) as container:
            frame = next(container.decode(video=0))
            return frame, frame.reformat(format=pixel_format).to_ndarray()

    frame, values = decoded(save("deep", "png", {"bit_depth": "16-bit"}), "rgb48le")
    assert frame.format.name == "rgb48be"
    assert values[1, 0].tolist() == [19660, 32768, 32768]
    np.testing.assert_array_equal(
        values[0, :11, 0], [0, 0, 1, 1, 2, 126, 131, 383, 388, 32768, 65535]
    )
    with Image.open(tmp_path / "deep_00001.png") as saved:
        assert saved.info["note"] == "kept"
    frame, values = decoded(save("plain", "png", {}), "rgb24")
    assert frame.format.name == "rgb24"
    np.testing.assert_array_equal(values[0, :11, 0], [0, 0, 0, 0, 0, 0, 1, 1, 2, 128, 255])
    pixels[0, 0] = pixels[0, 1]

    # ISO/IEC 23091-2 codes: transfer 18 HLG, 16 PQ, 13 sRGB; primaries 9 BT.2020, 1 BT.709.
    for name, rows, transfer in (
        ("hlg", {"color_space": "HDR (HLG)"}, 18),
        ("pq", {"color_space": "HDR (PQ)", "bit_depth": "8-bit"}, 16),
        ("deep", {"bit_depth": "10-bit"}, 13),
    ):
        path = save(f"{name}-avif", "avif", rows, quality=90)
        with av.open(str(path)) as container:
            context = container.streams.video[0].codec_context
            assert context.pix_fmt == "yuv420p10le"
            assert context.color_trc == transfer
            assert context.color_primaries == (1 if name == "deep" else 9)
    with av.open(str(save("sdr-avif", "avif", {}))) as container:
        assert container.streams.video[0].codec_context.pix_fmt == "yuv420p"

    # The exr holds linear light: sRGB and HLG are converted, linear is kept.
    for name, rows, red, green in (
        ("srgb", {}, 0.0732, 0.2140),
        ("hlg", {"color_space": "HDR (HLG)"}, 0.03, 1 / 12),
        ("linear", {"color_space": "linear", "bit_depth": "32-bit float"}, 0.3, 0.5),
    ):
        _, values = decoded(save(f"{name}-exr", "exr", rows), "gbrpf32le")
        np.testing.assert_allclose(values[0, 0], [red, green, green], atol=5e-4)
