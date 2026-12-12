"""Shared matching preserves frame identity, image planes and mask coverage."""

from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from dinkster_3d.mesh_view_bake import BakeTextureFromViews
from dinkster_api.v1 import Item, Members, Record, Region, RegionItem, Regions, TriangleMeshBatch
from dinkster_graph import Graph, GraphNode
from dinkster_graph.migrate import migrate_node_replacements
from dinkster_image.layers_from_bounding_boxes import LayersFromBoundingBoxes
from dinkster_image.media_batch import Batch
from dinkster_image.media_lists import ListToBatch
from dinkster_image.paste import CompositeImages, PasteBack
from dinkster_image.ported.compositing import PorterDuffImageComposite
from dinkster_image.ported.image_file_tools import Painter
from dinkster_image.ported.image_layers import AddLayer
from dinkster_image.ported.image_transform import ImageStitch
from dinkster_image.size import ImageInfo
from dinkster_latent.image_dimensions import GetLatentSize
from dinkster_latent.post_processing import BatchLatentsNode
from dinkster_pack_helpers.batch_resize import (
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
    resize_spatial,
)
from dinkster_schema.flatten import flatten_body
from dinkster_schema.nest import nest_inputs
from PIL import Image


def test_imported_batches_preserve_source_filtering_and_every_frame() -> None:
    first = torch.arange(2 * 3 * 3 * 5, dtype=torch.float32).reshape(2, 3, 3, 5) / 90
    second = (torch.arange(3 * 3 * 9 * 7).reshape(3, 3, 9, 7) % 11).float() / 11
    for source, kind, names, method, crop in (
        ("BatchImagesNode", "image", ("images.image1", "images.image2"), "bilinear", True),
        ("BatchMasksNode", "mask", ("masks.mask1", "masks.mask2"), "bilinear", True),
        ("ImageBatch", "image", ("image1", "image2"), "bilinear", True),
        ("BatchLatentsNode", "latent", ("latents.latent1", "latents.latent2"), "bilinear", True),
        ("LatentBatch", "latent", ("samples1", "samples2"), "bilinear", True),
        ("VHS_MergeImages", "image", ("images_A", "images_B"), "bicubic", False),
        ("VHS_MergeMasks", "mask", ("mask_A", "mask_B"), "bicubic", False),
        ("VHS_MergeLatents", "latent", ("latents_A", "latents_B"), "bicubic", False),
        ("MaskBatchMulti", "mask", ("mask_1", "mask_2"), "bicubic", False),
        ("ImageBatchMulti", "image", ("image_1", "image_2"), "bilinear", True),
    ):
        planes = second[:, :, 2:7] if crop else second
        expected = torch.cat((first, F.interpolate(planes, (3, 5), mode=method)))
        node: Any
        if kind == "latent":
            node = BatchLatentsNode
            values = [{"samples": value} for value in (first, second)]
        elif kind == "mask":
            node = Batch
            values = [value[:, 0] for value in (first, second)]
            expected = expected[:, 0]
        else:
            node = Batch
            values = [value.movedim(1, -1) for value in (first, second)]
            expected = expected.movedim(1, -1)
        inputs: dict[str, Any] = dict(zip(names, values, strict=True))
        if source.startswith("VHS_"):
            inputs.update(merge_strategy="match A", scale_method=method, crop="disabled")
        if source.endswith("Multi"):
            inputs["inputcount"] = 2
        schema = node.schema()
        migrated = migrate_node_replacements(
            Graph({"batch": GraphNode(source, inputs)}),
            {s.node_type: s for s in (schema, ImageInfo.schema(), GetLatentSize.schema())},
        ).nodes["batch"]
        assert isinstance(migrated, GraphNode)
        flat = flatten_body(schema.body, migrated.inputs, {}, migrated.slot_variants)
        result = node.execute(
            **nest_inputs(schema.body, migrated.inputs, dict(flat.members), dict(flat.choices))
        )
        actual = result["LATENT"]["samples"] if kind == "latent" else result["batch"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=source)
        if source.startswith("VHS_"):
            for a, b, supplied in (
                (first, second, values),
                (second, first, values[::-1]),
            ):
                inputs.update(zip(names, supplied, strict=True))
                for strategy, target_size in (
                    ("match B", b.shape[-2:]),
                    ("match smaller", (3, 5)),
                    ("match larger", (9, 7)),
                ):
                    inputs["merge_strategy"] = strategy
                    migrated = migrate_node_replacements(
                        Graph({"batch": GraphNode(source, inputs)}),
                        {
                            s.node_type: s
                            for s in (schema, ImageInfo.schema(), GetLatentSize.schema())
                        },
                    ).nodes["batch"]
                    assert isinstance(migrated, GraphNode)
                    flat = flatten_body(schema.body, migrated.inputs, {}, migrated.slot_variants)
                    result = node.execute(
                        **nest_inputs(
                            schema.body, migrated.inputs, dict(flat.members), dict(flat.choices)
                        )
                    )
                    actual = result["LATENT"]["samples"] if kind == "latent" else result["batch"]
                    expected_size = torch.cat(
                        tuple(F.interpolate(value, target_size, mode=method) for value in (a, b))
                    )
                    if kind == "mask":
                        expected_size = expected_size[:, 0]
                    elif kind == "image":
                        expected_size = expected_size.movedim(1, -1)
                    torch.testing.assert_close(actual, expected_size, rtol=0, atol=0, msg=source)


def test_stitch_import_preserves_every_input_or_refuses_conversion() -> None:
    node: Any = ImageStitch
    schema = node.schema()
    for count in (50, 51):
        inputs: dict[str, Any] = {
            "inputcount": count,
            "direction": "right",
            "match_image_size": False,
            **{
                f"image_{index + 1}": torch.full((1, 1, 1, 3), index / count)
                for index in range(count)
            },
        }
        original = GraphNode("ImageConcatMulti", inputs)
        migrated = migrate_node_replacements(
            Graph({"stitch": original}), {schema.node_type: schema}
        ).nodes["stitch"]
        assert isinstance(migrated, GraphNode)
        if count == 51:
            assert migrated.node_type == "ImageConcatMulti"
            assert migrated.inputs.keys() == inputs.keys()
            torch.testing.assert_close(migrated.inputs["image_51"], inputs["image_51"])
        else:
            flat = flatten_body(schema.body, migrated.inputs, {}, migrated.slot_variants)
            result = node.execute(
                **nest_inputs(schema.body, migrated.inputs, dict(flat.members), dict(flat.choices))
            )["IMAGE"]
            expected = torch.cat([inputs[f"image_{index + 1}"] for index in range(count)], dim=2)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_count_matching_repeats_last_without_cycling_or_losing_longer_frames() -> None:
    short = torch.tensor([2, 7]).reshape(2, 1, 1)
    long = torch.tensor([11, 13, 17, 19, 23]).reshape(5, 1, 1)
    for batches in ([short, long], [long, short]):
        for policy, expected_short, expected_long in (
            ("repeat the last", [2, 7, 7, 7, 7], [11, 13, 17, 19, 23]),
            ("cycle", [2, 7, 2, 7, 2], [11, 13, 17, 19, 23]),
            ("stop at the shorter", [2, 7], [11, 13]),
        ):
            output = match_batch_counts(batches, policy)
            expected = [expected_short, expected_long]
            if batches[0] is long:
                expected.reverse()
            assert [batch.flatten().tolist() for batch in output] == expected
    assert match_batch_counts([short, long])[0].flatten().tolist() == [2, 7, 7, 7, 7]
    assert [batch.flatten().tolist() for batch in match_batch_counts([short, long], count=3)] == [
        [2, 7, 7],
        [11, 13, 17],
    ]
    empty, truncated = match_batch_counts([short[:0], long], "stop at the shorter")
    assert empty.tolist() == truncated.tolist() == []
    with pytest.raises(ValueError, match="empty batch"):
        match_batch_counts([short[:0], long])


def test_sizes_crop_before_filtering_and_keep_mask_and_picture_filters_distinct() -> None:
    first = torch.arange(3 * 5 * 3, dtype=torch.float32).reshape(1, 3, 5, 3) / 45
    pattern = torch.tensor(
        [
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        ]
    ).unsqueeze(0)
    picture = torch.stack((pattern, 1 - pattern, pattern / 2), dim=-1)
    retained, mask, image = match_media_sizes([first, pattern, picture])
    torch.testing.assert_close(retained, first)
    # The ideal 8 1/3-wide crop rounds to one removed column on each side.
    cropped = pattern[..., 1:10].unsqueeze(1)
    expected_mask = F.interpolate(cropped, (3, 5), mode="bilinear", antialias=True)
    expected_image = F.interpolate(
        picture[:, :, 1:10].movedim(-1, 1), (3, 5), mode="bicubic", antialias=True
    ).movedim(1, -1)
    torch.testing.assert_close(mask, expected_mask.squeeze(1))
    torch.testing.assert_close(image, expected_image)
    assert not torch.allclose(mask, image[..., 0])
    for antialias in (False, True):
        policy = Record(
            "resize to the first", {"method": "bilinear", "fit": "stretch", "antialias": antialias}
        )
        actual = resize_spatial(pattern, (3, 5), policy, mask=True)
        expected = F.interpolate(pattern.unsqueeze(1), (3, 5), mode="bilinear", antialias=antialias)
        torch.testing.assert_close(actual, expected.squeeze(1))
    with pytest.raises(ValueError, match="differ in size"):
        match_media_sizes([first, pattern], Record("stop", {}))
    for size in ((1, 100), (100, 1)):
        # A center crop must retain pixels even when rounding would remove both halves.
        actual = resize_spatial(torch.full((1, 4, 4), 0.75), size)
        torch.testing.assert_close(actual, torch.full((1, *size), 0.75))
    last = torch.full((2, 4, 7, 3), 0.3)
    matched = match_media_sizes(
        [first, picture, last],
        Record("resize to the last", {"method": "bilinear", "fit": "stretch", "antialias": False}),
    )
    for actual, original in zip(matched, [first, picture, last], strict=True):
        expected = F.interpolate(original.movedim(-1, 1), (4, 7), mode="bilinear").movedim(1, -1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_full_precision_lanczos_keeps_float_planes_and_ordinary_lanczos_pixels() -> None:
    pattern = np.array([[0, 0, 1, 0, 1], [1, 0, 1, 1, 0], [0, 1, 0, 0, 1]], dtype=np.float32)
    planes = np.stack((pattern, 255 * (1 - pattern), pattern * 3 - 1, pattern / 7))
    source = torch.from_numpy(planes).reshape(2, 2, 3, 5)
    original = source.clone()
    for fit, crop in (("stretch", planes), ("fill and crop", planes[:, :, 2:3])):
        policy = Record("resize to the first", {"method": "lanczos (full precision)", "fit": fit})
        expected = torch.from_numpy(
            np.stack(
                [
                    np.array(Image.fromarray(plane).resize((7, 11), Image.Resampling.LANCZOS))
                    for plane in crop
                ]
            )
        ).reshape(2, 2, 11, 7)
        for dtype in (torch.float32, torch.float64):
            actual = resize_spatial(source.to(dtype), (11, 7), policy)
            torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)
        assert expected[0, 0].min() < 0 and expected[0, 0].max() > 1
        assert expected[0, 1].max() > 255
        pictures = source.movedim(1, -1).numpy()
        masks = source[:, 0].numpy()
        matched_picture, matched_mask = match_media_sizes(
            [pictures, masks], policy, target_size=(11, 7)
        )
        np.testing.assert_array_equal(matched_picture, expected.movedim(1, -1).numpy())
        np.testing.assert_array_equal(matched_mask, expected[:, 0].numpy())
    torch.testing.assert_close(source, original, rtol=0, atol=0)
    # Ordinary Lanczos still follows Pillow's byte RGBA path, including alpha premultiplication.
    rgba = torch.from_numpy(np.stack((pattern, 1 - pattern, pattern / 3, pattern / 2), axis=0))[
        None
    ]
    byte_input = (rgba[0].movedim(0, -1).numpy() * 255).astype(np.uint8)
    expected_bytes = np.array(Image.fromarray(byte_input).resize((11, 7), Image.Resampling.LANCZOS))
    ordinary = resize_spatial(
        rgba, (7, 11), Record("resize to the first", {"method": "lanczos", "fit": "stretch"})
    )
    np.testing.assert_array_equal(
        ordinary[0].movedim(0, -1).numpy(), expected_bytes.astype(np.float32) / 255
    )


def test_missing_alpha_is_solid_and_existing_alpha_is_unchanged() -> None:
    rgb = torch.tensor([[[[0.2, 0.7, 0.4], [0.9, 0.1, 0.6]]]])
    rgba = torch.tensor([[[[0.8, 0.3, 0.1, 0.25], [0.4, 0.6, 0.2, 0.75]]]])
    for inputs in ([rgb, rgba], [rgba, rgb]):
        outputs = match_image_channels(inputs, kind="join", node="Batch")
        for original, output in zip(inputs, outputs, strict=True):
            if original.shape[-1] == 3:
                torch.testing.assert_close(output[..., :3], rgb)
                torch.testing.assert_close(output[..., 3], torch.ones((1, 1, 2)))
            else:
                torch.testing.assert_close(output, rgba)
    torch.testing.assert_close(match_image_channels([rgb], kind="join", node="Batch")[0], rgb)
    grey_alpha = torch.tensor([[[[0.3, 0.2], [0.8, 0.6]]]])
    grey_rgba = torch.tensor([[[[0.3, 0.3, 0.3, 0.2], [0.8, 0.8, 0.8, 0.6]]]])
    for numpy in (False, True):
        inputs = [grey_alpha.numpy(), rgb.numpy()] if numpy else [grey_alpha, rgb]
        joined = match_image_channels(inputs, kind="join", node="Batch")
        torch.testing.assert_close(torch.as_tensor(joined[0]), grey_rgba)
        torch.testing.assert_close(torch.as_tensor(joined[1])[..., 3], torch.ones((1, 1, 2)))
        color = match_image_channels(inputs, kind="color", node="Color operation")
        torch.testing.assert_close(torch.as_tensor(color[0]), grey_rgba[..., :3])
        torch.testing.assert_close(torch.as_tensor(color[1]), rgb)
        alpha = match_image_channels(inputs, kind="alpha", node="Composite")
        torch.testing.assert_close(torch.as_tensor(alpha[0]), grey_rgba)
    for inputs in ([grey_alpha[..., :1], grey_alpha], [grey_alpha, grey_alpha[..., :1]]):
        joined = match_image_channels(inputs, kind="join", node="Batch")
        for original, output in zip(inputs, joined, strict=True):
            torch.testing.assert_close(output[..., :1], original[..., :1])
            expected_alpha = original[..., 1] if original.shape[-1] == 2 else torch.ones((1, 1, 2))
            torch.testing.assert_close(output[..., 1], expected_alpha)
    with pytest.raises(ValueError, match="Batch takes grey"):
        match_image_channels([torch.zeros(1, 2, 3, 5)], kind="join", node="Batch")
    for image in (grey_alpha, grey_alpha[..., :1], rgb, rgba):
        torch.testing.assert_close(
            match_image_channels([image], kind="preserve", node="Resize")[0], image
        )
    torch.testing.assert_close(
        match_image_channels(
            [grey_alpha], kind="preserve", needs_color=True, node="Transfer Color"
        )[0],
        grey_rgba,
    )


def test_picture_batches_promote_grey_without_turning_alpha_into_color() -> None:
    grey = torch.tensor([[[[0.2, 0.7], [0.8, 0.3]]]])
    rgb = torch.tensor([[[[0.1, 0.4, 0.9], [0.5, 0.6, 0.2]]]])
    expected = torch.tensor(
        [
            [[[0.2, 0.2, 0.2, 0.7], [0.8, 0.8, 0.8, 0.3]]],
            [[[0.1, 0.4, 0.9, 1.0], [0.5, 0.6, 0.2, 1.0]]],
        ]
    )
    for node in (Batch, ListToBatch):
        for values in ([grey, rgb], [rgb, grey]):
            inputs: dict[str, Any] = (
                {"list": values}
                if node is ListToBatch
                else {
                    "items": Members(Item(str(index), value) for index, value in enumerate(values))
                }
            )
            actual = node.execute(**inputs)["batch"]
            torch.testing.assert_close(actual, expected if values[0] is grey else expected.flip(0))


def test_layer_builders_match_masks_without_changing_placement_or_frame_identity() -> None:
    pictures = torch.tensor([0.2, 0.5, 0.9])[:, None, None, None].expand(3, 3, 5, 1)
    masks = torch.tensor([0.1, 0.8])[:, None, None].expand(2, 7, 11)
    regions = Regions(tuple((RegionItem(Region(index * 7, 2, 5, 3)),) for index in range(3)))
    for policy, levels in (
        ("repeat the last", [0.1, 0.8, 0.8]),
        ("cycle", [0.1, 0.8, 0.1]),
        ("stop at the shorter", [0.1, 0.8]),
    ):
        for node in (AddLayer, LayersFromBoundingBoxes):
            extra: dict[str, Any] = (
                {"bboxes": regions} if node is LayersFromBoundingBoxes else {"x": 7, "y": 2}
            )
            document: Any = node.execute(
                image=pictures, mask=masks, if_counts_differ=policy, **extra
            )["LAYERS"]
            layers = document["layers"]
            output_images = torch.cat([layer["image"] for layer in layers])
            output_masks = torch.cat([layer["mask"] for layer in layers])
            torch.testing.assert_close(output_images, pictures[: len(levels)])
            torch.testing.assert_close(
                output_masks, torch.tensor(levels)[:, None, None].expand(-1, 3, 5)
            )
            assert [(layer["x"], layer["y"]) for layer in layers] == (
                [(index * 7, 2) for index in range(len(levels))]
                if node is LayersFromBoundingBoxes
                else [(7, 2)]
            )

    source_mask = (torch.arange(2 * 7 * 11).reshape(2, 7, 11) % 17).float() / 17
    schema = AddLayer.schema()
    migrated = migrate_node_replacements(
        Graph({"layer": GraphNode("AddLayer", {"image": pictures, "mask": source_mask})}),
        {schema.node_type: schema},
    ).nodes["layer"]
    assert isinstance(migrated, GraphNode)
    flat = flatten_body(schema.body, migrated.inputs, {}, migrated.slot_variants)
    inputs: Any = nest_inputs(schema.body, migrated.inputs, dict(flat.members), dict(flat.choices))
    document = AddLayer.execute(**inputs)["LAYERS"]
    imported = document["layers"][0]
    fitted = F.interpolate(source_mask[:, None], (3, 5), mode="bilinear")[:, 0]
    torch.testing.assert_close(imported["image"], pictures, rtol=0, atol=0)
    torch.testing.assert_close(imported["mask"], fitted[[0, 1, 1]], rtol=0, atol=0)


def test_texture_bake_weights_matched_masks_without_repeating_cameras() -> None:
    mesh = TriangleMeshBatch(
        vertices=torch.tensor(
            [[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]]
        ),
        faces=torch.tensor([[[0, 1, 2], [0, 2, 3]]]),
        uvs=torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]),
    )
    images = torch.eye(3)[:, None, None].expand(3, 17, 23, 3)
    masks = torch.tensor([1.0, 0.25])[:, None, None].expand(2, 9, 11)
    camera = {
        "position": {"x": 0.0, "y": 0.0, "z": 3.0},
        "target": {"x": 0.0, "y": 0.0, "z": 0.0},
        "cameraType": "orthographic",
        "frustum": {"top": 1.5, "bottom": -1.5},
    }
    for policy, rgb in (
        ("repeat the last", [2 / 3, 1 / 6, 1 / 6]),
        ("cycle", [4 / 9, 1 / 9, 4 / 9]),
        ("stop at the shorter", [0.8, 0.2, 0.0]),
    ):
        result: Any = BakeTextureFromViews.execute(
            mesh=mesh,
            images=images,
            mask=masks,
            camera_info=[camera] * 3,
            resolution=16,
            blend_exponent=0.0,
            if_counts_differ=policy,
        )
        # Identical cameras give equal geometric weight; only the mask weights differ.
        torch.testing.assert_close(result["IMAGE"][0, 8, 8], torch.tensor(rgb))
    patterned = (torch.arange(3 * 29 * 13).reshape(3, 29, 13) % 7).float() / 7
    source_inputs = {
        "mesh": mesh,
        "images": images,
        "mask": patterned,
        "camera_info": [camera] * 3,
        "resolution": 16,
        "blend_exponent": 0.0,
    }
    schema = BakeTextureFromViews.schema()
    migrated = migrate_node_replacements(
        Graph({"bake": GraphNode("BakeTextureFromViews", source_inputs)}),
        {schema.node_type: schema},
    ).nodes["bake"]
    assert isinstance(migrated, GraphNode)
    inputs: Any = nest_inputs(schema.body, migrated.inputs, {}, migrated.slot_variants)
    actual: Any = BakeTextureFromViews.execute(**inputs)
    # The source fits mask planes with bilinear stretch before projecting them.
    source_inputs["mask"] = F.interpolate(patterned[:, None], (17, 23), mode="bilinear")[:, 0]
    expected: Any = BakeTextureFromViews.execute(**source_inputs)
    for output in ("IMAGE", "MASK"):
        torch.testing.assert_close(actual[output], expected[output], rtol=0, atol=0)
    with pytest.raises(ValueError, match="3 images for 2 cameras"):
        BakeTextureFromViews.execute(
            mesh=mesh,
            images=images,
            mask=masks,
            camera_info=[camera] * 2,
            resolution=16,
            blend_exponent=0.0,
            if_counts_differ="stop at the shorter",
        )


def test_placement_combines_grey_alpha_and_rgb_with_last_frame_matching() -> None:
    background = torch.tensor([0.2, 0.4, 0.6]).expand(3, 3, 5, 3)
    foreground = torch.tensor([[0.8, 0.25], [0.1, 0.75]])[:, None, None].expand(2, 7, 11, 2)
    expected = torch.tensor([[0.35, 0.5, 0.65], [0.125, 0.175, 0.225]])
    for policy, indexes in (
        ("repeat the last", [0, 1, 1]),
        ("cycle", [0, 1, 0]),
        ("stop at the shorter", [0, 1]),
    ):
        composite = CompositeImages.execute(
            background=background,
            foreground=foreground,
            at=Record("position", {"x": 0, "y": 0}),
            fit="fill",
            if_counts_differ=policy,
        )["image"]
        torch.testing.assert_close(
            torch.as_tensor(composite), expected[indexes, None, None].expand(-1, 3, 5, -1)
        )
        pasted = PasteBack.execute(
            original=background,
            crop=foreground,
            region=Regions(tuple((RegionItem(Region(0, 0, 5, 3)),) for _ in range(3))),
            if_counts_differ=policy,
        )["image"]
        torch.testing.assert_close(
            torch.as_tensor(pasted), expected[indexes, None, None].expand(-1, 3, 5, -1)
        )

    for background_pixel, expected_pixel in (([0.2], [0.35]), ([0.2, 0.5], [0.44, 0.625])):
        grey_background = torch.tensor(background_pixel).expand(1, 3, 5, -1)
        grey_source = foreground[:1]
        composite = CompositeImages.execute(
            background=grey_background,
            foreground=grey_source,
            at=Record("position", {"x": 0, "y": 0}),
            fit="fill",
        )["image"]
        pasted = PasteBack.execute(
            original=grey_background,
            crop=grey_source,
            region=Regions(((RegionItem(Region(0, 0, 5, 3)),),)),
        )["image"]
        for result in (composite, pasted):
            torch.testing.assert_close(
                torch.as_tensor(result), torch.tensor(expected_pixel).expand(1, 3, 5, -1)
            )


def test_porter_duff_matches_to_destination_size_and_longest_count() -> None:
    source = torch.tensor([0.9, 0.2])[:, None, None, None].expand(2, 7, 11, 3)
    destination = torch.full((3, 3, 5, 3), 0.1)
    source_alpha = torch.full((1, 9, 13), 0.25)
    destination_alpha = torch.tensor([0.0, 0.5])[:, None, None].expand(2, 1, 2)
    for policy, colors, transparency in (
        ("repeat the last", [0.7, 13 / 70, 13 / 70], [0.0, 0.125, 0.125]),
        ("cycle", [0.7, 13 / 70, 0.7], [0.0, 0.125, 0.0]),
        ("stop at the shorter", [0.7], [0.0]),
    ):
        output = PorterDuffImageComposite.execute(
            source=source,
            source_alpha=source_alpha,
            destination=destination,
            destination_alpha=destination_alpha,
            mode="SRC_OVER",
            if_counts_differ=policy,
        )
        torch.testing.assert_close(
            output["IMAGE"], torch.tensor(colors)[:, None, None, None].expand(-1, 3, 5, 3)
        )
        torch.testing.assert_close(
            output["MASK"], torch.tensor(transparency)[:, None, None].expand(-1, 3, 5)
        )
    for source_channels in (3, 4):
        rgba_source = torch.tensor([0.8, 0.4, 0.2, 0.1])[:source_channels].expand(1, 3, 5, -1)
        rgba_destination = torch.tensor([0.2, 0.6, 0.8, 0.3]).expand(1, 3, 5, 4)
        output = PorterDuffImageComposite.execute(
            source=rgba_source,
            source_alpha=torch.full((1, 3, 5), 0.5),
            destination=rgba_destination,
            destination_alpha=torch.zeros((1, 3, 5)),
            mode="SRC_OVER",
        )
        # Explicit masks control opacity; intrinsic alpha is composited as a channel.
        alpha = 0.2 if source_channels == 4 else 0.65
        torch.testing.assert_close(
            output["IMAGE"], torch.tensor([0.5, 0.5, 0.5, alpha]).expand(1, 3, 5, 4)
        )
        torch.testing.assert_close(output["MASK"], torch.zeros((1, 3, 5)))


def test_painter_matches_the_first_painting_and_preserves_composited_alpha() -> None:
    base = torch.tensor([0.2, 0.4, 0.6, 0.5]).expand(3, 3, 5, 4)
    painting = torch.tensor([[0.8, 0.25], [0.1, 1.0]])[:, None, None].expand(2, 7, 11, 2)
    for policy, height, width in (
        (None, 3, 5),
        (Record("resize to the largest", {"method": "auto", "fit": "stretch"}), 7, 11),
    ):
        result = Painter.execute(image=base, mask=painting, if_sizes_differ=policy)
        torch.testing.assert_close(
            result["IMAGE"], torch.tensor([0.44, 0.56, 0.68, 0.625]).expand(1, height, width, 4)
        )
        torch.testing.assert_close(result["MASK"], torch.full((1, height, width), 0.25))
    torch.testing.assert_close(Painter.execute(image=base)["IMAGE"], base[:1])

    byte_painting = (np.arange(7 * 11 * 4).reshape(7, 11, 4) * 37 % 256).astype(np.uint8)
    source = torch.from_numpy(byte_painting.astype(np.float32) / 255)[None]
    schema = Painter.schema()
    migrated = migrate_node_replacements(
        Graph({"paint": GraphNode("Painter", {"image": base[..., :3], "mask": source})}),
        {schema.node_type: schema},
    ).nodes["paint"]
    assert isinstance(migrated, GraphNode)
    inputs: Any = nest_inputs(schema.body, migrated.inputs, {}, migrated.slot_variants)
    actual: Any = Painter.execute(**inputs)
    resized = torch.from_numpy(
        np.array(Image.fromarray(byte_painting).resize((5, 3), Image.Resampling.LANCZOS)).astype(
            np.float32
        )
        / 255
    )[None]
    alpha = resized[..., 3:4]
    expected = resized[..., :3] * alpha + base[:1, ..., :3] * (1 - alpha)
    torch.testing.assert_close(actual["IMAGE"], expected, rtol=0, atol=0)
    torch.testing.assert_close(actual["MASK"], alpha[..., 0], rtol=0, atol=0)
