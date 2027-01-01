"""Pack pixel compatibility and recorded edit chain tests (#2206)."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    IMAGE_TYPE,
    EditedImage,
    EditedMask,
    Input,
    Node,
    NodeSchema,
    Output,
    Record,
    SlotValue,
    TypeExpr,
    edited_image_from_array,
    edited_mask_from_array,
    is_edited_image,
    is_edited_mask,
    mask_array_meta,
    materialize_image,
    materialize_media,
    register_image_value_type,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link
from dinkster_media.image.crop import Crop
from dinkster_media.image.media_batch import EditBatch, PickFromBatch
from dinkster_media.image.size import ImageInfo, Resize, Transform
from dinkster_schema.execution import use_needed_outputs
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker


def _asymmetric_image(batch: int = 5, height: int = 12, width: int = 16) -> np.ndarray:
    rng = np.random.default_rng(2206)
    arr = rng.random((batch, height, width, 3), dtype=np.float32)
    # Break any spatial or batch symmetry with distinct corner ramps.
    for b in range(batch):
        arr[b, 0, 0, :] = (b + 1) / (batch + 2)
        arr[b, -1, -1, 0] = 0.95 - 0.1 * b
    return arr


def _asymmetric_mask(batch: int = 5, height: int = 12, width: int = 16) -> np.ndarray:
    rng = np.random.default_rng(22061)
    arr = rng.random((batch, height, width), dtype=np.float32)
    arr[:, 0, 0] = np.linspace(0.1, 0.9, batch, dtype=np.float32)
    return arr


def test_branching_graph_isolates_mutating_legacy_and_storage_consumers() -> None:
    source_image = _asymmetric_image(batch=5, height=12, width=16)
    source_snapshot = source_image.copy()
    observed: dict[str, Any] = {}

    class ProduceEditedChain(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.produce_chain",
                body=(Output("image", TypeExpr.concrete(IMAGE_TYPE)),),
            )

        @classmethod
        def execute(cls) -> dict[str, object]:
            # Mutating the producer's local array after recording must not affect outputs.
            local = source_image.copy()
            cropped = Crop.execute(
                input=SlotValue("image", local),
                set_by=Record(
                    "rectangle",
                    {"unit": "pixels", "x": 1.0, "y": 2.0, "width": 12.0, "height": 8.0},
                ),
            )["result_kind"]["result"]
            local[:] = 0.0
            resized = Resize.execute(
                input=cropped,
                to=Record("size", {"width": 10, "height": 6, "fit": Record("stretch", {})}),
                method="bilinear",
            )["output"]
            flipped = Transform.execute(input=resized, flip="horizontal", rotate=90)["output"]
            picked = PickFromBatch.execute(
                batch=flipped, pick=Record("every nth", {"nth": 2, "offset": 0})
            )["batch"]
            reversed_batch = EditBatch.execute(batch=picked, do=Record("reverse", {}))["batch"]
            # The nested call needs more than the producer's image-only output.
            with use_needed_outputs(None):
                info = ImageInfo.execute(image=reversed_batch)
            observed["info"] = {k: v for k, v in info.items() if k != "image"}
            assert is_edited_image(info["image"])
            return {"image": info["image"]}

    class MutatingLegacyConsumer(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.legacy_mutator",
                body=(
                    Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("tag", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, image: Any) -> dict[str, object]:
            assert isinstance(image, np.ndarray)
            assert not is_edited_image(image)
            assert image.dtype == np.float32 and image.flags.writeable
            observed["legacy_pixels"] = image.copy()
            image[:] = 0.0
            return {"tag": "mutated"}

    class MutatingStorageConsumer(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.storage_mutator",
                body=(
                    Input("image", TypeExpr.concrete(IMAGE_TYPE), accepts_storage=True),
                    Output("tag", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, image: Any) -> dict[str, object]:
            assert isinstance(image, np.ndarray)
            assert not is_edited_image(image)
            assert image.flags.writeable
            observed["storage_pixels"] = image.copy()
            image[:] = 0.5
            return {"tag": "storage_mutated"}

    class EditAwareConsumer(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.edits_consumer",
                body=(
                    Input("image", TypeExpr.concrete(IMAGE_TYPE), accepts_edits=True),
                    Output("tag", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, image: Any) -> dict[str, object]:
            assert isinstance(image, EditedImage)
            with pytest.raises(AttributeError):
                image.edits = ()  # type: ignore[misc]
            observed["edit_ops"] = [e["op"] for e in image.edits]
            observed["edits_pixels"] = materialize_media(image, normalize=True, writable=True)
            return {"tag": "edits_ok"}

    registry = TypeRegistry()
    register_core_types(registry)
    register_image_value_type(registry, IMAGE_TYPE)
    worker = InProcessWorker(
        {
            "test.produce_chain": ProduceEditedChain,
            "test.legacy_mutator": MutatingLegacyConsumer,
            "test.storage_mutator": MutatingStorageConsumer,
            "test.edits_consumer": EditAwareConsumer,
        },
        registry,
    )
    cache = MemoryLRUCache(max_entries=64, max_bytes=16 * 1024 * 1024)
    engine = Engine(schemas=worker.schemas, registry=registry, worker=worker, cache=cache)
    graph = Graph(
        nodes={
            "src": GraphNode("test.produce_chain"),
            "legacy": GraphNode("test.legacy_mutator", inputs={"image": Link("src", "image")}),
            "storage": GraphNode("test.storage_mutator", inputs={"image": Link("src", "image")}),
            "edits": GraphNode("test.edits_consumer", inputs={"image": Link("src", "image")}),
        },
    )

    result = asyncio.run(engine.run(graph, targets=["legacy", "storage", "edits"]))
    assert result.outputs["legacy"]["tag"].resolve() == "mutated"
    assert result.outputs["storage"]["tag"].resolve() == "storage_mutated"
    assert result.outputs["edits"]["tag"].resolve() == "edits_ok"

    # Independent eager reference on the original snapshot.
    eager = torch.from_numpy(source_snapshot[:, 2:10, 1:13, :])
    eager = torch.nn.functional.interpolate(
        eager.movedim(-1, 1), size=(6, 10), mode="bilinear", align_corners=False, antialias=True
    ).movedim(1, -1)
    eager = torch.flip(eager, dims=[2])  # horizontal flip
    eager = torch.rot90(eager, k=-1, dims=(1, 2))  # 90 deg clockwise
    eager = eager[0::2]  # every 2nd
    eager = torch.flip(eager, dims=[0])  # reverse
    expected = eager.numpy()

    assert observed["edit_ops"] == [
        "crop",
        "resize",
        "flip",
        "rotate_90",
        "select_range",
        "reverse",
    ]
    np.testing.assert_array_equal(observed["legacy_pixels"], expected)
    np.testing.assert_array_equal(observed["storage_pixels"], expected)
    np.testing.assert_array_equal(observed["edits_pixels"], expected)
    assert observed["info"]["width"] == 6
    assert observed["info"]["height"] == 10
    assert observed["info"]["count"] == 3
    assert observed["info"]["average"] == pytest.approx(float(expected.mean()), rel=1e-6, abs=1e-6)


def test_noncommuting_crop_resize_order_and_match_without_materializing() -> None:
    image = _asymmetric_image(batch=2, height=10, width=14)
    # Crop then resize vs resize then crop must preserve recorded order and differ.
    crop_rect = Record(
        "rectangle", {"unit": "pixels", "x": 2.0, "y": 1.0, "width": 8.0, "height": 6.0}
    )
    resize_to = Record("size", {"width": 8, "height": 6, "fit": Record("stretch", {})})

    c_then_r = Resize.execute(
        input=Crop.execute(input=SlotValue("image", image), set_by=crop_rect)["result_kind"][
            "result"
        ],
        to=resize_to,
        method="bilinear",
    )["output"]
    r_then_c = Crop.execute(
        input=SlotValue(
            "image",
            Resize.execute(input=image, to=resize_to, method="bilinear")["output"],
        ),
        set_by=Record(
            "rectangle", {"unit": "pixels", "x": 1.0, "y": 1.0, "width": 6.0, "height": 4.0}
        ),
    )["result_kind"]["result"]

    assert is_edited_image(c_then_r) and is_edited_image(r_then_c)
    # Match size reads dimensions from EditedImage metadata without materializing.
    matched = Resize.execute(
        input=edited_image_from_array(image),
        to=Record("match", {"match": r_then_c}),
        method="bilinear",
    )["output"]
    assert is_edited_image(matched)
    assert matched.shape == (2, 4, 6, 3)


def test_mask_alignment_soft_values_and_categorical_semantics() -> None:
    soft = _asymmetric_mask(batch=3, height=8, width=10)
    cropped = Crop.execute(
        input=SlotValue("mask", soft),
        set_by=Record(
            "rectangle", {"unit": "pixels", "x": 1.0, "y": 1.0, "width": 6.0, "height": 4.0}
        ),
    )["result_kind"]["result"]
    assert isinstance(cropped, EditedMask)
    resized = Resize.execute(
        input=cropped,
        to=Record("size", {"width": 9, "height": 6, "fit": Record("stretch", {})}),
        method="bilinear",
    )["output"]
    assert isinstance(resized, EditedMask)
    repeated = EditBatch.execute(
        batch=resized, do=Record("repeat", {"times": 2, "order": "each frame"})
    )["batch"]
    assert isinstance(repeated, EditedMask)
    assert mask_array_meta(repeated)["interpretation"] == "soft"

    eager = torch.from_numpy(soft[:, 1:5, 1:7]).unsqueeze(1)
    eager = torch.nn.functional.interpolate(
        eager, size=(6, 9), mode="bilinear", align_corners=False, antialias=True
    ).squeeze(1)
    eager = eager.repeat_interleave(2, dim=0)
    torch.testing.assert_close(materialize_image(repeated), eager, atol=0, rtol=0)

    # Categorical mask rejects non-nearest interpolation and accepts nearest-exact.
    categorical = edited_mask_from_array(
        np.array([[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]], dtype=np.float32),
        interpretation="categorical",
    )
    with pytest.raises(ValueError, match="categorical"):
        Resize.execute(
            input=categorical,
            to=Record("size", {"width": 6, "height": 4, "fit": Record("stretch", {})}),
            method="bilinear",
        )
    nearest = Resize.execute(
        input=categorical,
        to=Record("size", {"width": 6, "height": 4, "fit": Record("stretch", {})}),
        method="nearest-exact",
    )["output"]
    assert is_edited_mask(nearest)
    assert mask_array_meta(nearest)["interpretation"] == "categorical"
    assert set(np.unique(materialize_media(nearest)).tolist()) <= {0.0, 1.0}


def test_transform_pure_flip_quarter_turn_exact_float32_cpu_and_gpu() -> None:
    # Asymmetric non-square image with float32 values that 8-bit rounding would alter.
    raw = np.linspace(0.0012345, 0.9876543, 2 * 5 * 7 * 3, dtype=np.float32).reshape(2, 5, 7, 3)
    raw[0, 0, 0, :] = np.array([0.25, 0.1234567, 0.6180339], dtype=np.float32)
    raw[1, -1, -1, :] = np.array([0.3333333, 0.7777777, 0.001953125], dtype=np.float32)
    cpu_tensor = torch.from_numpy(raw.copy())
    has_cuda = torch.cuda.is_available()
    gpu_tensor = cpu_tensor.to("cuda") if has_cuda else None

    for flip in ("none", "horizontal", "vertical", "both"):
        for rotate in (0, 90, 180, 270, -90):
            cpu_out = Transform.execute(input=cpu_tensor, flip=flip, rotate=rotate)["output"]
            if flip != "none" or rotate % 360 != 0:
                assert is_edited_image(cpu_out)
            cpu_pixels = materialize_image(cpu_out)

            ref = cpu_tensor
            if flip in ("vertical", "both"):
                ref = torch.flip(ref, dims=(1,))
            if flip in ("horizontal", "both"):
                ref = torch.flip(ref, dims=(2,))
            turns = (rotate // 90) % 4
            if turns:
                ref = torch.rot90(ref, k=-turns, dims=(1, 2))
            assert torch.equal(cpu_pixels, ref)

            if gpu_tensor is not None:
                gpu_out = Transform.execute(input=gpu_tensor, flip=flip, rotate=rotate)["output"]
                assert isinstance(gpu_out, torch.Tensor)
                assert gpu_out.device.type == "cuda"
                assert torch.equal(gpu_out.cpu(), cpu_pixels)
