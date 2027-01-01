"""Retained paired preview streams preserve independent batch sizes."""

import pytest
from dinkster_media.image import NODES as IMAGE_NODES


@pytest.mark.parametrize("channels", (1, 2, 3, 4))
def test_image_compare_passes_original_sides_and_previews_each_nonempty_side(channels: int) -> None:
    from collections.abc import Mapping
    from io import BytesIO

    import numpy as np
    from dinkster_api.v1 import ABSENT, IMAGE_TYPE, TypeRegistry
    from dinkster_media.image.ported.compare import NativeImageCompare
    from dinkster_schema import schema_from_wire, schema_to_wire, use_reporter
    from PIL import Image

    schema = NativeImageCompare.schema()
    assert NativeImageCompare in IMAGE_NODES
    assert schema_from_wire(schema_to_wire(schema)) == schema
    a = np.zeros((2, 2, 3, 3), dtype=np.float32)
    a[0, ..., 0] = 0.03
    a[1, ..., 1] = 0.61
    b = np.zeros((1, 3, 1, 3), dtype=np.float32)
    b[..., 2] = 0.91
    if channels == 4:
        a = np.concatenate((a, np.full((*a.shape[:-1], 1), 0.7, dtype=np.float32)), axis=-1)
    else:
        a = a[..., :channels]
    reports: list[tuple[Mapping[str, object], bytes | None]] = []

    def capture(name: str, data: Mapping[str, object], blob: bytes | None) -> None:
        assert name == "preview"
        reports.append((data, blob))

    registry = TypeRegistry()
    registry.register(IMAGE_TYPE)
    with use_reporter(capture):
        left, right = registry.wrap(IMAGE_TYPE, a), registry.wrap(IMAGE_TYPE, b)
        result = NativeImageCompare.execute(input_values={"image_a": left, "image_b": right})
        assert result["image_a"] is left and result["image_b"] is right
        empty = registry.wrap(IMAGE_TYPE, np.empty((0, 2, 3, 3)))
        result = NativeImageCompare.execute(input_values={"image_a": empty})
        assert result["image_a"] is empty and result["image_b"] is ABSENT
    assert [(data["stream"], data["frameIndex"], data["frameCount"]) for data, _ in reports] == [
        ("image_a", 0, 2),
        ("image_a", 1, 2),
        ("image_b", 0, 1),
    ]
    for (_, blob), pixels in zip(reports, (a[0], a[1], b[0]), strict=True):
        assert blob is not None
        with Image.open(BytesIO(blob)) as decoded:
            expected = (pixels * 255).astype(np.uint8)
            if expected.shape[-1] == 1:
                expected = expected[..., 0]
            np.testing.assert_array_equal(np.array(decoded), expected)
