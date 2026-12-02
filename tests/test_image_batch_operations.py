from __future__ import annotations

import numpy as np
from dinkster_image.batch import ImageBatchToList, ImageListToBatch, ImageRebatch


def _image(values: list[float], *, height: int = 1, width: int = 1) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape((-1, 1, 1, 1))
    return array.repeat(height, axis=1).repeat(width, axis=2)


def _frames(value: object) -> list[float]:
    array = np.asarray(value)
    return [float(item) for item in array[:, 0, 0].reshape(-1)]


def test_image_list_conversions_and_rebatch_preserve_frame_order() -> None:
    image = _image([1, 2, 3], height=2, width=2)
    values = ImageBatchToList.execute(image=image)["images"]
    assert isinstance(values, list)
    assert [np.asarray(item).shape for item in values] == [(1, 2, 2, 1)] * 3
    np.testing.assert_array_equal(ImageListToBatch.execute(images=values)["image"], image)

    source = [_image([0, 1]), _image([2, 3, 4])]
    rebatched = ImageRebatch.execute(images=source, batch_size=2)["images"]
    assert isinstance(rebatched, list)
    assert [_frames(item) for item in rebatched] == [[0, 1], [2, 3], [4]]
