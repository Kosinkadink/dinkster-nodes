"""Optical flow for video deflickering and noise warping."""

import importlib
from typing import Any


class RaftOpticalFlow:
    """Execution-scoped RAFT state and pixel-coordinate flow resizing."""

    def __init__(self, model: Any) -> None:
        prefetch = importlib.import_module("dinkster_inference.model_prefetch")
        prefetch.cleanup_prefetch_queues()
        self.model = model
        self.state: dict[str, Any] = {}

    def _preprocess(self, image: Any, size: tuple[int, int]) -> Any:
        functional = importlib.import_module("torch.nn.functional")
        if image.shape[-2:] != size:
            image = functional.interpolate(
                image[None], size=size, mode="bilinear", align_corners=False
            )[0]
        return (image[None] * 2 - 1).to(self.model.dtype)

    def __call__(self, from_image: Any, to_image: Any) -> Any:
        functional = importlib.import_module("torch.nn.functional")
        _, height, width = from_image.shape
        size = (max(128, height // 8 * 8), max(128, width // 8 * 8))
        flow = self.model(
            self._preprocess(from_image, size), self._preprocess(to_image, size), self.state
        )[0]
        if size != (height, width):
            flow = functional.interpolate(
                flow[None], size=(height, width), mode="bilinear", align_corners=False
            )[0]
            flow[0] *= width / size[1]
            flow[1] *= height / size[0]
        return flow
