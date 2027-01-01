"""Reference samples for ordinary Lanczos on explicitly cropped BCHW inputs."""

import numpy as np
import torch
from PIL import Image


def lanczos_pixels(source: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if not hasattr(torch.ops.aten, "_upsample_lanczos2d_aa"):
        pixels = (source.movedim(1, -1).clamp(0, 1) * 255).byte().numpy()
        frames = []
        for frame in pixels:
            image = Image.fromarray(frame[..., 0] if frame.shape[-1] == 1 else frame)
            frames.append(np.array(image.resize((width, height), Image.Resampling.LANCZOS)))
        return (
            torch.from_numpy(np.stack(frames))
            .reshape(len(source), height, width, -1)
            .movedim(3, 1)
            .float()
            / 255
        )

    def filter_planes(planes: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(
            planes, size=(height, width), mode="lanczos", antialias=True
        )

    if source.shape[1] == 4:
        opacity = filter_planes(source[:, 3:])
        color = filter_planes(source[:, :3] * source[:, 3:])
        straight = torch.where(opacity > 0, color / opacity, 0)
        return torch.cat((straight, opacity), dim=1).clamp(0, 1)
    return filter_planes(source).clamp(0, 1)
