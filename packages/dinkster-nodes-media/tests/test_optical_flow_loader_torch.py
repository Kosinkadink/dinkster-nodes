"""Load torchvision checkpoints and preserve flow in source pixel coordinates."""

from pathlib import Path

import torch
import torch.nn.functional as functional
from dinkster_api.v1 import AssetRef, initialize_inference_process
from dinkster_assets import digest_file
from dinkster_media.video.deflicker import VideoDeflicker
from dinkster_media.video.optical_flow import OpticalFlowLoader
from dinkster_pack_helpers.optical_flow import RaftOpticalFlow
from safetensors.torch import save_file
from torchvision.models.optical_flow import raft_large


class _Resolver:
    def __init__(self, path: Path) -> None:
        self.path = path

    def resolve(self, _digest: str) -> Path:
        return self.path


def test_checkpoint_flow_matches_torchvision_in_source_pixel_units(tmp_path: Path) -> None:
    initialize_inference_process()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3705)
        reference = raft_large(weights=None, progress=False).eval()
        images = torch.rand(2, 3, 79, 139)
    path = tmp_path / "raft.safetensors"
    save_file(reference.state_dict(), path)
    asset = AssetRef(digest_file(path), path.name, path.stat().st_size, resolver=_Resolver(path))
    loaded = OpticalFlowLoader.execute(model_name=asset)["OPTICAL_FLOW"]
    raft = RaftOpticalFlow(loaded.model)
    size = (128, 136)
    with torch.inference_mode():
        resized = functional.interpolate(images, size=size, mode="bilinear", align_corners=False)
        expected = reference(resized[:1] * 2 - 1, resized[1:] * 2 - 1)[-1]
        expected = functional.interpolate(
            expected, size=(79, 139), mode="bilinear", align_corners=False
        )[0]
        expected[0] *= 139 / 136
        expected[1] *= 79 / 128
        actual = raft(images[0], images[1])
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    # A constant guide makes the temporal weight one regardless of the learned flow.
    # Neumann boundaries conserve the mean: 4/5 previous + 1/5 current per pass.
    # The finite iterative solve has spatial residuals even for constant input.
    frames = torch.tensor([0.2, 0.8, 0.4, 0.9])[:, None, None, None].expand(4, 35, 47, 3)
    guide = torch.zeros(3, 41, 55, 3)
    with torch.inference_mode():
        for direction, channels, values in (
            ("forward", 3, [0.2, 0.32, 0.336, 0.9]),
            ("bidirectional", 3, [0.312, 0.4, 0.368, 0.9]),
            ("forward", 1, [0.2, 0.32, 0.336, 0.9]),
            ("forward", 2, [0.2, 0.32, 0.336, 0.9]),
            ("forward", 4, [0.2, 0.32, 0.336, 0.9]),
        ):
            selected_frames = frames[..., :1].expand(-1, -1, -1, channels)
            selected_guide = guide[..., :1].expand(-1, -1, -1, channels)
            result = VideoDeflicker.execute(
                optical_flow=loaded,
                images=selected_frames,
                guide=selected_guide,
                strength=1.0,
                threshold=0.0,
                direction=direction,
            )["IMAGE"]
            expected_means = torch.tensor(values)[:, None].expand(4, channels)
            torch.testing.assert_close(result.mean((1, 2)), expected_means, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(result[3:], selected_frames[3:], rtol=0, atol=0)
        bypass = VideoDeflicker.execute(
            optical_flow=None,
            images=frames,
            strength=0.0,
            threshold=0.1,
            direction="bidirectional",
        )["IMAGE"]
        torch.testing.assert_close(bypass, frames, rtol=0, atol=0)
