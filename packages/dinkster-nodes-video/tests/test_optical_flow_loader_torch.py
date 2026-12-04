"""Load torchvision checkpoints and preserve flow in source pixel coordinates."""

from pathlib import Path

import torch
import torch.nn.functional as functional
from dinkster_api.v1 import AssetRef, initialize_inference_process
from dinkster_assets import digest_file
from dinkster_video.optical_flow import OpticalFlowLoader, RaftOpticalFlow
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
