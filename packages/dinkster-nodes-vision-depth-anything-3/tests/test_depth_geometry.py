from types import SimpleNamespace

import torch
from dinkster_api.v1 import Record, initialize_inference_process
from dinkster_vision_depth_anything_3 import DA3Inference


def test_mono_depth_and_camera_return_to_original_frame_coordinates(monkeypatch):
    initialize_inference_process()
    monkeypatch.setattr("dinkster_inference.model_management.load_model_gpu", lambda model: None)

    class Depth:
        dtype = torch.float32

        def __call__(self, pixels):
            # The black and white frames have different depths after normalization.
            value = 2.0 if pixels.mean() < 0 else 5.0
            return {
                "depth": torch.full((1, 2, 3), value),
                "intrinsics": torch.tensor([[14, 0, 7], [0, 7, 3.5], [0, 0, 1]]),
            }

    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=Depth()))
    images = torch.stack([torch.zeros(8, 20, 3), torch.ones(8, 20, 3)])
    geometry = DA3Inference.execute(
        da3_model=model, image=images, resolution=28, mode=Record("mono", {})
    )["da3_geometry"]
    torch.testing.assert_close(
        geometry["depth"], torch.tensor([2.0, 5.0])[:, None, None].expand(2, 8, 20)
    )
    # The model sees 28 x 14 pixels, so the axes scale independently.
    camera = torch.tensor([[10.0, 0, 5], [0, 4, 2], [0, 0, 1]])
    torch.testing.assert_close(geometry["intrinsics"], camera.expand(2, 3, 3))
