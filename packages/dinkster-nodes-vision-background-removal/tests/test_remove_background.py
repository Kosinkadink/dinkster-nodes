import pytest
import torch
from dinkster_vision_background_removal import RemoveBackground


def test_foreground_mask_uses_the_requested_model_resolution():
    class Model:
        def encode_image(self, image, *, image_size):
            assert image_size == 320
            return image[..., 1]

    image = torch.tensor([[[[0.1, 0.8, 0.2], [0.7, 0.3, 0.9]]]])
    result = RemoveBackground.execute(bg_removal_model=Model(), image=image, resolution=320)
    torch.testing.assert_close(result["mask"], torch.tensor([[[0.8, 0.3]]]))
    with pytest.raises(ValueError, match="multiple of 32"):
        RemoveBackground.execute(bg_removal_model=Model(), image=image, resolution=321)
