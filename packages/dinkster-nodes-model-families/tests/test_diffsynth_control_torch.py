from unittest.mock import Mock

import torch
from dinkster_model_families.qwen.image_control_patches import QwenImageDiffsynthControlnet


def test_diffsynth_patches_clone_with_rgb_and_inverted_mask() -> None:
    model, patch, vae = Mock(), Mock(), Mock()
    model.get_model_object.return_value.percent_to_sigma.side_effect = lambda value: 1 - value
    patch.model.additional_in_dim = 0
    image = torch.rand(1, 16, 16, 4)
    mask = torch.rand(1, 16, 16)
    result = QwenImageDiffsynthControlnet.execute(
        model=model,
        model_patch=patch,
        vae=vae,
        image=image,
        mask=mask,
        strength=0.5,
        start_percent=0.25,
        end_percent=0.75,
    )
    clone = model.clone.return_value
    assert result["MODEL"] is clone
    model.set_model_double_block_patch.assert_not_called()
    control = clone.set_model_double_block_patch.call_args.args[0]
    assert control.strength == 0.5
    assert control.sigma_range == (0.75, 0.25)
    assert torch.equal(control.mask, 1 - mask[:, None, None])
    assert torch.equal(vae.encode.call_args.args[0], image[..., :3])
