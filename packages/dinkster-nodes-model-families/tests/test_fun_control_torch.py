from unittest.mock import Mock

import torch
from dinkster_api.v1 import initialize_inference_process
from dinkster_model_families.misc_models.image_control_patches import ZImageFunControlnet
from dinkster_model_families.misc_models.lotus import LotusConditioning


def test_fun_control_inpaint_registers_one_patch_for_both_stages() -> None:
    initialize_inference_process()
    from dinkster_inference.ldm.lumina.controlnet import ZImage_Control

    model, patch, vae = Mock(), Mock(), Mock()
    model.get_model_object.return_value.percent_to_sigma.return_value = 1.0
    patch.model = Mock(spec=ZImage_Control)
    patch.model.additional_in_dim = 1
    vae.encode.return_value = torch.ones(1, 16, 2, 2)
    image = torch.rand(1, 16, 16, 4)
    result = ZImageFunControlnet.execute(
        model=model, model_patch=patch, vae=vae, inpaint_image=image
    )
    clone = model.clone.return_value
    assert result["MODEL"] is clone
    control = clone.set_model_noise_refiner_patch.call_args.args[0]
    clone.set_model_double_block_patch.assert_called_once_with(control)
    assert torch.equal(control.inpaint_image, image[..., :3])


def test_lotus_null_conditioning() -> None:
    (entry,) = LotusConditioning.execute()["conditioning"]
    embedding, metadata = entry
    assert metadata == {}
    assert embedding.shape == (1, 2, 1024)
    assert embedding[0, 0, 0].item() == -0.3134765625
    assert embedding[0, 1, -1].item() == 1.5009765625
