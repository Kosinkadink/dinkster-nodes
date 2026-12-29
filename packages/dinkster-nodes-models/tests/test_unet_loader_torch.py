"""Diffusion model construction keeps owned source weights mutation-tracked."""

import asyncio
from pathlib import Path

import pytest
import torch
from dinkster_assets import MountDef, MountTable
from dinkster_models import model_file_loaders as loaders


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
def test_unet_loader_tracks_owned_weights_and_restores_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    loaders.initialize_inference_process()
    from dinkster_inference import ops, sd

    path = tmp_path / "model.safetensors"
    path.touch()
    mounts = MountTable()
    mounts.add(MountDef(id="unet", path=tmp_path), kind="model/diffusion")
    asset = mounts.bind_name(path.name, "model/diffusion")
    failure = error("construction failed")
    fail = False

    def construct(path: str, *, model_options: dict[str, object]) -> torch.nn.Module:
        assert not torch.is_grad_enabled()
        layer = ops.mixed_precision_ops({}, compute_dtype=torch.float32).Linear(
            4, 2, dtype=torch.float32, device="cpu"
        )
        layer.load_state_dict(
            {
                "weight": torch.ones(2, 4, dtype=torch.float8_e4m3fn),
                "weight_scale": torch.tensor(0.75),
                "bias": torch.tensor([0.5, -1.25]),
                "comfy_quant": torch.tensor(
                    list(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8
                ),
            },
            strict=False,
        )
        if fail:
            raise failure
        return layer

    monkeypatch.setattr(sd, "load_diffusion_model", construct)
    with torch.inference_mode():
        layer = loaders.UNETLoader.execute(unet_name=asset, weight_dtype="fp8_e4m3fn")["MODEL"]
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        for value in (layer.weight, layer.weight._qdata, layer.weight._params.scale, layer.bias):
            assert not value.is_inference()
        for value in (layer.weight._qdata, layer.weight._params.scale, layer.bias):
            version = value._version
            value.copy_(torch.full_like(value, 2))
            assert value._version > version
        fail = True
        with pytest.raises(error) as caught:
            loaders.UNETLoader.execute(unet_name=asset, weight_dtype="fp8_e4m3fn")
        assert caught.value is failure
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
    assert not torch.is_inference_mode_enabled() and torch.is_grad_enabled()
