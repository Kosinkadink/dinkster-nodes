"""Exported loaders keep owned source weights mutation-tracked."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dinkster_assets import MountDef, MountTable
from dinkster_models import model_file_loaders as loaders


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize(
    "route", ["unet", "checkpoint", "unclip", "image_only", "hook", "hook_only"]
)
def test_loaders_track_owned_weights_and_restore_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException], route: str
) -> None:
    loaders.initialize_inference_process()
    from dinkster_inference import ops, sd
    from dinkster_models.hook_checkpoint import (
        CreateHookModelAsLora,
        CreateHookModelAsLoraModelOnly,
    )
    from dinkster_sd.model_file_loaders import ImageOnlyCheckpointLoader, unCLIPCheckpointLoader

    path = tmp_path / "model.safetensors"
    path.touch()
    kind = "model/diffusion" if route == "unet" else "model/checkpoint"
    mounts = MountTable()
    mounts.add(MountDef(id="weights", path=tmp_path), kind=kind)
    asset = mounts.bind_name(path.name, kind)
    failure = error("construction failed")
    fail = False
    created: list[torch.nn.Module] = []
    components: dict[str, object] = {}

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
        created.append(layer)
        return layer

    def checkpoint(path: str, **options: object) -> tuple[object, object, object, object]:
        layer = construct(path, model_options={})
        components.update(
            CLIP=SimpleNamespace(patcher=SimpleNamespace(model=torch.nn.Linear(3, 2))),
            VAE=SimpleNamespace(first_stage_model=torch.nn.Linear(2, 1)),
            CLIP_VISION=torch.tensor([0.25, -0.75]),
        )
        return (
            SimpleNamespace(model=layer) if route.startswith("hook") else layer,
            components["CLIP"] if options["output_clip"] else None,
            components["VAE"],
            components["CLIP_VISION"] if options.get("output_clipvision") else None,
        )

    def execute(asset: object) -> dict[str, object]:
        if route == "unet":
            return dict(loaders.UNETLoader.execute(unet_name=asset, weight_dtype="fp8_e4m3fn"))
        if route == "hook":
            return dict(
                CreateHookModelAsLora.execute(
                    ckpt_name=asset, strength_model=0.75, strength_clip=-0.25
                )
            )
        if route == "hook_only":
            return dict(
                CreateHookModelAsLoraModelOnly.execute(ckpt_name=asset, strength_model=0.75)
            )
        node = {
            "checkpoint": loaders.CheckpointLoaderSimple,
            "unclip": unCLIPCheckpointLoader,
            "image_only": ImageOnlyCheckpointLoader,
        }[route]
        return dict(node.execute(ckpt_name=asset))

    monkeypatch.setattr(sd, "load_diffusion_model", construct)
    monkeypatch.setattr(sd, "load_checkpoint_guess_config", checkpoint)
    with torch.inference_mode():
        loaded = execute(asset)
        layer = created[-1]
        if route.startswith("hook"):
            weights = loaded["HOOKS"].hooks[-1].weights
            for name, (_, (value,)) in weights.items():
                assert not value.is_inference()
                # Metadata is serialized anew; tensor payloads keep their source storage.
                if name != "comfy_quant":
                    assert value.data_ptr() == layer.state_dict()[name].data_ptr()
            clip_weights = loaded["HOOKS"].hooks[-1].weights_clip
            for name, (_, (value,)) in clip_weights.items():
                assert not value.is_inference()
                assert (
                    value.data_ptr()
                    == components["CLIP"].patcher.model.state_dict()[name].data_ptr()
                )
            cached = execute(asset)["HOOKS"].hooks[-1].weights
            assert cached["bias"][1][0] is weights["bias"][1][0]
        else:
            assert loaded["MODEL"] is layer
            if route != "unet":
                assert loaded["VAE"] is components["VAE"]
                if route != "image_only":
                    assert loaded["CLIP"] is components["CLIP"]
                if route in ("unclip", "image_only"):
                    assert loaded["CLIP_VISION"] is components["CLIP_VISION"]
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        for value in (layer.weight, layer.weight._qdata, layer.weight._params.scale, layer.bias):
            assert not value.is_inference()
        for value in (layer.weight._qdata, layer.weight._params.scale, layer.bias):
            version = value._version
            value.copy_(torch.full_like(value, 2))
            assert value._version > version
        fail = True
        failed_path = tmp_path / "failed.safetensors"
        failed_path.touch()
        failed_asset = mounts.bind_name(failed_path.name, kind)
        with pytest.raises(error) as caught:
            execute(failed_asset)
        assert caught.value is failure
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        fail = False
        retried = execute(failed_asset)
        value = (
            retried["HOOKS"].hooks[-1].weights["bias"][1][0]
            if route.startswith("hook")
            else retried["MODEL"].bias
        )
        assert not value.is_inference()
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
    assert not torch.is_inference_mode_enabled() and torch.is_grad_enabled()
