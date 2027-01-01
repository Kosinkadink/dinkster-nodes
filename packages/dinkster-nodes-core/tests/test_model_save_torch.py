"""Model exports retain the live model and write weights on every invocation."""

from pathlib import Path

import pytest
import torch
from dinkster_api.v1 import initialize_inference_process
from dinkster_assets import MountDef, MountTable
from dinkster_core.models.model_file_savers import CLIPSave, ModelSave
from dinkster_schema.reporting import capture_saved_artifacts
from safetensors import safe_open
from safetensors.torch import load_file


def test_save_model_returns_original_storage_and_still_writes_each_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initialize_inference_process()
    from dinkster_inference.model_base import BaseModel
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.supported_models_base import BASE

    config = BASE(
        {
            "image_size": 8,
            "in_channels": 4,
            "out_channels": 4,
            "model_channels": 32,
            "num_res_blocks": 1,
            "channel_mult": [1],
            "use_spatial_transformer": True,
            "context_dim": 32,
            "transformer_depth": [0],
            "transformer_depth_output": [0, 0],
            "transformer_depth_middle": 0,
        }
    )
    config.unet_config["num_head_channels"] = 32
    model = BaseModel(config, device=torch.device("cpu"))
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            parameter.fill_((index + 1) / 100)
    patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    before = {name: tensor.clone() for name, tensor in patcher.state_dict_for_saving().items()}
    pointers = {name: tensor.data_ptr() for name, tensor in model.state_dict().items()}
    output = tmp_path / "output"
    output.mkdir()
    snapshot = tmp_path / "mounts.json"
    mounts = MountTable(snapshot, index_root=tmp_path / "index")
    mounts.add(MountDef("output", output, mode="readwrite"))
    mounts.scan("output")
    mounts.select_output_mount("output")
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))

    for attempt in (1, 2):
        with capture_saved_artifacts() as artifacts:
            result = ModelSave.execute(model=patcher, filename_prefix="model")
        assert result["model"] is patcher
        assert len(artifacts) == 1
        assert {name: tensor.data_ptr() for name, tensor in model.state_dict().items()} == pointers
        saved = load_file(str(output / f"model_{attempt:05d}_.safetensors"))
        assert saved.keys() == before.keys()
        for name, expected in before.items():
            torch.testing.assert_close(saved[name], expected, rtol=0, atol=0)


@pytest.mark.parametrize("disable_metadata", [False, True])
def test_encoder_export_retains_tokenizer_data_when_optional_metadata_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_metadata: bool
) -> None:
    initialize_inference_process()
    from dinkster_inference import cli_args
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.sd import CLIP

    clip = CLIP(no_init=True)
    clip.cond_stage_model = torch.nn.Linear(2, 3, bias=False)
    weights = torch.arange(6, dtype=torch.float32).reshape(3, 2) / 7
    with torch.no_grad():
        clip.cond_stage_model.weight.copy_(weights)
    clip.patcher = ModelPatcher(
        clip.cond_stage_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
    )
    clip.patcher.is_clip = True
    clip.tokenizer = torch.nn.Module()
    clip.tokenizer_metadata = {"qwen_tokenizer_json": '{"tokens":["first","second"]}'}
    output = tmp_path / "output"
    output.mkdir()
    snapshot = tmp_path / "mounts.json"
    mounts = MountTable(snapshot, index_root=tmp_path / "index")
    mounts.add(MountDef("output", output, mode="readwrite"))
    mounts.scan("output")
    mounts.select_output_mount("output")
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    monkeypatch.setattr(cli_args.args, "disable_metadata", disable_metadata)

    with capture_saved_artifacts():
        CLIPSave.execute(clip=clip, filename_prefix="encoder")
    with safe_open(output / "encoder_00001_.safetensors", framework="pt") as saved:
        assert saved.metadata()["qwen_tokenizer_json"] == '{"tokens":["first","second"]}'
        torch.testing.assert_close(saved.get_tensor("weight"), weights, rtol=0, atol=0)
