"""Run chained bypass nodes with tiny on-disk LoRAs and real CPU patchers."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from dinkster_api.v1 import LocalAssetRef, initialize_inference_process
from dinkster_models.lora_file_loaders import LoraLoaderBypass, LoraLoaderBypassModelOnly
from safetensors.torch import save_file


@pytest.mark.parametrize("with_clip", [False, True])
def test_bypass_chain(tmp_path: Path, with_clip: bool) -> None:
    initialize_inference_process()
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.sd import CLIP

    cpu = torch.device("cpu")

    def patcher(name: str, base: list[float]) -> Any:
        root = torch.nn.Module()
        layer = torch.nn.Linear(2, 2, bias=False)
        layer.weight = torch.nn.Parameter(torch.tensor([[v, 0.0] for v in base]))
        root.add_module(name, torch.nn.Sequential(layer))
        root.model_config = SimpleNamespace(unet_config={})
        return ModelPatcher(root, cpu, cpu)

    def asset(name: str, down: list[float], model: list[float], clip: list[float]) -> LocalAssetRef:
        path = tmp_path / name
        weights = {}
        targets = {"diffusion_model.0": model}
        if with_clip:
            targets["text_encoders.encoder.0"] = clip
        for prefix, up in targets.items():
            weights[prefix + ".lora_down.weight"] = torch.tensor([down])
            weights[prefix + ".lora_up.weight"] = torch.tensor(up).reshape(2, 1)
        save_file(weights, path)
        resolver = SimpleNamespace(resolve_local=lambda binding: (path, None))
        return LocalAssetRef(str(path), name, path.stat().st_size, name, resolver=resolver)

    def load(inputs: dict[str, Any], file: object, sm: float, sc: float) -> Any:
        if with_clip:
            return LoraLoaderBypass.execute(
                model=inputs["MODEL"],
                clip=inputs["CLIP"],
                lora_name=file,
                strength_model=sm,
                strength_clip=sc,
            )
        return LoraLoaderBypassModelOnly.execute(
            model=inputs["MODEL"], lora_name=file, strength_model=sm
        )

    # For input [1, 2], A reads 1 and B reads 2. The first model output checks
    # float32 order: adding 1 before cancelling 2**24 would round it away.
    big = float(2**24)
    original = {"MODEL": patcher("diffusion_model", [big, 3.0])}
    if with_clip:
        clip = CLIP(no_init=True)
        clip.patcher = patcher("encoder", [5.0, -2.0])
        clip.cond_stage_model = clip.patcher.model
        clip.tokenizer = clip.layer_idx = clip.apply_hooks_to_conds = None
        clip.tokenizer_metadata = {}
        clip.tokenizer_options = {}
        clip.use_clip_schedule = False
        original["CLIP"] = clip
    a = asset("a.safetensors", [1.0, 0.0], [-2 * big, 6.0], [4.0, -8.0])
    b = asset("b.safetensors", [0.0, 1.0], [-2.0, 4.0], [2.0, 6.0])
    first = load(original, a, 0.5, -0.5)
    stacked = load(first, b, -0.25, 1.5)
    zero = load(stacked, object(), 0.0, 0.0)
    assert all(zero[key] is stacked[key] for key in original)

    x = torch.tensor([[1.0, 2.0]])
    for handles, model_out, clip_out in (
        (stacked, [1.0, 4.0], [9.0, 20.0]),
        (first, [0.0, 6.0], [3.0, 2.0]),
        (stacked, [1.0, 4.0], [9.0, 20.0]),
    ):
        cases = [(handles["MODEL"], "diffusion_model", model_out, [big, 3.0])]
        if with_clip:
            cases.append((handles["CLIP"].patcher, "encoder", clip_out, [5.0, -2.0]))
        for current, name, expected, base in cases:
            layer = getattr(current.model, name)[0]
            weight = torch.tensor([[v, 0.0] for v in base])
            current.patch_model(cpu)
            try:
                assert torch.equal(layer(x), torch.tensor([expected]))
                assert torch.equal(layer.weight, weight)
            finally:
                current.unpatch_model()
            assert torch.equal(layer(x), torch.tensor([base]))
