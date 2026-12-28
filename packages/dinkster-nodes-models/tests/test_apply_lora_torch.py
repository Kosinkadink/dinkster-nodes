"""Apply LoRA with real adapter files, CPU predictions and a separate text encoder."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dinkster_api.v1 import (
    ABSENT,
    Curve,
    LocalAssetRef,
    Members,
    Record,
    initialize_inference_process,
)
from dinkster_models.lora_file_loaders import ApplyLora
from safetensors.torch import save_file


def test_connected_targets_without_model_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    initialize_inference_process()
    from dinkster_inference.samplers import CFGGuider

    monkeypatch.delattr(CFGGuider, "supports_model_hooks", raising=False)
    target = object()
    rows = Members([Record("1", {"strength_clip": 0.0, "strength_model": 0.0})])
    assert ApplyLora.execute(model=target, loras=rows) == {"MODEL": target, "CLIP": ABSENT}
    assert ApplyLora.execute(clip=target, loras=rows) == {"MODEL": ABSENT, "CLIP": target}
    with pytest.raises(ValueError, match="Connect"):
        ApplyLora.execute(loras=rows)
    # No asset is available. Report the incompatible sampler before resolving the file.
    active = Record("1", {"strength_model": 1.0, "curve": Curve(((0.25, 1.0),), "step")})
    with pytest.raises(RuntimeError, match="dinkster-inference.*model_hooks"):
        ApplyLora.execute(model=target, loras=Members([active]))


@pytest.mark.parametrize("reverse", [False, True])
def test_ordered_predictions(tmp_path: Path, reverse: bool) -> None:
    initialize_inference_process()
    from dinkster_inference import samplers
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.sd import CLIP

    cpu = torch.device("cpu")
    big = float(2**24)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
            self.diffusion_model[0].weight.data.fill_(big)
            self.current_patcher = None
            self.model_config = SimpleNamespace(unet_config={})
            self.model_sampling = SimpleNamespace(percent_to_sigma=lambda p: 10 * (1 - p))

        def apply_model(self, x, timestep, transformer_options):
            return self.diffusion_model(x.movedim(1, -1)).movedim(-1, 1)

        def memory_required(self, *args, **kwargs):
            return 0

    def row(key, up, gain, text_gain, curve):
        path = tmp_path / f"{key}.safetensors"
        save_file(
            {
                "diffusion_model.0.lora_up.weight": torch.tensor([[up]]),
                "diffusion_model.0.lora_down.weight": torch.ones(1, 1),
                "text_encoders.encoder.0.lora_up.weight": torch.tensor([[4.0]]),
                "text_encoders.encoder.0.lora_down.weight": torch.ones(1, 1),
            },
            path,
        )
        resolver = SimpleNamespace(resolve_local=lambda binding: (path, None))
        asset = LocalAssetRef(
            str(path), path.name, path.stat().st_size, str(path), resolver=resolver
        )
        return Record(
            key,
            dict(
                lora_name=asset,
                strength_model=gain,
                strength_clip=text_gain,
                curve=curve,
            ),
        )

    model = Model()
    source = ModelPatcher(model, cpu, cpu)
    clip = CLIP(no_init=True)
    text = torch.nn.Module()
    text.encoder = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    text.encoder[0].weight.data.fill_(5.0)
    clip.cond_stage_model = text
    clip.patcher = ModelPatcher(text, cpu, cpu)
    clip.tokenizer = clip.layer_idx = clip.apply_hooks_to_conds = None
    clip.tokenizer_metadata = {}
    clip.tokenizer_options = {}
    clip.use_clip_schedule = False
    # Constant A cancels the base. At 50% B adds 1, lost in float32 if B runs first.
    a = row("1", big, -1.0, -0.25, Curve(((0.0, 1.0), (1.0, 1.0)), "step"))
    b = row("2", 2.0, 0.25, 1.5, Curve(((0.25, 0.0), (0.5, 2.0)), "step"))
    rows = [b, a] if reverse else [a, b]
    result = ApplyLora.execute(model=source, clip=clip, loras=Members(rows))
    first = ApplyLora.execute(model=source, loras=Members(rows[:1]))
    chained = ApplyLora.execute(model=first["MODEL"], loras=Members(rows[1:]))
    x = torch.tensor([[[[1.0, 2.0]]]])

    class Guider(samplers.CFGGuider):
        def outer_sample(self, noise, latent_image, sampler, sigmas, *args, **kwargs):
            for entries in self.conds.values():
                for hook in entries[0]["hooks"].hooks:
                    hook.initialize_timesteps(model)
            self.model_patcher.pre_run()
            try:
                active = 0.0 if reverse else 1.0
                for sigma, scale in [(10.0, 0.0), (6.0, 0.0), (5.0, active), (2.0, active)]:
                    options = {
                        **self.model_options,
                        "transformer_options": {"sample_sigmas": sigmas},
                    }
                    predictions = samplers.calc_cond_batch(
                        model, list(self.conds.values()), x, torch.tensor([sigma]), options
                    )
                    for prediction in predictions:
                        torch.testing.assert_close(prediction, x * scale, rtol=0, atol=0)
            finally:
                self.model_patcher.clean_hooks()
            return latent_image

    for output in (result, chained):
        guider = Guider(output["MODEL"])
        guider.inner_set_conds({"positive": [[None, {}]], "negative": [[None, {}]]})
        guider.sample(x, x, None, torch.tensor([10.0, 6.0, 5.0, 2.0, 0.0]))
        assert torch.equal(model.apply_model(x, None, {}), x * big)
    patched = result["CLIP"].patcher
    patched.patch_model(cpu)
    try:
        assert text.encoder(torch.ones(1, 1)).item() == 10.0
    finally:
        patched.unpatch_model()
    assert text.encoder(torch.ones(1, 1)).item() == 5.0
