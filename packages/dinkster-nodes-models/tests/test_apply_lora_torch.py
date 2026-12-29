"""Apply LoRA with real adapter files, CPU predictions and a separate text encoder."""

import sys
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
    zero = Record("1", {"strength_model": 1.0, "curve": Curve(((0.25, 0.0),), "step")})
    assert ApplyLora.execute(model=target, loras=Members([zero]))["MODEL"] is target
    # No asset is available. Report the incompatible sampler before resolving the file.
    active = Record("1", {"strength_model": 1.0, "curve": Curve(((0.25, 1.0),), "step")})
    with pytest.raises(RuntimeError, match="dinkster-inference.*model_hooks"):
        ApplyLora.execute(model=target, loras=Members([active]))


def test_model_schedule_without_strength_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    initialize_inference_process()
    monkeypatch.setitem(sys.modules, "dinkster_inference.strength_curve", None)

    def rows(*points: tuple[float, float]) -> Members[Record]:
        return Members([Record("1", {"strength_model": 1.0, "curve": Curve(points, "step")})])

    # No asset is available. Report the missing curve before resolving the file.
    with pytest.raises(RuntimeError, match="Update dinkster-inference"):
        ApplyLora.execute(model=object(), loras=rows((0.0, 1.0), (0.5, 0.0)))
    # A schedule of ones needs no curve and goes on to resolve its file.
    with pytest.raises(KeyError, match="lora_name"):
        ApplyLora.execute(model=object(), loras=rows((0.0, 1.0), (1.0, 1.0)))


@pytest.mark.parametrize("order", ["AB", "BA", "ABA"])
def test_ordered_predictions(tmp_path: Path, order: str) -> None:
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

    def asset(key, up):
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
        return LocalAssetRef(
            str(path), path.name, path.stat().st_size, str(path), resolver=resolver
        )

    def row(key, ref, gain, text_gain, curve):
        return Record(
            key,
            dict(
                lora_name=ref,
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
    a, b = asset("A", big), asset("B", 2.0)
    constant = Curve(((0.0, 1.0), (1.0, 1.0)), "step")
    if order == "ABA":
        # Reactivating the first A at the end loses B's +1 before cancellation.
        toggle = Curve(((0.0, 1.0), (0.5, 0.0), (0.75, 1.0)), "step")
        rows = [
            row("1", a, -1.0, -0.25, toggle),
            row("2", b, 0.5, 1.5, constant),
            row("3", a, 2.0 / big, 0.0, constant),
        ]
        expected = [(10.0, 3.0), (5.0, 16777218.0), (2.0, 3.0)]
    else:
        # An empty schedule keeps A's gain. B's +1 is lost in float32 if B runs first.
        first_a = row("1", a, -1.0, -0.25, Curve((), "step"))
        second_b = row("2", b, 0.25, 1.5, Curve(((0.25, 0.0), (0.5, 2.0)), "step"))
        rows = [first_a, second_b] if order == "AB" else [second_b, first_a]
        active = 1.0 if order == "AB" else 0.0
        # A sampler that returns to sigma 6 gets B's multiplier of that sigma again.
        expected = [(10.0, 0.0), (6.0, 0.0), (5.0, active), (6.0, 0.0), (2.0, active)]
    result = ApplyLora.execute(model=source, clip=clip, loras=Members(rows))
    first = ApplyLora.execute(model=source, loras=Members(rows[:1]))
    chained = ApplyLora.execute(model=first["MODEL"], loras=Members(rows[1:]))
    x = torch.tensor([[[[1.0, 2.0]]]])

    class Guider(samplers.CFGGuider):
        def outer_sample(self, noise, latent_image, sampler, sigmas, *args, **kwargs):
            samplers.process_conds(model, noise, self.conds, cpu)
            self.model_patcher.pre_run()
            try:
                for sigma, scale in expected:
                    options = {
                        **self.model_options,
                        "transformer_options": {"sample_sigmas": sigmas},
                    }
                    predictions = samplers.calc_cond_batch(
                        model, list(self.conds.values()), x, torch.tensor([sigma]), options
                    )
                    assert len(predictions) == 2
                    for prediction in predictions:
                        torch.testing.assert_close(prediction, x * scale, rtol=0, atol=0)
            finally:
                self.model_patcher.clean_hooks()
            return latent_image

    for output in (result, chained):
        guider = Guider(output["MODEL"])
        guider.set_conds([[None, {}]], [[None, {}]])
        guider.sample(x, x, None, torch.tensor([sigma for sigma, _ in expected] + [0.0]))
        assert torch.equal(model.apply_model(x, None, {}), x * big)
    patched = result["CLIP"].patcher
    patched.patch_model(cpu)
    try:
        assert text.encoder(torch.ones(1, 1)).item() == 10.0
    finally:
        patched.unpatch_model()
    assert text.encoder(torch.ones(1, 1)).item() == 5.0
