"""Explicit sequence modes must never silently run the unsplit model."""

import importlib.util

import pytest
import torch
from dinkster_api.v1 import initialize_inference_process
from dinkster_core.models.device_routing import ExecutionPreferences


@pytest.mark.parametrize(("strategy", "mode"), [("ring", "ring"), ("sequence", "ulysses")])
def test_sequence_preference(monkeypatch, strategy, mode):
    initialize_inference_process()
    from dinkster_inference import model_management, patcher_extension
    from dinkster_inference.ldm.minimax.model import MiniMaxH3Model
    from dinkster_inference.model_patcher import ModelPatcher

    devices = [torch.device("cuda", index) for index in range(4)]
    monkeypatch.setattr(model_management, "get_all_torch_devices", lambda **kw: devices)

    def load():
        root = torch.nn.Module()
        body = MiniMaxH3Model.__new__(MiniMaxH3Model)
        torch.nn.Module.__init__(body)
        body.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        root.diffusion_model = body
        return ModelPatcher(root, devices[0], torch.device("cpu"))

    model = load()
    model.cached_patcher_init = (load, ())
    run = ExecutionPreferences.execute
    with pytest.raises(ValueError, match="at least two"):
        run(model=model, strategy=strategy, gpu_count="limit", max_gpus=1)
    if importlib.util.find_spec("dinkster_inference.ldm.minimax.sequence_split") is None:
        with pytest.raises(RuntimeError, match="0.1.22"):
            run(model=model, strategy=strategy)
        return
    for count, expected in [("auto", 4), ("limit", 2)]:
        patched = run(model=model, strategy=strategy, gpu_count=count, max_gpus=2)["MODEL"]
        peers = patched.get_additional_models_with_key("multigpu")
        assert [peer.load_device for peer in peers] == devices[1:expected]
        (wrapper,) = patched.get_all_wrappers(patcher_extension.WrappersMP.CALC_COND_BATCH)
        assert wrapper.__self__.mode == mode
    assert not model.get_additional_models_with_key("multigpu")
