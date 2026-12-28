"""Exercise the ordinary helper with real Qwen forwards and shared CPU admission.

Requires the inference caller branch on PYTHONPATH, including its tools fixtures.
Reduced deterministic weights prove integration, never model quality or speed.
"""
# ruff: noqa: E402

from types import SimpleNamespace

import pytest
import torch
from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_api.v1 import Record
from dinkster_inference import model_management, sd, sd1_clip
from dinkster_inference.block_placement import PlacementRefused
from dinkster_inference.model_state import ModelState
from dinkster_inference.qwen_placement import QwenRanges
from dinkster_inference.text_encoders import llama
from dinkster_inference.text_encoders.token_stream import stream_generated_tokens
from dinkster_pack_helpers import text_generation

from tools.qwen_checkpoint_probe import checkpoint_inventory, load_checkpoint, smoke_checkpoint


@pytest.fixture
def clip(monkeypatch):
    torch.set_num_threads(1)
    with smoke_checkpoint() as directory:
        model = load_checkpoint(checkpoint_inventory(directory, capacity=16))
    target = SimpleNamespace(
        params={},
        clip=lambda **kwargs: sd1_clip.SD1ClipModel(
            **kwargs,
            clip_model=sd1_clip.SDClipModel,
            model_class=lambda *args: model,
            special_tokens={"pad": 0},
        ),
        tokenizer=lambda **kwargs: SimpleNamespace(),
    )
    clip = sd.CLIP(
        target,
        model_options={"load_device": torch.device("cpu"), "dtype": torch.float32},
        disable_dynamic=True,
    )
    # Tokenizer and worker feedback are external boundaries; generation is real.
    monkeypatch.setattr(
        clip, "tokenize", lambda *args, **kwargs: {"l": [[(3, 1), (11, 1), (5, 1), (23, 1)]]}
    )
    monkeypatch.setattr(clip, "decode", lambda ids: ",".join(map(str, ids)))
    monkeypatch.setattr(text_generation, "initialize_inference_process", lambda: None)
    monkeypatch.setattr(text_generation, "report_progress", lambda *args, **kwargs: None)
    yield clip
    model_management.unload_model_and_clones(clip.patcher, all_devices=True)


@torch.inference_mode()
def test_ordinary_helper_split_and_default_cleanup(clip, monkeypatch):
    options = dict(clip=clip, prompt="hello", max_length=3, sampling_mode=Record("off", {}))
    expected, reasoning, state = text_generation.generate_prompt(**options)
    assert reasoning == "" and isinstance(state, ModelState)
    original = clip.cond_stage_model.clip_l.transformer
    weights = {key: value.clone() for key, value in original.state_dict().items()}
    executions = []
    forward = QwenRanges.forward

    def observe(self, *args, **kwargs):
        executions.append(self)
        assert self.active
        assert [(span.first, span.last) for span in self.spans] == [(0, 1), (1, 3)]
        assert [str(device) for device in self.devices] == ["cpu:0", "cpu:1"]
        assert not self.replay_enabled
        return forward(self, *args, **kwargs)

    monkeypatch.setattr(QwenRanges, "forward", observe)
    split = {"devices": ["cpu:0", "cpu:1"], "counts": [1, 2]}
    callbacks = []
    report = llama.report_generated_tokens

    def record(ids):
        callbacks.append(ids[:])
        report(ids)

    monkeypatch.setattr(llama, "report_generated_tokens", record)
    actual, reasoning, state = text_generation.generate_prompt(**options, weight_split=split)
    assert actual == expected and reasoning == "" and state is None
    assert len(callbacks) == 3 and clip.decode(callbacks[-1]) == actual
    assert executions and all(not scope.active for scope in executions)
    assert all(
        patcher not in model_management.loaded_models()
        for scope in executions
        for patcher in scope.patchers
    )
    assert clip.cond_stage_model.clip_l.transformer is original

    def fail(ids):
        raise RuntimeError("cancelled token consumer")

    with pytest.raises(RuntimeError, match="cancelled token consumer"):
        with torch.inference_mode(), stream_generated_tokens(fail):
            clip.generate(clip.tokenize("hello"), do_sample=False, max_length=3, weight_split=split)
    assert all(not scope.active for scope in executions)
    assert all(
        patcher not in model_management.loaded_models()
        for scope in executions
        for patcher in scope.patchers
    )
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
    assert text_generation.generate_prompt(**options)[0] == expected
    empty = ModelState()
    assert text_generation.generate_prompt(**options, weight_split=split, model_state=empty) == (
        expected,
        "",
        None,
    )
    assert empty.metadata == {} and empty.tensors == {}
    continuation = ModelState(metadata={"length": 4})
    with pytest.raises(ValueError, match="ModelState"):
        text_generation.generate_prompt(**options, weight_split=split, model_state=continuation)
    with pytest.raises(PlacementRefused, match="ModelState"):
        clip.generate(clip.tokenize("hello"), weight_split=split, state=continuation)
    assert continuation.metadata == {"length": 4}
    with pytest.raises(PlacementRefused):
        clip.generate(clip.tokenize("hello"), weight_split={**split, "counts": [1, 1]})
    assert not torch.cuda.is_initialized()
