"""Exercise the ordinary helper with real Qwen forwards and shared CPU admission.

Requires the inference caller branch on PYTHONPATH, including its tools fixtures.
Reduced deterministic weights prove integration, never model quality or speed.
"""
# ruff: noqa: E402

import asyncio
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_api.v1 import Item, Members, Record
from dinkster_inference import model_management, ops, sd, sd1_clip
from dinkster_inference.block_placement import PlacementRefused
from dinkster_inference.model_state import SAVED_STATES, ModelState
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
    )
    # Tokenizer and worker feedback are external boundaries; generation is real.
    monkeypatch.setattr(
        sd.CLIP, "tokenize", lambda *args, **kwargs: {"l": [[(3, 1), (11, 1), (5, 1), (23, 1)]]}
    )
    monkeypatch.setattr(sd.CLIP, "decode", lambda self, ids: ",".join(map(str, ids)))
    monkeypatch.setattr(text_generation, "initialize_inference_process", lambda: None)
    monkeypatch.setattr(text_generation, "report_progress", lambda *args, **kwargs: None)
    yield clip
    model_management.unload_model_and_clones(clip.patcher, all_devices=True)


@pytest.fixture(params=["raw", "klein"])
def real_clip(request):
    from dinkster_inference.text_encoders.anima import Qwen3Tokenizer
    from dinkster_inference.text_encoders.flux import KleinTokenizer8B

    torch.set_num_threads(1)
    model = llama.Qwen3_8B(
        dict(
            vocab_size=151936,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=256,
        ),
        torch.float32,
        "cpu",
        ops.disable_weight_init,
    )
    model.model.config.stop_tokens = []
    generator = torch.Generator().manual_seed(2374)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.02)
            if "norm" in name:
                parameter.add_(1)
    target = SimpleNamespace(
        clip=sd1_clip.SD1ClipModel,
        tokenizer=(
            KleinTokenizer8B
            if request.param == "klein"
            else lambda **kwargs: sd1_clip.SD1Tokenizer(
                name="qwen3_8b", tokenizer=Qwen3Tokenizer, **kwargs
            )
        ),
        params=dict(
            name="qwen3_8b",
            clip_model=sd1_clip.SDClipModel,
            model_class=lambda *args: model,
            textmodel_json_config={},
            special_tokens={"pad": 151643},
            freeze=False,
        ),
    )
    value = sd.CLIP(target, model_options={"dtype": torch.float32}, disable_dynamic=True)
    yield value
    model_management.unload_model_and_clones(value.patcher, all_devices=True)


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
        assert self.head_device == self.embedding_device == self.devices[0]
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
    embeddings = type(original).get_input_embeddings

    def placed_embeddings(self):
        if not isinstance(self.model, QwenRanges):
            pytest.fail("prompt read embeddings from the unloaded source")
        return embeddings(self)

    with monkeypatch.context() as guarded:
        guarded.setattr(type(original), "get_input_embeddings", placed_embeddings)
        actual, reasoning, state = text_generation.generate_prompt(**options, weight_split=split)
    assert actual == expected and reasoning == "" and isinstance(state, ModelState)
    assert state.tensors and all(value.device.type == "cpu" for value in state.tensors.values())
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
    fresh = text_generation.generate_prompt(**options, weight_split=split, model_state=empty)
    assert fresh[:2] == (expected, "") and fresh[2].tensors
    assert empty.metadata == {} and empty.tensors == {}
    with pytest.raises(PlacementRefused):
        clip.generate(clip.tokenize("hello"), weight_split={**split, "counts": [1, 1]})
    assert not torch.cuda.is_initialized()


@torch.inference_mode()
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("template", [False, True])
@pytest.mark.parametrize("sample", [False, True])
def test_pending_only_resume_has_no_padding_or_new_template(
    real_clip, monkeypatch, tmp_path, split, template, sample
):
    from dinkster_llm.text_generation import TextGenerateV2

    clip = real_clip
    if split:
        clip = clip.with_execution_preferences(
            devices=["cpu:0", "cpu:1"], counts=[1, 2], strategy="require:layer_ranges"
        )
    options = dict(
        clip=clip,
        use_default_template=template,
        sampling_mode=(
            Record("on", {"seed": 2374, "temperature": 0.7}) if sample else Record("off", {})
        ),
    )
    prompt = "A red kite beside seven trees"
    tokens = clip.tokenize(prompt, min_length=1, skip_template=not template, thinking=False)
    prompt_ids = [token[0] for token in tokens["qwen3_8b"][0]]
    model = clip.patcher.model.qwen3_8b.transformer
    expected = model.generate(
        embeds=model.get_input_embeddings()(torch.tensor([prompt_ids])),
        max_length=9,
        do_sample=sample,
        seed=2374,
        temperature=0.7 if sample else 1.0,
        top_p=1.0,
        stop_tokens=[],
        execution_dtype=torch.float32,
    )
    emitted = []
    report = llama.report_generated_tokens

    def record(ids):
        emitted[:] = ids
        report(ids)

    monkeypatch.setattr(llama, "report_generated_tokens", record)
    state = None
    chunks = []
    for index, count in enumerate((3, 2, 4)):
        preserved = None if state is None else state.copy()
        result = TextGenerateV2.execute(
            prompt=prompt if index == 0 else "",
            max_length=count,
            model_state=state,
            **options,
        )
        chunks.extend(emitted)
        if preserved is not None:
            assert state.metadata == preserved.metadata
            for key, tensor in preserved.tensors.items():
                torch.testing.assert_close(state.tensors[key], tensor, rtol=0, atol=0)
        saved = tmp_path / "pending.safetensors"
        asyncio.run(result["model_state"].save_async(str(saved)))
        SAVED_STATES.pop(str(saved))
        state = ModelState.open(str(saved), create="never")
    assert chunks == expected
    assert state.metadata["pending"] == expected[-1:]
    assert state.metadata["length"] == state.metadata["position"] == len(prompt_ids) + 8
    cache = model.init_kv_cache(1, len(prompt_ids) + 9, torch.device("cpu"), torch.float32)
    _, _, cache = model(torch.tensor([prompt_ids + expected[:-1]]), past_key_values=cache)
    for index, (key, value, length) in enumerate(cache):
        for name, tensor in (("key", key), ("value", value)):
            torch.testing.assert_close(
                state.tensors[f"layers.{index}.{name}"], tensor[:, :, :length]
            )
    followup = " Then three blue birds arrived"
    followup_tokens = clip.tokenize(
        followup, min_length=1, skip_template=not template, thinking=False
    )
    history = prompt_ids + expected + [token[0] for token in followup_tokens["qwen3_8b"][0]]
    expected_followup = model.generate(
        embeds=model.get_input_embeddings()(torch.tensor([history])),
        max_length=2,
        do_sample=False,
        stop_tokens=[],
        execution_dtype=torch.float32,
    )
    preserved = state.copy()
    result = TextGenerateV2.execute(
        prompt=followup,
        max_length=2,
        model_state=state,
        **{**options, "sampling_mode": Record("off", {})},
    )
    assert emitted == expected_followup
    assert result["model_state"].metadata["length"] == len(history) + 1
    assert state.metadata == preserved.metadata
    for key, tensor in preserved.tensors.items():
        torch.testing.assert_close(state.tensors[key], tensor, rtol=0, atol=0)
    if split:
        with pytest.raises(PlacementRefused, match="nonempty text"):
            clip.generate({"qwen3_8b": [[]]}, state=ModelState(), max_length=1)
    assert not torch.cuda.is_initialized()


@torch.inference_mode()
@pytest.mark.parametrize("template", [False, True])
def test_fresh_empty_new_text_and_media_keep_their_normal_tokenization(real_clip, template):
    from dinkster_llm.text_generation import TextGenerateV2

    clip = real_clip
    options = dict(
        clip=clip, max_length=1, sampling_mode=Record("off", {}), use_default_template=template
    )
    state = TextGenerateV2.execute(prompt="A red kite", **options)["model_state"]
    preserved = state.copy()
    pixels = torch.zeros(1, 2, 3, 3)
    audio = {"waveform": torch.zeros(1, 1, 16), "sample_rate": 16000}
    for prompt, supplied, media in (
        ("", None, {}),
        (" next", state, {}),
        ("", state, {"image": pixels}),
        ("", state, {"video": pixels}),
        ("", state, {"audio": audio}),
        ("", state, {"images": Members((Item("a", pixels), Item("b", pixels)))}),
        ("", state, {"videos": Members((Item("a", pixels), Item("b", pixels)))}),
        ("", state, {"audios": Members((Item("a", audio), Item("b", audio)))}),
    ):
        tokens = clip.tokenize(prompt, min_length=1, skip_template=not template, thinking=False)
        expected_length = len(tokens["qwen3_8b"][0])
        if supplied is not None:
            expected_length += supplied.metadata["length"] + len(supplied.metadata["pending"])
        result = TextGenerateV2.execute(prompt=prompt, model_state=supplied, **options, **media)
        assert result["model_state"].tensors
        assert result["model_state"].metadata["length"] == expected_length
    assert state.metadata == preserved.metadata
    for key, tensor in preserved.tensors.items():
        torch.testing.assert_close(state.tensors[key], tensor, rtol=0, atol=0)
    assert not torch.cuda.is_initialized()


@torch.inference_mode()
@pytest.mark.parametrize("default_start", [False, True])
def test_clone_intent_node_continuation_and_saved_state(
    clip, monkeypatch, tmp_path, caplog, default_start
):
    from dinkster_llm.text_generation import TextGenerateV2

    source = (
        Path(__file__).resolve().parents[3]
        / "controls/packages/dinkster-nodes-models/src/dinkster_models/device_routing.py"
    )
    spec = importlib.util.spec_from_file_location("qwen_shared_controls", source)
    controls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controls)
    monkeypatch.delenv("DINKSTER_DEVICE_HINTS", raising=False)

    def tokenize(self, prompt, **kwargs):
        ids = [17, 9] if prompt == "next" else [3, 11, 5, 23]
        return {"l": [[(token, 1) for token in ids]]}

    monkeypatch.setattr(sd.CLIP, "tokenize", tokenize)
    request = clip.with_execution_preferences(
        devices=["cpu:0", "cpu:1"],
        counts=[1, 2],
        strategy="exact:2:require:layer_ranges",
    )
    options = dict(max_length=3, sampling_mode=Record("off", {}))
    empty = ModelState()
    first = TextGenerateV2.execute(
        clip=clip if default_start else request.clone(),
        prompt="hello",
        model_state=empty,
        **options,
    )
    state = first["model_state"]
    assert isinstance(state, ModelState) and state.tensors
    assert empty.metadata == {} and empty.tensors == {}
    before = {key: value.clone() for key, value in state.tensors.items()}
    saved = tmp_path / "conversation.safetensors"
    asyncio.run(state.save_async(str(saved)))
    SAVED_STATES.pop(str(saved))
    reopened = ModelState.open(str(saved), create="never")
    continued = TextGenerateV2.execute(clip=request, prompt="next", model_state=state, **options)
    restored = TextGenerateV2.execute(clip=request, prompt="next", model_state=reopened, **options)
    assert continued["generated_text"] == restored["generated_text"]
    assert continued["model_state"].metadata == restored["model_state"].metadata
    for key, value in continued["model_state"].tensors.items():
        torch.testing.assert_close(value, restored["model_state"].tensors[key], rtol=0, atol=0)
    for key, value in before.items():
        torch.testing.assert_close(state.tensors[key], value, rtol=0, atol=0)
    # Full-history prefill is an independent oracle for pending-token handling.
    history = (
        [3, 11, 5, 23] + [int(token) for token in first["generated_text"].split(",")] + [17, 9]
    )
    expected = request.generate(
        {"l": [[(token, 1) for token in history]]},
        do_sample=False,
        max_length=3,
    )
    assert continued["generated_text"] == request.decode(expected)
    if default_start:
        state = continued["model_state"]
        asyncio.run(state.save_async(str(saved)))
        SAVED_STATES.pop(str(saved))
        reopened = ModelState.open(str(saved), create="never")
        third = TextGenerateV2.execute(clip=clip, prompt="next", model_state=reopened, **options)
        history += [int(token) for token in continued["generated_text"].split(",")] + [17, 9]
        expected = clip.generate(
            {"l": [[(token, 1) for token in history]]},
            do_sample=False,
            max_length=3,
        )
        assert third["generated_text"] == clip.decode(expected)
        assert third["model_state"].metadata["length"] == len(history) + 2
        assert third["model_state"].metadata["position"] == len(history) + 2
        assert reopened.metadata == state.metadata
        for key, value in state.tensors.items():
            torch.testing.assert_close(reopened.tensors[key], value, rtol=0, atol=0)
    assert getattr(clip, "_clip_execution", None) is None
    assert request._clip_execution[0] == "layer_ranges"

    def loaded(*args, **kwargs):
        pytest.fail("a refused request reached whole-model loading")

    with monkeypatch.context() as guarded:
        guarded.setattr(sd.CLIP, "load_model", loaded)
        for method in ("pp", "tp"):
            routed = controls.SelectCLIPDevice.execute(
                clip=clip, strategy=method, policy="require", gpu_count="exact", max_gpus=2
            )["CLIP"]
            with pytest.raises(PlacementRefused, match="no adapter"):
                TextGenerateV2.execute(clip=routed, prompt="hello", **options)
        with pytest.raises(PlacementRefused, match="exact device count"):
            clip.with_execution_preferences(
                devices=["cpu:0"],
                counts=[3],
                strategy="exact:2:layer_ranges",
            ).generate(clip.tokenize("hello"), max_length=3)
    caplog.clear()
    preferred = controls.SelectCLIPDevice.execute(clip=clip, strategy="pp", policy="prefer")["CLIP"]
    result = TextGenerateV2.execute(
        clip=preferred,
        prompt="hello",
        **options,
    )
    assert result["generated_text"] == first["generated_text"]
    assert "no adapter" in caplog.text
    assert isinstance(result["model_state"], ModelState)
    assert not torch.cuda.is_initialized()


@torch.inference_mode()
def test_source_preflight_refuses_before_unload_and_prefer_falls_back(clip, monkeypatch, caplog):
    tokens = clip.tokenize("hello")
    expected = clip.generate(tokens, do_sample=False, max_length=3)
    required = clip.with_execution_preferences(
        devices=["cpu:0", "cpu:1"], counts=[1, 2], strategy="require:layer_ranges"
    )
    required.patcher.attachments["unsupported"] = object()

    def unload(*args, **kwargs):
        pytest.fail("an ineligible source was unloaded")

    with monkeypatch.context() as guarded:
        guarded.setattr(model_management, "unload_model_and_clones", unload)
        with pytest.raises(PlacementRefused, match="unpatched read-only source"):
            required.generate(tokens, do_sample=False, max_length=3)
    preferred = required.with_execution_preferences(
        devices=["cpu:0", "cpu:1"], counts=[1, 2], strategy="layer_ranges"
    )
    assert preferred.generate(tokens, do_sample=False, max_length=3) == expected
    assert "unpatched read-only source" in caplog.text
    assert not torch.cuda.is_initialized()


@torch.inference_mode()
def test_generation_uses_retargeted_model_without_mutating_clone(clip):
    tokens = clip.tokenize("hello")
    baseline = clip.generate(tokens, do_sample=False, max_length=1)
    source = clip.cond_stage_model
    model = copy.deepcopy(source)
    head = model.clip_l.transformer.model.lm_head.weight
    first = baseline[0]
    second = (first + 1) % head.shape[0]
    head[[first, second]] = head[[second, first]]
    routed = clip.clone()
    routed.patcher = clip.patcher.clone(model_override=(model, ({}, {}, {}, set())))
    try:
        for selected in (
            routed,
            routed.with_execution_preferences(strategy="pp"),
            routed.with_execution_preferences(
                devices=["cpu:0", "cpu:1"], counts=[1, 2], strategy="require:layer_ranges"
            ),
        ):
            state = ModelState()
            assert selected.generate(tokens, do_sample=False, max_length=1, state=state) == [second]
            assert state.metadata["length"] == state.metadata["position"] == 4
            assert state.metadata["pending"] == [second]
            branch = state.copy()
            actual = selected.generate(
                {"l": [[(17, 1)]]}, do_sample=False, max_length=2, state=branch
            )
            expected = selected.generate(
                {"l": [tokens["l"][0] + [(second, 1), (17, 1)]]},
                do_sample=False,
                max_length=2,
            )
            assert actual == expected
            assert state.metadata["length"] == 4 and branch.metadata["length"] == 7
            for key, value in state.tensors.items():
                torch.testing.assert_close(value, branch.tensors[key][:, :, :4], rtol=0, atol=0)
            assert selected.cond_stage_model is source
        assert routed.cond_stage_model is clip.cond_stage_model is source
        assert clip.generate(tokens, do_sample=False, max_length=1) == baseline
    finally:
        model_management.unload_model_and_clones(routed.patcher, all_devices=True)
    assert not torch.cuda.is_initialized()
