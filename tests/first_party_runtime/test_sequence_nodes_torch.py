"""Execution Preferences -> Basic Guider -> sampler, with CPU Kitchen references."""

import copy
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
from dinkster_api.v1 import initialize_inference_process
from dinkster_models.device_routing import ExecutionPreferences, SelectModelDevice
from dinkster_models.model_advanced import ModelAttentionBackend
from dinkster_sampling.cfg_guiders import BasicGuider
from torch import nn


def test_sequence_policy():
    execute = ExecutionPreferences.execute
    model = object()
    assert execute(model=model)["MODEL"] is model
    with pytest.raises(ValueError, match="FP8"):
        execute(model=model, strategy="ring", allow_approximate=True, transfer="fp8")
    with pytest.raises(ValueError, match="loader"):
        execute(model=model, strategy="sequence", policy="require")
    native = SimpleNamespace(with_execution_preferences=lambda **kwargs: kwargs)
    assert execute(
        model=native,
        strategy="ring",
        gpu_count="limit",
        allow_approximate=True,
        transfer="fp8",
        attention="comfy_kitchen_int8",
    )["MODEL"] == {
        "max_gpus": 2,
        "strategy": "ring_fp8",
        "attention": "comfy_kitchen_int8",
    }


def tiny_model(h3):
    from dinkster_inference.ldm.flux.model import Flux
    from dinkster_inference.ldm.minimax.model import MiniMaxH3Model

    common = dict(hidden_size=32, dtype=torch.float32, device="cpu", operations=nn)
    if h3:
        model = MiniMaxH3Model(
            **common,
            num_layers=2,
            token_refiner_num_layers=2,
            num_attention_heads=2,
            attention_head_dim=16,
            ffn_hidden_size=48,
            latents_dim=2,
            audio_latents_dim=3,
            text_dim=5,
            rope_inv_freq_len=2,
            timestep_input_dim=8,
            time_embed_hidden_size=16,
            time_embed_dim=16,
        )
        model.rope.inv_freq.copy_(torch.tensor([1.0, 0.01]))
        return model, dict(
            x=[torch.randn(1, 2, 1, 4, 6), torch.randn(1, 3, 2, 2)],
            timestep=torch.tensor([475.0]),
            context=torch.randn(1, 3, 5),
        )
    model = Flux(
        **common,
        in_channels=2,
        out_channels=2,
        vec_in_dim=7,
        context_in_dim=5,
        num_heads=2,
        mlp_ratio=2,
        depth=2,
        depth_single_blocks=2,
        axes_dim=[4, 6, 6],
        theta=10000,
        patch_size=2,
        qkv_bias=True,
        guidance_embed=True,
        txt_ids_dims=[0],
    )
    return model, dict(
        x=torch.randn(1, 2, 3, 6),
        timestep=torch.tensor([0.475]),
        context=torch.randn(1, 3, 5),
        y=torch.randn(1, 7),
        guidance=torch.tensor([3.5]),
    )


@pytest.mark.parametrize("h3", [True, False], ids=["h3", "flux"])
@pytest.mark.parametrize("strategy", ["sequence", "ring"])
@pytest.mark.parametrize("ck", [False, True], ids=["bf16", "ck"])
@torch.inference_mode()
def test_sequence_retry(monkeypatch, caplog, h3, strategy, ck):
    initialize_inference_process()
    pytest.importorskip("dinkster_inference.ldm.modules.sequence_split")
    from dinkster_inference import model_management, sampler_helpers, samplers
    from dinkster_inference.ldm.modules.attention import attention_pytorch
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.multigpu import MultiGPUThreadPool
    from dinkster_protocol.attention import use_sampling_model_preparer

    devices = [torch.device("cpu"), torch.device("cpu:0")]
    monkeypatch.setattr(
        model_management, "get_all_torch_devices", lambda exclude_current=False: devices
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2374)
        diffusion, inputs = tiny_model(h3)
        diffusion.requires_grad_(False)

    class Root(nn.Module):
        def memory_required(self, *args, **kwargs):
            return 0

        def apply_model(self, x, timestep, transformer_options, **kwargs):
            output = self.diffusion_model(**inputs, transformer_options=transformer_options)
            return output[0] if h3 else output

    def load():
        root = Root()
        root.diffusion_model = copy.deepcopy(diffusion)
        return ModelPatcher(root, devices[0], devices[0])

    base = load()
    base.cached_patcher_init = (load, ())
    execute = ExecutionPreferences.execute
    assert execute(model=base, strategy=strategy, gpu_count="limit", max_gpus=1)["MODEL"] is base
    assert "keeping existing execution" in caplog.text
    with pytest.raises(ValueError, match="peer"):
        execute(model=base, strategy=strategy, gpu_count="limit", max_gpus=1, policy="require")
    with pytest.raises(ValueError, match="exactly 3"):
        execute(model=base, strategy=strategy, gpu_count="exact", max_gpus=3)
    scheduled = ModelAttentionBackend.execute(model=base, attention="pytorch")["MODEL"]
    with pytest.raises(ValueError, match="schedule"):
        execute(model=scheduled, strategy=strategy)
    calls, updates = [], []
    caller = threading.get_ident()
    fail = True

    def kernel(q, k, v, scale=None):
        if fail and threading.get_ident() != caller:
            raise MemoryError("peer kernel failed")
        calls.append(q.shape)
        scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5 if scale is None else scale)
        out = scores.softmax(-1) @ v
        return out if strategy == "sequence" else (out, scores.logsumexp(-1))

    def update(acc, mass, part, lse, step, out):
        updates.append(step)
        if not step:
            acc.copy_(part)
            mass.copy_(lse)
        else:
            acc.lerp_(part, (lse - mass).sigmoid().transpose(1, 2).unsqueeze(-1))
            mass.copy_(torch.logaddexp(mass, lse))
            out.copy_(acc)

    name = "int8_attention" if ck else "attend_bf16"
    if strategy == "ring":
        name = "ring_partial_ck_int8" if ck else "ring_partial_bf16"
    monkeypatch.setitem(
        sys.modules, "dinkster_kitchen", SimpleNamespace(ring_update=update, **{name: kernel})
    )
    routed = execute(
        model=base,
        strategy=strategy,
        gpu_count="exact" if ck else "auto",
        policy="require" if ck else "prefer",
        allow_approximate=ck,
        attention="comfy_kitchen_int8",
    )["MODEL"]
    with pytest.raises(ValueError, match="cannot combine"):
        ModelAttentionBackend.execute(model=routed, attention="pytorch")
    with pytest.raises(ValueError, match="cannot combine"):
        execute(model=routed.clone(), strategy="weights")
    assert not base.get_additional_models_with_key("multigpu")
    refiner = []

    def host_attention(*args, **kwargs):
        refiner.append(args[0].shape)
        return attention_pytorch(*args, **kwargs)

    def prepare(model):
        prepared = model.clone()
        prepared.set_model_optimized_attention(host_attention)
        return prepared

    with use_sampling_model_preparer(prepare):
        guider = BasicGuider.execute(model=routed, conditioning=[[None, {}]])["GUIDER"]
    patcher = guider.model_patcher
    root = patcher.model
    root.current_patcher = patcher
    options = guider.model_options
    sampler_helpers.prepare_model_patcher(patcher, guider.original_conds, options)
    sampler_helpers.prepare_model_patcher_multigpu_clones(
        patcher, patcher.get_additional_models(), options
    )
    assert list(options["multigpu_clones"]) == devices
    pool = options["multigpu_thread_pool"] = MultiGPUThreadPool(devices)
    x = inputs["x"][0] if h3 else inputs["x"]

    def predict():
        return samplers.calc_cond_batch(
            root, [guider.original_conds["positive"]], x, inputs["timestep"], options
        )[0]

    try:
        with pytest.raises(MemoryError, match="peer kernel failed"):
            predict()
        calls.clear()
        updates.clear()
        refiner.clear()
        fail = False
        actual = predict()
        expected = diffusion(**inputs, transformer_options={})
        torch.testing.assert_close(actual, expected[0] if h3 else expected, rtol=1e-5, atol=2e-6)
        assert len(calls) == (2 if h3 else 4) * (2 if strategy == "sequence" else 4)
        assert len(updates) == (len(calls) if strategy == "ring" else 0)
        assert len(refiner) == (2 if h3 else 0)
    finally:
        pool.shutdown()


@pytest.mark.parametrize("h3", [True, False], ids=["h3", "flux"])
@pytest.mark.parametrize("strategy", ["sequence", "ring"])
def test_sequence_placement_conflicts(monkeypatch, h3, strategy):
    initialize_inference_process()
    pytest.importorskip("dinkster_inference.ldm.modules.sequence_split")
    pytest.importorskip("dinkster_inference.block_placement")
    from dinkster_inference import model_management, multigpu
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.patcher_extension import WrappersMP

    # Logical devices only. The CPU fixture never loads weights onto them.
    devices = [torch.device("cuda:1"), torch.device("cuda:0")]
    monkeypatch.setattr(model_management, "get_all_torch_devices", lambda **kwargs: devices)
    monkeypatch.setitem(
        sys.modules,
        "dinkster_kitchen",
        SimpleNamespace(attend_bf16=torch.add, ring_partial_bf16=torch.add, ring_update=torch.add),
    )

    class Dynamic(ModelPatcher):
        def is_dynamic(self):
            return True

    def load():
        root = nn.Module()
        root.diffusion_model = tiny_model(h3)[0]
        model = Dynamic(root, devices[0], torch.device("cpu"))
        model.cached_patcher_init = (load, ())
        return model

    execute = ExecutionPreferences.execute
    placed = execute(model=load(), strategy="weights")["MODEL"].clone()
    assert placed.get_wrappers(WrappersMP.PREPARE_SAMPLING, "block_placement")
    assert not placed.object_patches
    split = execute(model=load(), strategy=strategy, policy="require", gpu_count="exact")[
        "MODEL"
    ].clone()
    monkeypatch.setattr(model_management, "resolve_gpu_device_option", lambda _: devices[1])
    with pytest.raises(ValueError, match="before sequence"):
        SelectModelDevice.execute(model=split, device="gpu:0")
    monkeypatch.setattr(
        multigpu,
        "create_multigpu_deepclones",
        lambda *a, **kw: pytest.fail("stacking created replicas"),
    )
    with pytest.raises(ValueError, match="cannot combine"):
        execute(model=placed, strategy=strategy)
    with pytest.raises(ValueError, match="cannot combine"):
        execute(model=split, strategy="weights")
