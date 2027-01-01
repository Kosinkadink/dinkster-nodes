"""Attention guidance preserves numerical results at token and schedule boundaries."""

import math

import pytest
import torch
from dinkster_api.v1 import initialize_inference_process
from dinkster_core.sampling.attention_guidance import (
    SelfAttentionGuidance,
    SkipLayerGuidanceDiT,
    SkipLayerGuidanceDiTSimple,
)
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements


def test_self_attention_guidance_handles_one_token_on_asymmetric_latent() -> None:
    initialize_inference_process()
    from dinkster_inference import sampler_helpers, samplers
    from dinkster_inference.model_base import BaseModel
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.supported_models_base import BASE

    config = BASE(
        {
            "image_size": 32,
            "in_channels": 4,
            "out_channels": 4,
            "model_channels": 64,
            "num_res_blocks": 1,
            "channel_mult": [1] * 6,
            "use_spatial_transformer": True,
            "context_dim": 32,
            "transformer_depth": [0] * 6,
            "transformer_depth_output": [0] * 12,
            "transformer_depth_middle": 1,
        }
    )
    config.unet_config["num_head_channels"] = 32
    runtime = BaseModel(config, device=torch.device("cpu"))
    bias = torch.tensor([0.125, 0.25, 0.375, 0.5])
    with torch.no_grad():
        for parameter in runtime.parameters():
            parameter.zero_()
        runtime.diffusion_model.out[-1].bias.copy_(bias)
    source = ModelPatcher(runtime, torch.device("cpu"), torch.device("cpu"))
    runtime.current_patcher = source
    patched = SelfAttentionGuidance.execute(model=source, scale=0.7, blur_sigma=2.0)["MODEL"]
    sampler_helpers.prepare_model_patcher(patched, {}, patched.model_options)
    x = torch.arange(400, dtype=torch.float32).reshape(1, 4, 5, 20) / 16
    conds = samplers.process_conds(
        runtime,
        x,
        {
            "positive": sampler_helpers.convert_cond([[torch.ones(1, 2, 32), {}]]),
            "negative": sampler_helpers.convert_cond([[torch.zeros(1, 2, 32), {}]]),
        },
        torch.device("cpu"),
    )
    # Six UNet levels reduce 5x20 to one attention token. Its softmax is 1,
    # so the production threshold (> 1) leaves the latent unblurred.
    with torch.inference_mode():
        actual = samplers.sampling_function(
            runtime,
            x,
            torch.tensor([5.0]),
            conds["negative"],
            conds["positive"],
            2.0,
            patched.model_options,
        )
    torch.testing.assert_close(actual, x - 5 * bias.reshape(1, 4, 1, 1), rtol=0, atol=0)


@pytest.fixture(params=("double", "single"))
def flux_model(request: pytest.FixtureRequest):
    initialize_inference_process()
    from dinkster_inference.model_base import Flux, ModelType
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.supported_models import FluxSchnell

    config = FluxSchnell(
        {
            "in_channels": 4,
            "out_channels": 4,
            "vec_in_dim": None,
            "context_in_dim": 8,
            "hidden_size": 128,
            "mlp_ratio": 1.0,
            "num_heads": 1,
            "depth": int(request.param == "double"),
            "depth_single_blocks": int(request.param == "single"),
            "axes_dim": [16, 56, 56],
            "theta": 10000,
            "patch_size": 2,
            "qkv_bias": True,
            "guidance_embed": False,
            "txt_ids_dims": [0],
        }
    )
    runtime = Flux(config, model_type=ModelType.FLOW, device=torch.device("cpu"))
    network = runtime.diffusion_model
    with torch.no_grad():
        for parameter in runtime.parameters():
            parameter.zero_()
        network.img_in.bias.copy_(torch.tensor([-1.0, 1.0] * 64))
        if request.param == "double":
            block = network.double_blocks[0]
            block.img_mod.lin.bias[-128:].fill_(1.0)
            block.img_mlp[-1].bias[0] = 1.0
        else:
            block = network.single_blocks[0]
            block.modulation.lin.bias[-128:].fill_(1.0)
            block.linear2.bias[0] = 1.0
        network.final_layer.linear.weight[:, 0].copy_(torch.arange(1, 17) / 16)
    patcher = ModelPatcher(runtime, torch.device("cpu"), torch.device("cpu"))
    runtime.current_patcher = patcher
    return patcher, request.param


@pytest.mark.parametrize("mode", ("full", "simple", "sd3"))
def test_skip_layer_guidance_inclusive_window_and_rescaling(flux_model, mode: str) -> None:
    from dinkster_inference import sampler_helpers, samplers

    source, kind = flux_model
    layers = {
        "double_layers": "0" if kind == "double" else "",
        "single_layers": "0" if kind == "single" else "",
    }
    if mode == "sd3":
        schema = SkipLayerGuidanceDiT.schema()
        graph = Graph(
            {
                "guidance": GraphNode(
                    "dinkster.sd.skip_layer_guidance_sd3",
                    {
                        "model": Link("source", "MODEL"),
                        "layers": "0, 4",
                        "scale": 0.7,
                        "start_percent": 0.25,
                        "end_percent": 0.75,
                    },
                ),
                "consumer": GraphNode("consumer", {"model": Link("guidance", "MODEL")}),
            }
        )
        migrated = migrate_node_replacements(graph, {schema.node_type: schema})
        assert migrated.nodes["consumer"].inputs["model"] == Link("guidance", "MODEL")
        inputs = dict(migrated.nodes["guidance"].inputs)
        assert inputs.pop("model") == Link("source", "MODEL")
        patched = SkipLayerGuidanceDiT.execute(model=source, **inputs)["MODEL"]
    elif mode == "simple":
        patched = SkipLayerGuidanceDiTSimple.execute(
            model=source, **layers, start_percent=0.25, end_percent=0.75
        )["MODEL"]
    else:
        patched = SkipLayerGuidanceDiT.execute(
            model=source,
            **layers,
            scale=0.7,
            start_percent=0.25,
            end_percent=0.75,
            rescaling_scale=0.4,
        )["MODEL"]
    sampler_helpers.prepare_model_patcher(patched, {}, patched.model_options)
    x = torch.arange(64, dtype=torch.float32).reshape(1, 4, 4, 4) / 32
    conds = samplers.process_conds(
        source.model,
        x,
        {
            "positive": sampler_helpers.convert_cond([[torch.ones(1, 2, 8), {}]]),
            "negative": sampler_helpers.convert_cond([[torch.zeros(1, 2, 8), {}]]),
        },
        torch.device("cpu"),
    )
    # The block changes only hidden coordinate 0 from -1 to 0. The full
    # vector then has sum 1 and sum of squares 127; the skipped vector has
    # mean 0 and variance 1. Derive final LayerNorm scalars independently.
    full = -(1 / 128) / math.sqrt(127 / 128 - 1 / 128**2 + 1e-6)
    skipped = -1 / math.sqrt(1 + 1e-6)
    projection = (torch.arange(1, 17, dtype=torch.float64) / 16).reshape(1, 4, 2, 2)
    projection = projection.repeat(1, 1, 2, 2)
    for sigma, active in (
        (0.7501, False),
        (0.75, True),
        (0.5, True),
        (0.25, True),
        (0.2499, False),
    ):
        expected = x.double() - sigma * full * projection
        if active and (mode != "sd3" or kind == "double"):
            difference = sigma * (skipped - full) * projection
            if mode == "simple":
                expected += difference  # CFG 2: 2*full - skipped.
            else:
                guided = expected + 0.7 * difference
                expected = (
                    guided
                    if mode == "sd3"
                    else guided * (0.4 * expected.std() / guided.std() + 0.6)
                )
        with torch.inference_mode():
            actual = samplers.sampling_function(
                source.model,
                x,
                torch.tensor([sigma]),
                conds["negative"],
                conds["positive"],
                2.0,
                patched.model_options,
            )
        torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=2e-7)
