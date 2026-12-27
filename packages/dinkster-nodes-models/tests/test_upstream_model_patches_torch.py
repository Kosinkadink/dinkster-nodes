"""CPU execution of the upstream model precision and component merge nodes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from dinkster_api.v1 import Item, Members, Record, initialize_inference_process
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_models import sparse_attention
from dinkster_models.model_advanced import VAEComputeDtype
from dinkster_models.model_attention import ModelAttention
from dinkster_models.model_merging import ModelMergeBlocks, ModelMergeBlocksV2
from dinkster_models.model_merging_specific import MERGE_LAYOUTS

initialize_inference_process()

from dinkster_inference.model_patcher import ModelPatcher  # noqa: E402
from dinkster_inference.sd import VAE  # noqa: E402


def test_attention_branches_keep_replace_or_disable_sparse_during_sampling(monkeypatch):
    from dinkster_inference.ldm.modules import attention

    root = torch.nn.Module()
    root.diffusion_model = torch.nn.Identity()
    root.model_sampling = SimpleNamespace(percent_to_sigma=lambda value: 1 - value)
    base = ModelPatcher(root, torch.device("cpu"), torch.device("cpu"))
    # Stand in for CUDA kernels with distinguishable results on the real CPU patcher.
    kitchen = SimpleNamespace(sol_attn=lambda q, k, v, **kw: q + 3 + kw["topk_ratio"])
    monkeypatch.setattr(sparse_attention, "_runtime", lambda: (torch, kitchen))
    monkeypatch.setattr(sparse_attention, "_ineligible", lambda *args: None)
    monkeypatch.setitem(
        attention.REGISTERED_ATTENTION_FUNCTIONS, "comfy_kitchen_int8", lambda q, *a, **kw: q + 2
    )
    original = ModelAttention.execute(
        model=base, sparse="sol_sparse", min_tokens=1, dense_blocks="4"
    )["MODEL"]
    scheduled = ModelAttention.execute(
        model=original, schedule="custom", intervals="25-75 ck_int8 4-5"
    )["MODEL"]
    disabled = ModelAttention.execute(model=scheduled, sparse="disabled")["MODEL"]
    replaced = ModelAttention.execute(model=scheduled, sparse="sla", keep_percent=25, min_tokens=1)[
        "MODEL"
    ]

    def sample(model, block, step=2):
        sigmas = torch.linspace(1, 0, 5)
        options = dict(
            model.model_options["transformer_options"],
            block_index=block,
            sample_sigmas=sigmas,
            sigmas=sigmas[step : step + 1],
        )
        model.prepare_state(sigmas[step], {"transformer_options": options})
        q = torch.zeros(1, 4, 128)
        return attention.optimized_attention(q, q, q, 1, transformer_options=options)[
            0, 0, 0
        ].item()

    assert sample(disabled, 5) == 0
    assert sample(replaced, 5) == 3.25
    assert sample(scheduled, 5) == 3
    assert sample(scheduled, 4, 1) == 2
    assert sample(scheduled, 4, 3) == 0
    assert sample(original, 4) == 0
    assert sample(original, 5) == 3
    with pytest.raises(ValueError, match="SageAttention2"):
        ModelAttention.execute(model=base, method="sage_int8_fp8", policy="require")

    root.diffusion_model.double_blocks = [None] * 19
    for target, expected in [(0, ("double", 0)), (19, ("single", 0)), (56, ("single", 37))]:
        flux = ModelAttention.execute(
            model=base, schedule="custom", intervals=f"0-100 ck_int8 {target}", policy="require"
        )["MODEL"]
        selected = []
        for group, count in [("double", 19), ("single", 38)]:
            flux.model_options["transformer_options"].update(block_type=group, total_blocks=count)
            selected.extend((group, i) for i in range(count) if sample(flux, i) == 2)
        assert selected == [expected]

    mixed = ModelAttention.execute(
        model=base,
        schedule="custom",
        intervals="0-100 ck_int8 19,56",
        sparse="sol_sparse",
        min_tokens=1,
        dense_blocks="0,19,56",
    )["MODEL"]
    mixed.model_options["transformer_options"]["block_type"] = "single"
    assert [sample(mixed, i) for i in (0, 19, 37)] == [2, 3, 2]


@pytest.mark.parametrize("node", (ModelMergeBlocks, *MERGE_LAYOUTS))
def test_component_merge_presets_preserve_native_and_imported_ratios_on_real_weights(node) -> None:
    paths = tuple(name.removesuffix(".") for name in node.BLOCKS)
    ratios = {name: ((index * 7 + 3) % 17) / 16 for index, name in enumerate(node.BLOCKS)}

    def model(value: float) -> ModelPatcher:
        root = torch.nn.Module()
        root.diffusion_model = torch.nn.Module()
        for path in (*paths, "unmatched"):
            parent = root.diffusion_model
            parts = path.split(".")
            for part in parts[:-1]:
                if part not in parent._modules:
                    parent.add_module(part, torch.nn.Module())
                parent = parent._modules[part]
            layer = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.constant_(layer.weight, value)
            parent.add_module(parts[-1], layer)
        return ModelPatcher(root, torch.device("cpu"), torch.device("cpu"))

    original = model(2.0)
    other = model(10.0)
    legacy = node.execute(
        model1=original,
        model2=other,
        ratios=Members(
            Item(path.replace(".", "_"), ratios[name])
            for path, name in zip(paths, node.BLOCKS, strict=True)
        ),
    )["MODEL"]
    try:
        legacy.patch_model()
        legacy_weights = {key: value.clone() for key, value in legacy.model.state_dict().items()}
    finally:
        legacy.unpatch_model()
    schema = ModelMergeBlocksV2.schema()
    for native in (False, True):
        source_inputs = {
            ("ratios." + path.replace(".", "_") if native else name): ratio
            for path, (name, ratio) in zip(paths, ratios.items(), strict=True)
        }
        linked = next(iter(source_inputs))
        graph = Graph(
            {
                "merge": GraphNode(
                    node.NODE_TYPE if native else node.SOURCE,
                    {
                        **source_inputs,
                        linked: Link("ratio", "value"),
                        "model1": Link("first", "MODEL"),
                        "model2": Link("second", "MODEL"),
                    },
                ),
                "consumer": GraphNode("consumer", {"model": Link("merge", "MODEL")}),
            }
        )
        migrated = migrate_node_replacements(graph, {schema.node_type: schema})
        imported = migrated.nodes["merge"]
        assert isinstance(imported, GraphNode)
        assert imported.node_type == schema.node_type
        assert imported.inputs[f"layout.{node.SOURCE}_{paths[0].replace('.', '_')}"] == Link(
            "ratio", "value"
        )
        assert imported.inputs["model1"] == Link("first", "MODEL")
        assert imported.inputs["model2"] == Link("second", "MODEL")
        assert migrated.nodes["consumer"].inputs["model"] == Link("merge", "MODEL")
        values = {
            key.removeprefix("layout."): ratios[node.BLOCKS[0]]
            if isinstance(value, Link)
            else value
            for key, value in imported.inputs.items()
            if key.startswith("layout.")
        }
        result = ModelMergeBlocksV2.execute(
            model1=original,
            model2=other,
            layout=Record(node.SOURCE, values),
        )["MODEL"]
        assert result.patches.keys() == legacy.patches.keys()
        for key, patches in result.patches.items():
            assert len(patches) == len(legacy.patches[key]) == 1
            patch, old = patches[0], legacy.patches[key][0]
            assert (patch[0], *patch[2:]) == (old[0], *old[2:])
            torch.testing.assert_close(patch[1][0][0], old[1][0][0])
        try:
            result.patch_model()
            weights = result.model.state_dict()
            for key, value in weights.items():
                torch.testing.assert_close(value, legacy_weights[key])
            expected = {
                path: 2.0 * ratios[name] + 10.0 * (1.0 - ratios[name])
                for path, name in zip(paths, node.BLOCKS, strict=True)
            }
            expected["unmatched"] = 8.5
            for path, value in expected.items():
                assert weights[f"diffusion_model.{path}.weight"].item() == pytest.approx(value)
        finally:
            result.unpatch_model()
    assert all(weight.item() == 2.0 for weight in original.model.state_dict().values())
    assert all(weight.item() == 10.0 for weight in other.model.state_dict().values())


def test_vae_dtype_is_branch_local_and_default_preserves_the_incoming_precision() -> None:
    original = VAE(
        sd={},
        config={
            "params": {
                "embed_dim": 4,
                "ddconfig": {
                    "double_z": True,
                    "z_channels": 4,
                    "resolution": 8,
                    "in_channels": 3,
                    "out_ch": 3,
                    "ch": 32,
                    "ch_mult": [1],
                    "num_res_blocks": 1,
                    "attn_resolutions": [],
                    "dropout": 0.0,
                },
            }
        },
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    changed = VAEComputeDtype.execute(vae=original, dtype="bf16")["VAE"]
    unchanged = VAEComputeDtype.execute(vae=changed, dtype="default")["VAE"]
    assert changed.vae_dtype == unchanged.vae_dtype == torch.bfloat16
    assert changed.patcher.get_model_object("manual_cast_dtype") == torch.bfloat16
    assert unchanged.patcher.get_model_object("manual_cast_dtype") == torch.bfloat16
    assert original.vae_dtype == torch.float32
    assert "manual_cast_dtype" not in original.patcher.object_patches
