"""CPU execution of the upstream model precision and component merge nodes."""

from __future__ import annotations

import pytest
import torch
from dinkster_api.v1 import Item, Members, initialize_inference_process
from dinkster_graph import Graph, GraphNode, migrate_node_replacements
from dinkster_models.model_advanced import VAEComputeDtype
from dinkster_models.model_merging_specific import ModelMergeMiniMaxH3, ModelMergeMOSSImage

initialize_inference_process()

from dinkster_inference.model_patcher import ModelPatcher  # noqa: E402
from dinkster_inference.sd import VAE  # noqa: E402


@pytest.mark.parametrize(
    ("node", "first", "last", "group", "count"),
    (
        (ModelMergeMOSSImage, "video_embedder", "video_head_modulation", "layers", 42),
        (ModelMergeMiniMaxH3, "video_patch_proj", "final_layer.audio_out", "blocks", 50),
    ),
)
def test_component_merges_apply_imported_ratios_to_real_weights(
    node, first: str, last: str, group: str, count: int
) -> None:
    def model(value: float) -> ModelPatcher:
        root = torch.nn.Module()
        root.diffusion_model = torch.nn.Module()
        for path in (first, f"{group}.0", f"{group}.{count - 1}", last, "unmatched"):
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
    schema = node.schema()
    graph = Graph(
        {
            "merge": GraphNode(
                node.SOURCE,
                {
                    first + ".": 0.25,
                    f"{group}.0.": 1.0,
                    f"{group}.{count - 1}.": 0.75,
                    last + ".": 0.0,
                },
            )
        }
    )
    imported = migrate_node_replacements(graph, {schema.node_type: schema}).nodes["merge"]
    assert isinstance(imported, GraphNode)
    assert imported.node_type == schema.node_type
    result = node.execute(
        model1=original,
        model2=other,
        ratios=Members(
            Item(key.removeprefix("ratios."), value) for key, value in imported.inputs.items()
        ),
    )["MODEL"]
    try:
        result.patch_model()
        weights = result.model.state_dict()
        expected = {first: 8.0, f"{group}.0": 2.0, f"{group}.{count - 1}": 4.0, last: 10.0}
        expected["unmatched"] = 8.0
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
