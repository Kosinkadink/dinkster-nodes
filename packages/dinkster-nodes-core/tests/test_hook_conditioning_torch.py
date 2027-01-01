"""Actual hook-bearing conditioning through native nodes and ordinary hosts."""

from __future__ import annotations

from typing import Any

import torch
from dinkster_api.v1 import (
    Members,
    Record,
    initialize_inference_process,
)
from dinkster_core.models.hook_conditioning import (
    ConditioningSetDefaultCombine,
    ConditioningSetProperties,
    ConditioningSetPropertiesAndCombine,
    ConditioningTimestepsRange,
    PairConditioningCombine,
    SetClipHooks,
)
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements


def _clip() -> Any:
    initialize_inference_process()
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.sd import CLIP

    clip = CLIP(no_init=True)
    clip.cond_stage_model = torch.nn.Linear(2, 3)
    clip.patcher = ModelPatcher(
        clip.cond_stage_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
    )
    clip.patcher.is_clip = True
    clip.tokenizer = object()
    clip.tokenizer_metadata = {}
    clip.layer_idx = None
    clip.tokenizer_options = {}
    clip.use_clip_schedule = False
    clip.apply_hooks_to_conds = None
    return clip


def test_hook_conditioning_nodes_preserve_asymmetric_values() -> None:
    initialize_inference_process()
    from dinkster_inference import hooks

    group = hooks.HookGroup()
    group.add(hooks.WeightHook(strength_model=0.25, strength_clip=-0.5))
    positive = [[torch.tensor([[1.0]], dtype=torch.float64), {"source": "positive"}]]
    negative = [[torch.tensor([[-2.0]], dtype=torch.float64), {"source": "negative"}]]
    mask = torch.tensor([[0.25, 0.75]], dtype=torch.float64)
    ranges = ConditioningTimestepsRange.execute(start_percent=0.2, end_percent=0.7)
    properties = ConditioningSetProperties.execute(
        branches=Members(
            (Record("negative", {"added": negative}), Record("positive", {"added": positive}))
        ),
        strength=1.25,
        set_cond_area="mask bounds",
        mask=mask,
        hooks=group,
        timesteps=ranges["TIMESTEPS_RANGE"],
    )["branches"]
    assert list(properties) == ["negative", "positive"]
    assert torch.equal(properties["positive"]["conditioning"][0][1]["mask"], mask.unsqueeze(0))
    assert properties["positive"]["conditioning"][0][1]["hooks"].hooks[0].strength_model == 0.25
    assert properties["negative"]["conditioning"][0][1]["start_percent"] == 0.2
    assert torch.equal(positive[0][0], torch.tensor([[1.0]], dtype=torch.float64))
    assert positive[0][1] == {"source": "positive"}
    assert torch.equal(negative[0][0], torch.tensor([[-2.0]], dtype=torch.float64))
    assert negative[0][1] == {"source": "negative"}

    single = ConditioningSetProperties.execute(
        branches=Members((Record("cond", {"added": positive}),)),
        strength=0.9,
        set_cond_area="default",
        timesteps=ranges["BEFORE_RANGE"],
    )["branches"]["cond"]["conditioning"]
    assert torch.equal(single[0][0], positive[0][0])
    assert single[0][1] == {
        "source": "positive",
        "start_percent": 0.0,
        "end_percent": 0.2,
    }

    branches = Members(
        (
            Record("negative", {"existing": negative, "added": positive}),
            Record("positive", {"existing": positive, "added": negative}),
        )
    )
    combined = ConditioningSetPropertiesAndCombine.execute(
        branches=branches,
        strength=0.4,
        set_cond_area="default",
        timesteps=ranges["AFTER_RANGE"],
    )["branches"]
    defaults = ConditioningSetDefaultCombine.execute(branches=branches, hooks=group)["branches"]
    for side, other in (("negative", "positive"), ("positive", "negative")):
        packet = combined[side]["conditioning"]
        assert [entry[1]["source"] for entry in packet] == [side, other]
        assert packet[1][1]["start_percent"] == 0.7
        existing, fallback = defaults[side]["conditioning"]
        assert existing[1] == {"source": side}
        assert fallback[1]["source"] == other and fallback[1]["default"] is True
    paired = PairConditioningCombine.execute(
        pairs=Members(
            (
                Record("3", {"positive": positive, "negative": []}),
                Record("1", {"positive": negative, "negative": positive}),
                Record("2", {"positive": positive, "negative": negative}),
            )
        )
    )
    for side, expected in (
        ("positive", positive + negative + positive),
        ("negative", positive + negative),
    ):
        assert all(
            actual is original for actual, original in zip(paired[side], expected, strict=True)
        )

    group.hooks[0].need_weight_init = False
    group.hooks[0].weights_clip = {}
    keyframes = hooks.HookKeyframeGroup()
    keyframes.add(hooks.HookKeyframe(strength=0.75, start_percent=0.4))
    group.hooks[0].hook_keyframe = keyframes
    clip = _clip()
    assert SetClipHooks.execute(clip=clip)["clip"] is clip
    applied = SetClipHooks.execute(
        clip=clip, apply_to_conds=True, schedule_clip=False, hooks=group
    )["clip"]
    assert applied is not clip
    assert applied.apply_hooks_to_conds is group
    assert len(applied.patcher.hook_patches) == 1
    assert not applied.patcher.forced_hooks.hooks[0].hook_keyframe.keyframes
    scheduled = SetClipHooks.execute(
        clip=clip, apply_to_conds=False, schedule_clip=True, hooks=group
    )["clip"]
    assert scheduled.apply_hooks_to_conds is None
    assert scheduled.use_clip_schedule is True
    assert scheduled.patcher.forced_hooks.hooks[0].hook_keyframe is keyframes
    assert len(keyframes.keyframes) == 1
    assert clip.patcher.forced_hooks is None
    assert clip.patcher.hook_patches == {}


def test_fallback_branches_share_cloned_hooks_and_keep_their_weight_owners() -> None:
    initialize_inference_process()
    from dinkster_inference import hooks

    prior, shared = hooks.HookGroup(), hooks.HookGroup()
    for group in (prior, shared):
        hook = hooks.WeightHook()
        hook.weights = {}
        hook.weights_clip = {}
        group.add(hook)
        group._dinkster_resident_refs = (object(),)
    branches = Members(
        Record(
            key,
            {"existing": [[torch.tensor(0), {}]], "added": [[torch.tensor(i), {"hooks": prior}]]},
        )
        for i, key in enumerate(("negative", "positive"), 1)
    )
    results = ConditioningSetDefaultCombine.execute(branches=branches, hooks=shared)["branches"]
    merged = results["negative"]["conditioning"][1][1]["hooks"]
    assert merged is results["positive"]["conditioning"][1][1]["hooks"]
    assert (
        merged._dinkster_resident_refs
        == prior._dinkster_resident_refs + shared._dinkster_resident_refs
    )


def test_mask_chain_keeps_each_side_in_mask_order() -> None:
    schemas = [ConditioningSetProperties.schema(), ConditioningSetPropertiesAndCombine.schema()]
    sides = ("positive", "negative")
    inputs: dict[str, object] = {"set_cond_area": "mask bounds"}
    for i in range(1, 4):
        inputs[f"mask_{i}_strength"] = i / 4
        for name in (*sides, "mask"):
            inputs[f"{name}_{i}"] = Link("source", f"{name}_{i}")
    graph = Graph(
        {
            "source": GraphNode("source", {}),
            "old": GraphNode("ConditioningSetMaskAndCombine3", inputs),
            "sink": GraphNode("sink", {side: Link("old", f"combined_{side}") for side in sides}),
        }
    )
    nodes = migrate_node_replacements(graph, {s.node_type: s for s in schemas}).nodes
    sink = nodes["sink"]
    assert isinstance(sink, GraphNode)
    for side in sides:
        wire = sink.inputs[side]
        for i in (3, 2, 1):
            assert isinstance(wire, Link) and wire.output_id == f"branches.{side}.conditioning"
            node = nodes[wire.node_id]
            assert isinstance(node, GraphNode)
            assert node.inputs["mask"] == inputs[f"mask_{i}"]
            assert node.inputs["strength"] == i / 4
            assert node.inputs["set_cond_area"] == "mask bounds"
            assert node.inputs[f"branches.{side}.added"] == inputs[f"{side}_{i}"]
            wire = node.inputs.get(f"branches.{side}.existing")
        assert wire is None
