"""CPU behavior for native hook scheduling and combination nodes."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from dinkster_api.v1 import (
    HOOKS_TYPE,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    TypeRegistry,
)
from dinkster_caches import MemoryLRUCache
from dinkster_core.models.hook_scheduling import (
    CombineHooks,
    CreateHookKeyframe,
    CreateHookKeyframesInterpolated,
)
from dinkster_core.models.types import register_types
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link
from dinkster_schema import build_node_types, build_schemas
from dinkster_values import register_core_types
from dinkster_workers import InProcessWorker


def _hooks() -> Any:
    from dinkster_inference import hooks

    return hooks


def _group(strength: float) -> Any:
    hooks = _hooks()
    group = hooks.HookGroup()
    group.add(hooks.WeightHook(strength_model=strength))
    return group


def test_create_keyframes_preserves_source_and_interpolation_endpoints() -> None:
    initial = CreateHookKeyframe.execute(strength_mult=-1.25, start_percent=0.75)["HOOK_KF"]
    result = CreateHookKeyframesInterpolated.execute(
        strength_start=0.25,
        strength_end=3.25,
        interpolation="ease_in",
        start_percent=0.1,
        end_percent=0.7,
        keyframes_count=3,
        prev_hook_kf=initial,
    )["HOOK_KF"]

    assert [(keyframe.strength, keyframe.start_percent) for keyframe in initial.keyframes] == [
        (-1.25, 0.75)
    ]
    assert result is not initial
    assert [float(keyframe.strength) for keyframe in result.keyframes] == [0.25, 1.0, 3.25, -1.25]
    torch.testing.assert_close(
        torch.tensor([keyframe.start_percent for keyframe in result.keyframes]),
        torch.tensor([0.1, 0.4, 0.7, 0.75]),
    )
    assert [keyframe.guarantee_steps for keyframe in result.keyframes] == [1, 0, 0, 1]


@pytest.mark.parametrize("count", (2, 4, 8, 11))
def test_combine_hooks_preserves_singleton_and_clones_multi_group_inputs(
    count: int,
) -> None:
    groups = [_group(float(index + 1)) for index in reversed(range(count))]
    owners = [object() for _ in groups]
    for group, owner in zip(groups, owners, strict=True):
        group.hooks[0].weights = {}
        group.hooks[0].weights_clip = {}
        group._dinkster_resident_refs = (owner,)
    combined = CombineHooks.execute(
        hooks=Members(Item(str(index), group) for index, group in enumerate(groups))
    )["HOOKS"]

    assert len(combined.hooks) == count
    assert [hook.strength_model for hook in combined.hooks] == [
        float(index + 1) for index in reversed(range(count))
    ]
    assert all(
        result is not source.hooks[0] for result, source in zip(combined.hooks, groups, strict=True)
    )
    assert combined._dinkster_resident_refs == tuple(owners)
    assert all(
        result.weights is source.hooks[0].weights
        and result.weights_clip is source.hooks[0].weights_clip
        for result, source in zip(combined.hooks, groups, strict=True)
    )
    assert (
        CombineHooks.execute(hooks=Members((Item("2", groups[0]), Item("1", None))))["HOOKS"]
        is groups[0]
    )
    assert CombineHooks.execute(hooks=Members((Item("1", None), Item("2", None))))["HOOKS"] is None


@pytest.mark.parametrize("count", (2, 4, 8))
@pytest.mark.parametrize("source", ("CombineHooks{count}", "dinkster.models.combine_hooks{count}"))
def test_old_combine_hooks_runs_preserve_group_order(source: str, count: int) -> None:
    import asyncio

    groups = [_group(strength) for strength in (0.25, -2, 3.5, 0.75, -1, 7, 0, 9)[:count]]
    expected = _hooks().HookGroup.combine_all_hooks(groups)

    class HookSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.hook_source",
                body=(
                    Input("index", TypeExpr.concrete("INT")),
                    Output("hooks", TypeExpr.concrete(HOOKS_TYPE)),
                ),
            )

        @classmethod
        def execute(cls, *, index: int) -> dict[str, object]:
            return {"hooks": groups[index]}

    async def run() -> Any:
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        engine = Engine(
            schemas=build_schemas((CombineHooks, HookSource)),
            registry=registry,
            worker=InProcessWorker(build_node_types((CombineHooks, HookSource)), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            nodes={
                **{
                    str(index): GraphNode("test.hook_source", {"index": index})
                    for index in range(count)
                },
                "combine": GraphNode(
                    source.format(count=count),
                    {
                        f"hooks_{letter}": Link(str(index), "hooks")
                        for index, letter in enumerate("ABCDEFGH"[:count])
                    },
                ),
            }
        )
        result = await engine.run(graph, ["combine"])
        return result.outputs["combine"]["HOOKS"].resolve()

    actual = asyncio.run(run())
    assert [hook.strength_model for hook in actual.hooks] == [
        hook.strength_model for hook in expected.hooks
    ]
    assert [hook.hook_ref for hook in actual.hooks] == [hook.hook_ref for hook in expected.hooks]
