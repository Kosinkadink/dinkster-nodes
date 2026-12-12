from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import pytest
from dinkster_graph import Graph, GraphNode, TypedLiteral, validate
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import IsolatedWorker

from tests.async_scenarios import run_scenario


@pytest.mark.parametrize(
    ("pack", "module", "node_type", "input_id"),
    (
        (
            "upscale",
            "dinkster_upscale",
            "dinkster.upscale.upscale_model_loader",
            "model_name",
        ),
        (
            "vision-background-removal",
            "dinkster_vision_background_removal",
            "dinkster.vision.background.removal.load_background_removal_model",
            "bg_removal_name",
        ),
    ),
)
def test_isolated_vision_accepts_canonical_typed_literals_without_aliases(
    pack: str, module: str, node_type: str, input_id: str
) -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        import_module(module).register_types(registry)
        manifest = (
            Path(__file__).parent.parent / f"packages/dinkster-nodes-{pack}/dinkster-pack.toml"
        )
        worker = IsolatedWorker(manifest, registry, python=sys.executable)
        await worker.start()
        try:
            for stamp in ("ASSET", "dinkster.asset"):
                graph = Graph(
                    nodes={
                        "vision": GraphNode(
                            node_type,
                            {
                                input_id: TypedLiteral(
                                    stamp,
                                    {
                                        "digest": "blake3:" + "a" * 64,
                                        "name": "upscale.pth",
                                    },
                                ),
                            },
                        ),
                    }
                )
                errors = [
                    d
                    for d in validate(graph, worker.schemas, ["vision"], known_types=registry)
                    if d.severity == "error"
                ]
                if stamp == "ASSET":
                    assert errors == []
                else:
                    assert [d.code for d in errors] == ["typed-literal-unknown-type"]
        finally:
            await worker.close()

    run_scenario(scenario())
