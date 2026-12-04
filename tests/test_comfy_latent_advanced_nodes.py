"""Advanced latent nodes preserve the native ComfyUI contracts."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from dinkster_latent import NODES
from dinkster_latent.latent_advanced import (
    LatentBatchSeedBehavior,
    LatentConcat,
    LatentCut,
    LatentCutToBatch,
    LatentMultiply,
)


class ArrayTensor:
    def __init__(self, values: object) -> None:
        self.array = np.asarray(values, dtype=np.float64)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape

    @property
    def ndim(self) -> int:
        return self.array.ndim

    def detach(self) -> ArrayTensor:
        return self

    def __getitem__(self, key: object) -> ArrayTensor:
        return ArrayTensor(self.array[cast(Any, key)])

    def __add__(self, other: object) -> ArrayTensor:
        return ArrayTensor(self.array + _array(other))

    def __sub__(self, other: object) -> ArrayTensor:
        return ArrayTensor(self.array - _array(other))

    def __mul__(self, other: object) -> ArrayTensor:
        return ArrayTensor(self.array * _array(other))

    def __truediv__(self, other: object) -> ArrayTensor:
        with np.errstate(divide="ignore", invalid="ignore"):
            return ArrayTensor(self.array / _array(other))

    def clone(self) -> ArrayTensor:
        return ArrayTensor(self.array.copy())

    def movedim(self, source: int, destination: int) -> ArrayTensor:
        return ArrayTensor(np.moveaxis(self.array, source, destination))

    def narrow(self, dim: int, start: int, length: int) -> ArrayTensor:
        slices = [slice(None)] * self.ndim
        slices[dim] = slice(start, start + length)
        return ArrayTensor(self.array[tuple(slices)])

    def repeat(self, *shape: object) -> ArrayTensor:
        dimensions = shape[0] if len(shape) == 1 else shape
        return ArrayTensor(np.tile(self.array, cast(tuple[int, ...], dimensions)))

    def reshape(self, shape: list[int] | tuple[int, ...]) -> ArrayTensor:
        return ArrayTensor(self.array.reshape(shape))


def _array(value: object) -> Any:
    return value.array if isinstance(value, ArrayTensor) else value


def _latent(output: object) -> dict[str, Any]:
    return cast(dict[str, Any], cast(dict[str, object], output)["LATENT"])


@pytest.fixture(autouse=True)
def tensor_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def repeat_to_batch_size(tensor: ArrayTensor, batch_size: int) -> ArrayTensor:
        if tensor.shape[0] > batch_size:
            return tensor.narrow(0, 0, batch_size)
        if tensor.shape[0] < batch_size:
            return tensor.repeat(
                math.ceil(batch_size / tensor.shape[0]), *([1] * (tensor.ndim - 1))
            ).narrow(0, 0, batch_size)
        return tensor

    def common_upscale(
        tensor: ArrayTensor, width: int, height: int, _method: str, _crop: str
    ) -> ArrayTensor:
        return ArrayTensor(np.resize(tensor.array, (*tensor.shape[:-2], height, width)))

    torch = SimpleNamespace(
        cat=lambda values, dim: ArrayTensor(
            np.concatenate([value.array for value in values], axis=dim)
        ),
        narrow=lambda tensor, dim, start, length: tensor.narrow(dim, start, length),
        nan_to_num=lambda tensor: ArrayTensor(np.nan_to_num(tensor.array)),
        linalg=SimpleNamespace(
            vector_norm=lambda tensor, dim: ArrayTensor(
                np.linalg.vector_norm(tensor.array, axis=dim)
            )
        ),
    )
    utils = SimpleNamespace(
        common_upscale=common_upscale, repeat_to_batch_size=repeat_to_batch_size
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "dinkster_inference", SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "dinkster_inference.utils", utils)


def test_advanced_latent_schemas_have_exact_core_interfaces() -> None:
    nodes = (
        LatentMultiply,
        LatentConcat,
        LatentCut,
        LatentCutToBatch,
        LatentBatchSeedBehavior,
    )
    expected = (
        (
            "dinkster.latent.latent_multiply",
            "LatentMultiply",
            "model/latent/advanced",
            ("samples", "multiplier"),
        ),
        (
            "dinkster.latent.latent_concat",
            "LatentConcat",
            "model/latent/advanced",
            ("samples1", "samples2", "dim"),
        ),
        (
            "dinkster.latent.latent_cut",
            "LatentCut",
            "model/latent/advanced",
            ("samples", "dim", "index", "amount"),
        ),
        (
            "dinkster.latent.latent_cut_to_batch",
            "LatentCutToBatch",
            "model/latent/advanced",
            ("samples", "dim", "slice_size"),
        ),
        (
            "dinkster.latent.latent_batch_seed_behavior",
            "LatentBatchSeedBehavior",
            "model/latent/advanced",
            ("samples", "seed_behavior"),
        ),
    )
    assert len(nodes) == len(expected)
    for node, (node_type, display_name, category, inputs) in zip(nodes, expected, strict=True):
        assert node in NODES
        schema = node.schema()
        assert (schema.node_type, schema.display_name, schema.category) == (
            node_type,
            display_name,
            category,
        )
        assert tuple(input_spec.id for input_spec in schema.inputs) == inputs
        assert tuple(output_spec.type.types for output_spec in schema.outputs) == (("LATENT",),)


def test_multiply_preserves_first_metadata() -> None:
    first = {"samples": ArrayTensor(np.ones((2, 1, 2, 2))), "batch_index": [4, 8], "note": "first"}
    multiplied = _latent(LatentMultiply.execute(samples=first, multiplier=-2.0))
    assert np.all(multiplied["samples"].array == -2.0)
    assert multiplied["note"] == "first"


def test_cut_keeps_noise_masks_aligned_through_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    import torch
    from dinkster_api.v1 import (
        CORE_INT,
        LATENT_TYPE,
        Input,
        Node,
        NodeSchema,
        Output,
        TypeExpr,
        TypeRegistry,
        register_inference_types,
    )
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_graph import Graph, GraphNode, Link
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import register_core_types
    from dinkster_workers import InProcessWorker

    from tests.async_scenarios import run_scenario

    samples = torch.arange(240, dtype=torch.float32).reshape(2, 4, 5, 2, 3)
    mask = torch.arange(60, dtype=torch.float32).reshape(2, 1, 5, 2, 3) / 60
    broadcast = mask[:, :, :1]
    lower_rank = mask[:, 0]
    mismatched = mask[:, :, :4]
    cases = (
        (mask, "t", 0, 3, samples[:, :, :3], mask[:, :, :3]),
        (mask, "t", -3, 99, samples[:, :, 2:], mask[:, :, 2:]),
        (mask, "t", -99, 2, samples[:, :, :2], mask[:, :, :2]),
        (mask, "t", 99, 9, samples[:, :, -1:], mask[:, :, -1:]),
        (mask, "y", 1, 99, samples[:, :, :, 1:], mask[:, :, :, 1:]),
        (mask, "x", -2, 1, samples[:, :, :, :, 1:2], mask[:, :, :, :, 1:2]),
        (broadcast, "t", 0, 3, samples[:, :, :3], broadcast),
        (None, "t", 0, 3, samples[:, :, :3], None),
        (lower_rank, "t", 0, 3, samples[:, :, :3], lower_rank[:, :3]),
        (mask[0, 0], "t", 0, 3, samples[:, :, :3], mask[0, 0]),
        (mask[0, 0, 0], "t", 0, 3, samples[:, :, :3], mask[0, 0, 0]),
        (mismatched, "t", 0, 3, samples[:, :, :3], mismatched),
    )

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="latent-fixture.cut_source",
                body=(
                    Input("case", TypeExpr.concrete(CORE_INT)),
                    Output("latent", TypeExpr.concrete(LATENT_TYPE)),
                ),
            )

        @classmethod
        def execute(cls, *, case: int) -> Any:
            latent: dict[str, Any] = {"samples": samples, "note": "keep"}
            if cases[case][0] is not None:
                latent["noise_mask"] = cases[case][0]
            return cls.outputs(latent=latent)

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_inference_types(registry)
        nodes = (Source, LatentCut)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        for case, (_, dim, index, amount, expected_samples, expected_mask) in enumerate(cases):
            result = await engine.run(
                Graph(
                    {
                        "source": GraphNode("latent-fixture.cut_source", {"case": case}),
                        "cut": GraphNode(
                            "dinkster.latent.latent_cut",
                            {
                                "samples": Link("source", "latent"),
                                "dim": dim,
                                "index": index,
                                "amount": amount,
                            },
                        ),
                    }
                ),
                ["cut"],
            )
            latent = cast(dict[str, Any], result.outputs["cut"]["LATENT"].resolve())
            torch.testing.assert_close(latent["samples"], expected_samples)
            assert latent["note"] == "keep"
            if expected_mask is None:
                assert "noise_mask" not in latent
            else:
                torch.testing.assert_close(latent["noise_mask"], expected_mask)
        torch.testing.assert_close(samples, torch.arange(240).reshape(2, 4, 5, 2, 3).float())
        torch.testing.assert_close(mask, torch.arange(60).reshape(2, 1, 5, 2, 3).float() / 60)

    run_scenario(scenario())


@pytest.mark.parametrize("dim,axis", (("x", -1), ("y", -2), ("t", -3)))
def test_cut_handles_negative_and_overbound_indices_for_5d_latents(dim: str, axis: int) -> None:
    source = ArrayTensor(np.arange(2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6))
    negative = _latent(
        LatentCut.execute(samples={"samples": source}, dim=dim, index=-99, amount=2)
    )["samples"]
    overbound = _latent(
        LatentCut.execute(samples={"samples": source}, dim=dim, index=99, amount=9)
    )["samples"]
    assert negative.shape[axis] == 2
    assert overbound.shape[axis] == 1


def test_concat_cut_to_batch_and_batch_index_metadata() -> None:
    first = {"samples": ArrayTensor(np.ones((2, 1, 1, 3))), "batch_index": [7, 8]}
    second = {"samples": ArrayTensor(np.full((1, 1, 1, 3), 2.0))}
    concat = _latent(LatentConcat.execute(samples1=first, samples2=second, dim="-x"))["samples"]
    assert concat.array[0, 0, 0].tolist() == [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]
    cut_to_batch = _latent(
        LatentCutToBatch.execute(
            samples={"samples": ArrayTensor(np.arange(10).reshape(1, 1, 1, 10))},
            dim="x",
            slice_size=3,
        )
    )["samples"]
    assert cut_to_batch.shape == (3, 1, 1, 3)
    batched = {"samples": ArrayTensor(np.ones((3, 1, 1, 3))), "batch_index": [7, 8, 0]}
    assert _latent(LatentBatchSeedBehavior.execute(samples=batched, seed_behavior="fixed"))[
        "batch_index"
    ] == [7, 7, 7]
    assert "batch_index" not in _latent(
        LatentBatchSeedBehavior.execute(samples=batched, seed_behavior="random")
    )
