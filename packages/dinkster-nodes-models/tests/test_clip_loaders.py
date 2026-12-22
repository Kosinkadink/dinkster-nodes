"""Ordered encoder layouts preserve loader arguments and output identity."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from dinkster_api.v1 import Item, LocalAssetRef, Members
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_models import clip_loaders, model_file_loaders
from dinkster_models.clip_loaders import OrderedCLIPLoader


@pytest.mark.parametrize("count", (1, 2, 3, 4))
@pytest.mark.parametrize("source_kind", ("native", "comfy", "gguf"))
def test_legacy_encoder_layout_preserves_values_and_connections(
    count: int, source_kind: str
) -> None:
    native = ("clip_loader", "dual_clip_loader", "triple_clip_loader", "quadruple_clip_loader")
    comfy = ("CLIPLoader", "DualCLIPLoader", "TripleCLIPLoader", "QuadrupleCLIPLoader")
    source = (
        f"dinkster.models.{native[count - 1]}"
        if source_kind == "native"
        else (comfy[count - 1] + ("GGUF" if source_kind == "gguf" else ""))
    )
    names = ["clip_name"] if count == 1 else [f"clip_name{i}" for i in range(1, count + 1)]
    inputs: dict[str, object] = {
        name: Link(f"source-{index}", "asset") if index % 2 else f"encoder-{index}.gguf"
        for index, name in enumerate(names, 1)
    }
    if count <= 2:
        inputs["type"] = "sd3"
        if source_kind != "gguf":
            inputs["device"] = "cpu"
    schema = OrderedCLIPLoader.schema()
    graph = migrate_node_replacements(
        Graph(
            {
                "load": GraphNode(source, inputs),
                "sink": GraphNode("sink", {"clip": Link("load", "CLIP")}),
            }
        ),
        {schema.node_type: schema},
    )
    loaded = graph.nodes["load"]
    assert isinstance(loaded, GraphNode)
    assert loaded.node_type == schema.node_type
    assert dict(loaded.inputs) == {
        **{f"encoders.{index}": inputs[name] for index, name in enumerate(names, 1)},
        "type": "sd3" if count <= 2 else "auto",
        "device": "cpu" if count <= 2 and source_kind != "gguf" else "default",
    }
    assert graph.nodes["sink"].inputs["clip"] == Link("load", "CLIP")


@pytest.mark.parametrize(
    "count,type_name",
    (
        *((1, name) for name in model_file_loaders.CLIP_TYPES),
        *((2, name) for name in model_file_loaders.DUAL_CLIP_TYPES),
        (1, "auto"),
        (2, "auto"),
        (3, "auto"),
        (4, "auto"),
    ),
)
def test_ordered_encoders_keep_dispatch_arguments_and_result(
    count: int, type_name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, object]] = []
    output = object()

    def load_clip(**kwargs: object) -> object:
        calls.append(kwargs)
        return output

    types = {
        name.upper(): object()
        for name in (*model_file_loaders.CLIP_TYPES, *model_file_loaders.DUAL_CLIP_TYPES)
    }
    monkeypatch.setitem(
        sys.modules,
        "dinkster_inference.sd",
        SimpleNamespace(load_clip=load_clip, CLIPType=SimpleNamespace(**types)),
    )
    monkeypatch.setattr(clip_loaders, "initialize_inference_process", lambda: None)
    monkeypatch.setattr(model_file_loaders, "initialize_inference_process", lambda: None)
    monkeypatch.setattr(model_file_loaders, "load_native", lambda *_: None)
    roots = [str(tmp_path / "embedding-b"), str(tmp_path / "embedding-a")]
    monkeypatch.setattr(model_file_loaders, "_embedding_roots", lambda: roots)
    monkeypatch.setattr(clip_loaders, "mount_roots_for_kind", lambda _: roots)
    monkeypatch.setattr(LocalAssetRef, "local_path", lambda self: tmp_path / self.name)
    # Non-sorted stable member keys make accidental key sorting observable.
    encoders = Members(
        Item(key, LocalAssetRef(key, f"role-{key}.gguf", 0, key))
        for key in ("9", "2", "7", "1")[:count]
    )
    paths = [str(tmp_path / f"role-{key}.gguf") for key in ("9", "2", "7", "1")[:count]]
    for device in ("default", "cpu") if count <= 2 else ("default",):
        result = OrderedCLIPLoader.execute(encoders=encoders, type=type_name, device=device)
        assert result["CLIP"] is output
        expected: dict[str, object] = {"ckpt_paths": paths, "embedding_directory": roots}
        if count <= 2:
            selected = (
                ("stable_diffusion" if count == 1 else "sdxl") if type_name == "auto" else type_name
            )
            expected["clip_type"] = types[selected.upper()]
            if device == "cpu":
                import torch

                expected["model_options"] = {
                    "load_device": torch.device("cpu"),
                    "offload_device": torch.device("cpu"),
                }
            else:
                expected["model_options"] = {}
        assert calls == [expected]
        calls.clear()
    if count <= 2:
        selections: list[tuple[object, ...]] = []

        def native(kind: str, *assets: object) -> object:
            selections.append((kind, *assets))
            return output

        monkeypatch.setattr(model_file_loaders, "load_native", native)
        assert OrderedCLIPLoader.execute(encoders=encoders, type=type_name)["CLIP"] is output
        assert calls == []
        kind = "text-encoder" if count == 1 else "text-encoder-pair"
        assert selections == [(f"{kind}/{selected}", *(item.value for item in encoders))]


@pytest.mark.parametrize(
    "count,type_name,device",
    (
        (0, "auto", "default"),
        (5, "auto", "default"),
        (1, "sdxl", "default"),
        (2, "stable_diffusion", "default"),
        (3, "sd3", "default"),
        (4, "hidream", "default"),
        (3, "auto", "cpu"),
        (4, "auto", "cpu"),
        (1, "auto", "cuda"),
    ),
)
def test_unsupported_layout_is_rejected_before_loading(
    count: int, type_name: str, device: str
) -> None:
    with pytest.raises(ValueError):
        OrderedCLIPLoader.execute(
            encoders=Members(Item(str(i), None) for i in range(count)),
            type=type_name,
            device=device,
        )
