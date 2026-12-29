"""Admission of native bound model-file loaders."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dinkster_api.v1 import AssetRef, digest_bytes
from dinkster_ltx import model_file_loaders as ltx_loaders


class _Resolver:
    def __init__(self, path: Path) -> None:
        self.path = path

    def resolve(self, digest: str) -> Path:
        return self.path


def _asset(path: Path) -> AssetRef:
    data = path.read_bytes()
    return AssetRef(digest_bytes(data), path.name, len(data), resolver=_Resolver(path))


def test_ltx_text_encoder_admits_omitted_device_with_default(tmp_path: Path) -> None:
    from dinkster_graph import Graph, GraphNode
    from dinkster_graph.validate import validate

    path = tmp_path / "fixture.safetensors"
    path.write_bytes(b"fixture")
    asset = _asset(path).to_wire()
    schema = ltx_loaders.LTXAVTextEncoderLoader.schema()
    graph = Graph(
        nodes={
            "loader": GraphNode(
                "dinkster.ltx.ltxav_text_encoder_loader",
                {"text_encoder": asset, "ckpt_name": asset},
            )
        }
    )
    assert validate(graph, {schema.node_type: schema}, ["loader"]) == []


@pytest.mark.parametrize("count", [1, 2, 3, 4, "ltx"])
def test_text_encoder_loaders_keep_weights_tracked_and_restore_caller_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int | str
) -> None:
    import sys

    from dinkster_api.v1 import Item, Members
    from dinkster_models import clip_loaders, model_file_loaders

    path = tmp_path / "encoder.safetensors"
    path.write_bytes(b"fixture")
    asset = _asset(path)
    failure = RuntimeError("loading failed")
    fail = False
    loaded = []

    def load_clip(**kwargs: object) -> object:
        assert not torch.is_grad_enabled()
        if fail:
            raise failure
        weight = torch.nn.Parameter(torch.tensor([3.0, -7.0]), requires_grad=False)
        loaded.append(weight)
        return weight

    monkeypatch.setitem(
        sys.modules,
        "dinkster_inference.sd",
        SimpleNamespace(load_clip=load_clip, CLIPType=SimpleNamespace(STABLE_DIFFUSION=1, LTXV=2)),
    )
    for module in (clip_loaders, model_file_loaders, ltx_loaders):
        monkeypatch.setattr(module, "initialize_inference_process", lambda: None)
    monkeypatch.setattr(model_file_loaders, "load_native", lambda *_: None)

    def execute() -> object:
        if count == "ltx":
            return ltx_loaders.LTXAVTextEncoderLoader.execute(text_encoder=asset, ckpt_name=asset)[
                "CLIP"
            ]
        assert isinstance(count, int)
        return clip_loaders.OrderedCLIPLoader.execute(
            encoders=Members(Item(str(i), asset) for i in range(count)), type="auto"
        )["CLIP"]

    with torch.inference_mode():
        weight = execute()
        assert isinstance(weight, torch.nn.Parameter)
        assert weight is loaded[-1] and not weight.is_inference()
        version = weight._version
        weight.add_(2)
        assert weight._version > version
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        fail = True
        with pytest.raises(RuntimeError) as caught:
            execute()
        assert caught.value is failure
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
    assert torch.is_grad_enabled()
