"""Real checkpoint loading through the public interpolation node."""

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    AssetRef,
    initialize_inference_process,
)
from dinkster_assets import digest_file
from dinkster_video.interpolation_loader import FrameInterpolationModelLoader
from safetensors.torch import save_file

_FIXTURES = Path(__file__).parent / "fixtures/interpolation"


def _reference_state(kind: str) -> dict[str, torch.Tensor]:
    metadata = json.loads((_FIXTURES / "reference.json").read_text())
    generator = torch.Generator().manual_seed(metadata["seed"])
    return {
        key: torch.randn(shape, generator=generator) * metadata["weight_scale"]
        for key, shape in metadata["models"][kind]["shapes"].items()
    }


def _reference_film(state: dict[str, torch.Tensor]) -> Any:
    metadata = json.loads((_FIXTURES / "reference.json").read_text())
    # Keep the archived numerical fixture intact even though FILM now uses a runtime oracle.
    assert hashlib.sha256((_FIXTURES / "outputs.npz").read_bytes()).hexdigest() == (
        "776e1d72ebff058a994eb8682a6242809bdd6030c472bd4028eadec8bd370e52"
    )
    path = _FIXTURES / "film_net.py.txt"
    source = path.read_bytes()
    assert hashlib.sha256(source).hexdigest() == metadata["models"]["film"]["source_sha256"]
    tree = ast.parse(source, filename=str(path))
    # Only the operations provider changes; the frozen reference arithmetic is untouched.
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.Import)
            and any(alias.name == "comfy.ops" for alias in node.names)
            or isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "ops" for target in node.targets)
        )
    ]
    scope: dict[str, Any] = {"ops": torch.nn}
    exec(compile(tree, str(path), "exec"), scope)
    model = scope["FILMNet"]()
    model.load_state_dict(state)
    return model.eval()


class _Resolver:
    def __init__(self, path: Path) -> None:
        self.path = path

    def resolve(self, _digest: str) -> Path:
        return self.path


@pytest.mark.parametrize(
    ("kind", "mkldnn_enabled"),
    (("film", True), ("film", False), ("rife", True), ("raw-rife", True)),
    ids=("film", "film-native", "rife", "raw-rife"),
)
def test_real_checkpoint_loads_exact_weights_and_configuration(
    tmp_path: Path, kind: str, mkldnn_enabled: bool
) -> None:
    initialize_inference_process()
    from dinkster_inference.model_patcher import CoreModelPatcher

    architecture = "film" if kind == "film" else "rife"
    expected = _reference_state(architecture)
    stored = expected
    if kind == "raw-rife":
        stored = {
            "module." + key.replace("blocks.", "block"): value for key, value in expected.items()
        }
        stored["module.teacher.discarded"] = torch.tensor([73.0])
        stored["module.caltime.discarded"] = torch.tensor([-19.0])
    path = tmp_path / "interpolation.safetensors"
    save_file(stored, path)
    digest = digest_file(path)
    asset = AssetRef(digest, path.name, path.stat().st_size, resolver=_Resolver(path))
    result = FrameInterpolationModelLoader.execute(model_name=asset)["INTERP_MODEL"]
    assert isinstance(result, CoreModelPatcher)
    assert not result.model.training
    assert result.model.get_dtype() == torch.float32
    actual = result.model.state_dict()
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    with (
        np.load(_FIXTURES / "outputs.npz") as fixture,
        torch.inference_mode(),
        torch.backends.mkldnn.flags(enabled=mkldnn_enabled),
    ):
        images = torch.from_numpy(fixture["images"])
        output = result.model(images[:1].movedim(-1, 1), images[1:2].movedim(-1, 1), timestep=0.375)
        if kind == "film":
            # Float32 convolution accumulation varies across CPU backends. Compare the
            # independent fixed-source model on this backend, retaining bit equality.
            reference = _reference_film(expected)
            expected_output = reference(
                images[:1].movedim(-1, 1), images[1:2].movedim(-1, 1), timestep=0.375
            )
        else:
            expected_output = torch.from_numpy(fixture[architecture])
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    assert digest_file(path) == digest
    if kind != "film":
        assert result.model.encode.cnn3.out_channels == 6
        assert [block.conv0[1][0].out_channels for block in result.model.blocks] == [
            8,
            10,
            12,
            14,
            16,
        ]


def test_unrecognized_checkpoint_has_reference_error(tmp_path: Path) -> None:
    initialize_inference_process()
    path = tmp_path / "unknown.safetensors"
    save_file({"unrelated.weight": torch.tensor([[1.0, -3.0]])}, path)
    asset = AssetRef(digest_file(path), path.name, path.stat().st_size, resolver=_Resolver(path))
    with pytest.raises(ValueError, match="^Unrecognized frame interpolation model format$"):
        FrameInterpolationModelLoader.execute(model_name=asset)
