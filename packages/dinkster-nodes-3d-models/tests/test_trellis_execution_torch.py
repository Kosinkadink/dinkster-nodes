"""Trellis runs the VAE directly, outside its public decode methods."""

from contextvars import Context
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from dinkster_3d_models.trellis import VaeDecodeTextureTrellis
from dinkster_3d_models.trellis_shape import VaeDecodeShapeTrellis
from dinkster_3d_models.trellis_structure import VaeDecodeStructureTrellis2
from dinkster_3d_models.trellis_upsample import Trellis2UpsampleStage
from dinkster_inference import memory_reservations as reservations


def vae(model: torch.nn.Module) -> SimpleNamespace:
    return SimpleNamespace(
        patcher=SimpleNamespace(model=model, load_device=torch.device("cpu"), model_size=lambda: 1),
        vae_dtype=torch.float32,
        first_stage_model=model,
        prepare_decode=lambda *a, **kw: 1,
    )


@pytest.mark.parametrize(
    ("node", "forward"),
    [
        (VaeDecodeStructureTrellis2, "decode_structure"),
        (VaeDecodeTextureTrellis, "decode_tex_slat"),
        (VaeDecodeShapeTrellis, "decode_shape_slat"),
        (Trellis2UpsampleStage, "upsample_shape"),
    ],
)
def test_direct_vae_execution(node: Any, forward: str) -> None:
    coords = torch.zeros((1, 4), dtype=torch.int32)
    latent = {"samples": torch.ones(1, 32, 1, 1), "coords": coords, "coord_resolution": 2}
    inputs: dict[str, Any] = {"samples": latent}
    if node is Trellis2UpsampleStage:
        inputs = {"shape_latent": latent, "positive": [], "negative": []}
    elif node is VaeDecodeTextureTrellis:
        inputs["shape_subdivides"] = [
            {"feats": torch.ones(1, 1), "coords": coords, "shape": (1, 1), "scale": (1, 1, 1)}
        ]

    model = torch.nn.Module()
    owner, competitor = vae(model), vae(model)
    competitor.prepare_decode = lambda *a, **kw: pytest.fail("competing job reached prepare")

    def check_busy(*args: Any, **kwargs: Any) -> int:
        with pytest.raises(reservations.AdmissionRefused) as error:
            Context().run(node.execute, vae=competitor, **inputs)
        assert error.value.reason == reservations.MODEL_IN_USE and error.value.temporary
        return 1

    def structure(other: SimpleNamespace) -> None:
        other.first_stage_model.decode_structure = lambda chunk: chunk
        result = VaeDecodeStructureTrellis2.execute(
            samples={"samples": torch.ones(1, 1, 1, 1, 1)}, vae=other, resolution="1"
        )
        assert result["voxel"]["data"].item() == 1

    def fail_forward(*args: Any, **kwargs: Any) -> None:
        check_busy()
        Context().run(structure, vae(torch.nn.Module()))
        raise RuntimeError("forward failed")

    owner.prepare_decode = check_busy
    setattr(model, forward, fail_forward)
    with pytest.raises(RuntimeError, match="forward failed"):
        node.execute(vae=owner, **inputs)

    def retry() -> None:
        with reservations.job(), reservations.executing([owner.patcher]):
            structure(vae(model))

    Context().run(retry)
