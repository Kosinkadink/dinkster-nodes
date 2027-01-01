"""CPU behavior checks for native perpendicular negative guidance."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from dinkster_api.v1 import (
    initialize_inference_process,
)
from dinkster_core.sampling.perpneg import PerpNegGuider


def _model_patcher() -> Any:
    initialize_inference_process()
    from dinkster_inference.model_patcher import ModelPatcher

    return ModelPatcher(torch.nn.Linear(2, 2), torch.device("cpu"), torch.device("cpu"))


def test_perpneg_guider_uses_pinned_cfg_batch_callbacks_and_preserves_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initialize_inference_process()
    from dinkster_inference import samplers

    source = _model_patcher()
    positive = torch.tensor([[[[4.0, -3.0]]]])
    negative = torch.tensor([[[[1.0, 5.0]]]])
    empty = torch.tensor([[[[-2.0, 1.0]]]])
    x = torch.tensor([[[[9.0, 7.0]]]])
    calls: list[list[Any]] = []

    def calc(model: Any, conds: list[Any], *_: Any) -> list[torch.Tensor]:
        calls.append(conds)
        return [positive, negative, empty]

    monkeypatch.setattr(samplers, "calc_cond_batch", calc)
    guider = PerpNegGuider.execute(
        model=source,
        positive=[["positive", {}]],
        negative=[["negative", {}]],
        empty_conditioning=[["empty", {}]],
        cfg=2.5,
        neg_scale=0.75,
    )["GUIDER"]
    guider.inner_model = source
    guider.conds = guider.original_conds
    trace: list[str] = []

    def pre(args: dict[str, Any]) -> list[torch.Tensor]:
        trace.append("pre")
        assert args["conds_out"] == [positive, negative, empty]
        return [prediction * 2.0 for prediction in args["conds_out"]]

    def post(args: dict[str, Any]) -> torch.Tensor:
        trace.append("post")
        assert torch.equal(args["empty_cond_denoised"], empty * 2.0)
        assert torch.equal(args["cond_denoised"], positive * 2.0)
        assert torch.equal(args["uncond_denoised"], negative * 2.0)
        return args["denoised"] + torch.tensor([[[[1.0, -2.0]]]])

    options = {
        "marker": object(),
        "sampler_pre_cfg_function": [pre],
        "sampler_post_cfg_function": [post],
    }
    before = x.clone()
    actual = guider.predict_noise(x, torch.tensor([3.0]), options)
    torch.testing.assert_close(actual, torch.tensor([[[[216.0 / 13.0, -925.0 / 26.0]]]]))
    assert trace == ["pre", "post"]
    assert len(calls) == 1 and all(condition is not None for condition in calls[0])
    assert torch.equal(x, before)
    assert source.model_options.get("sampler_cfg_function") is None
