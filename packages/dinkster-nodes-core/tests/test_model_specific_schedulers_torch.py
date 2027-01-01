"""Sampling trajectories match independent upstream table interpolation."""

from __future__ import annotations

import pytest
import torch
from dinkster_core.sampling.model_specific_schedulers import (
    AlignYourStepsScheduler,
    GITSScheduler,
    OptimalStepsScheduler,
)


# ComfyUI d57b9d0ab8a695304490d90afdad026af1cabfe1, comfy_extras/nodes_{align_your_steps,
# gits,optimalsteps}.py. Values use scalar log-space interpolation of upstream tables,
# then the public denoise suffix and terminal zero, independently of pack code.
@pytest.mark.parametrize(
    ("node", "selection", "table_steps", "steps", "denoise", "expected"),
    (
        (
            AlignYourStepsScheduler,
            {"model_type": "SD1"},
            10,
            13,
            0.5,
            [1.2099587975, 0.9079996400, 0.6722749444, 0.4631532187, 0.2547783981, 0.1035963074, 0],
        ),
        (
            GITSScheduler,
            {"coeff": 1.2},
            20,
            21,
            0.5,
            [
                0.4559398619,
                0.3806145967,
                0.3255537365,
                0.2813038243,
                0.2430960899,
                0.2188393333,
                0.1931348769,
                0.1652135374,
                0.1335366712,
                0.0927250346,
                0,
            ],
        ),
        (
            OptimalStepsScheduler,
            {"model_type": "FLUX"},
            10,
            13,
            0.6,
            [
                0.9673791887,
                0.9543250697,
                0.9349368964,
                0.9018269476,
                0.8350953285,
                0.6248817834,
                0.4037560160,
                0.0764508621,
                0,
            ],
        ),
    ),
)
def test_interpolated_partial_schedule_is_independent_of_prior_calls(
    node, selection, table_steps, steps, denoise, expected
) -> None:
    node.execute(**selection, steps=table_steps, denoise=1.0)
    for _ in range(2):
        sigmas = node.execute(**selection, steps=steps, denoise=denoise)["SIGMAS"]
        torch.testing.assert_close(sigmas, torch.tensor(expected), rtol=1e-6, atol=1e-7)
        with torch.inference_mode():
            sigmas.fill_(123.0)
    empty = node.execute(**selection, steps=steps, denoise=0.0)["SIGMAS"]
    assert torch.equal(empty, torch.tensor([]))
