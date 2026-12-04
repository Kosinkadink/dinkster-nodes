"""Nondefault scheduler controls change the actual sampling trajectory."""

from __future__ import annotations

import math

import pytest
import torch
from dinkster_sampling.sigma_schedulers import (
    ExponentialScheduler,
    KarrasScheduler,
    LaplaceScheduler,
    PolyexponentialScheduler,
    VPScheduler,
)


# Scalar equations from ComfyUI d57b9d0ab8a695304490d90afdad026af1cabfe1,
# comfy/k_diffusion/sampling.py. Independent math operations avoid using the
# inference implementation to generate its own expected outputs.
@pytest.mark.parametrize(
    ("node", "controls", "expected"),
    (
        (
            KarrasScheduler,
            {"sigma_max": 3.7, "sigma_min": 0.13, "rho": 3.2},
            [(3.7 ** (1 / 3.2) * (1 - i / 3) + 0.13 ** (1 / 3.2) * i / 3) ** 3.2 for i in range(4)]
            + [0],
        ),
        (
            ExponentialScheduler,
            {"sigma_max": 3.7, "sigma_min": 0.13},
            [math.exp(math.log(3.7) * (1 - i / 3) + math.log(0.13) * i / 3) for i in range(4)]
            + [0],
        ),
        (
            PolyexponentialScheduler,
            {"sigma_max": 3.7, "sigma_min": 0.13, "rho": 2.3},
            [math.exp((1 - i / 3) ** 2.3 * math.log(3.7 / 0.13) + math.log(0.13)) for i in range(4)]
            + [0],
        ),
        (
            LaplaceScheduler,
            {"sigma_max": 3.7, "sigma_min": 0.13, "mu": 0.4, "beta": 0.7},
            [
                min(
                    3.7,
                    max(
                        0.13,
                        math.exp(
                            0.4
                            - 0.7 * (1 if i < 2 else -1) * math.log(1 - 2 * abs(0.5 - i / 3) + 1e-5)
                        ),
                    ),
                )
                for i in range(4)
            ],
        ),
        (
            VPScheduler,
            {"beta_d": 4.3, "beta_min": 0.27, "eps_s": 0.09},
            [
                math.sqrt(math.expm1(4.3 * (1 - 0.91 * i / 3) ** 2 / 2 + 0.27 * (1 - 0.91 * i / 3)))
                for i in range(4)
            ]
            + [0],
        ),
    ),
)
def test_nondefault_scheduler_values_match_scalar_equations(node, controls, expected) -> None:
    actual = node.execute(steps=4, **controls)["SIGMAS"]
    torch.testing.assert_close(actual, torch.tensor(expected), rtol=1e-6, atol=1e-7)
