"""Native ComfyUI sigma scheduler nodes."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import SIGMAS as _SIGMAS
from dinkster_pack_helpers.declarations import integer_input as _integer

_CATEGORY = "model/sampling/schedulers"


class Flux2Scheduler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.flux.flux2_scheduler",
            category=_CATEGORY,
            body=(
                _integer("steps", 20, 1, 4096),
                Input("width", _INT, default=1024, widget=NumberWidget(min=16, max=16384, step=1)),
                Input("height", _INT, default=1024, widget=NumberWidget(min=16, max=16384, step=1)),
                Output("SIGMAS", _SIGMAS),
            ),
            display_name="Flux 2 Scheduler",
        )
        return with_identity_replacement(schema, "Flux2Scheduler")

    @classmethod
    def execute(cls, *, steps: int, width: int, height: int) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        sequence_length = round(width * height / (16 * 16))
        long_schedule = 0.00016927 * sequence_length + 0.45666666
        if sequence_length > 4300:
            mu = long_schedule
        else:
            short_schedule = 8.73809524e-05 * sequence_length + 1.89833333
            slope = (long_schedule - short_schedule) / 190.0
            mu = slope * steps + (long_schedule - 200.0 * slope)
        timesteps = torch.linspace(1, 0, steps + 1)
        exponential = math.exp(float(mu))
        return cls.outputs(SIGMAS=exponential / (exponential + (1 / timesteps - 1) ** 1.0))
