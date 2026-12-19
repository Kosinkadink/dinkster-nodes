"""Native ComfyUI sigma schedule transformation nodes."""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    BooleanWidget,
    ComboOption,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementRule,
    StringWidget,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import SIGMAS as _SIGMAS
from dinkster_pack_helpers.declaration_types import STRING as _STRING

_CATEGORY = "model/sampling/sigmas"


class SplitSigmas(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.split_sigmas",
                category=_CATEGORY,
                body=(
                    Input("sigmas", _SIGMAS),
                    Input("step", _INT, default=0, widget=NumberWidget(min=0, max=10_000)),
                    Output("high_sigmas", _SIGMAS),
                    Output("low_sigmas", _SIGMAS),
                ),
                display_name="Split Sigmas",
            ),
            "SplitSigmas",
        )

    @classmethod
    def execute(cls, *, sigmas: object, step: int) -> Mapping[str, object]:
        materialized: Any = materialize_latent(sigmas)
        return cls.outputs(high_sigmas=materialized[: step + 1], low_sigmas=materialized[step:])


class SplitSigmasDenoise(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.split_sigmas_denoise",
                category=_CATEGORY,
                body=(
                    Input("sigmas", _SIGMAS),
                    Input(
                        "denoise",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    ),
                    Output("high_sigmas", _SIGMAS),
                    Output("low_sigmas", _SIGMAS),
                ),
                display_name="Split Sigmas Denoise",
            ),
            "SplitSigmasDenoise",
        )

    @classmethod
    def execute(cls, *, sigmas: object, denoise: float) -> Mapping[str, object]:
        materialized: Any = materialize_latent(sigmas)
        total_steps = round(max(materialized.shape[-1] - 1, 0) * denoise)
        return cls.outputs(
            high_sigmas=materialized[:-total_steps], low_sigmas=materialized[-(total_steps + 1) :]
        )


class FlipSigmas(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.flip_sigmas",
                category=_CATEGORY,
                body=(
                    Input("sigmas", _SIGMAS),
                    Output("sigmas", _SIGMAS),
                ),
                display_name="Flip Sigmas",
            ),
            "FlipSigmas",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "FlipSigmasAdjusted",
                    source_body=(
                        Input("sigmas", _SIGMAS),
                        Input("divide_by_last_sigma", _BOOLEAN, default=False),
                        Input("divide_by", _FLOAT, default=1.0),
                        Input("offset_by", _INT, default=1),
                        Output("SIGMAS", _SIGMAS),
                        Output("sigmas_string", _STRING),
                    ),
                    migration=ReplacementMigration(
                        ("sigmas", "divide_by_last_sigma", "divide_by", "offset_by")
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"sigmas": MappingSource.copy("sigmas")},
                            outputs={"sigmas": "SIGMAS"},
                            warning=(
                                "Sigma offsets and division adjustments are not preserved. "
                                "The sigmas_string text output is not preserved."
                            ),
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, sigmas: object) -> Mapping[str, object]:
        materialized: Any = materialize_latent(sigmas)
        if len(materialized) == 0:
            return cls.outputs(sigmas=materialized)
        result: Any = materialized.flip(0)
        if result[0] == 0:
            result[0] = 0.0001
        return cls.outputs(sigmas=result)


class SetFirstSigma(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.set_first_sigma",
                category=_CATEGORY,
                body=(
                    Input("sigmas", _SIGMAS),
                    Input(
                        "sigma",
                        _FLOAT,
                        default=136.0,
                        widget=NumberWidget(min=0.0, max=20_000.0, step=0.001),
                    ),
                    Output("sigmas", _SIGMAS),
                ),
                display_name="Set First Sigma",
            ),
            "SetFirstSigma",
        )

    @classmethod
    def execute(cls, *, sigmas: object, sigma: float) -> Mapping[str, object]:
        result = materialize_latent(sigmas).clone()
        result[0] = sigma
        return cls.outputs(sigmas=result)


class ExtendIntermediateSigmas(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.extend_intermediate_sigmas",
                category=_CATEGORY,
                search_terms=("interpolate sigmas",),
                body=(
                    Input("sigmas", _SIGMAS),
                    Input("steps", _INT, default=2, widget=NumberWidget(min=1, max=100)),
                    Input(
                        "start_at_sigma",
                        _FLOAT,
                        default=-1.0,
                        widget=NumberWidget(min=-1.0, max=20_000.0, step=0.01),
                    ),
                    Input(
                        "end_at_sigma",
                        _FLOAT,
                        default=12.0,
                        widget=NumberWidget(min=0.0, max=20_000.0, step=0.01),
                    ),
                    Input(
                        "spacing",
                        _COMBO,
                        widget=ComboWidget(
                            tuple(ComboOption(option) for option in ("linear", "cosine", "sine"))
                        ),
                    ),
                    Output("sigmas", _SIGMAS),
                ),
                display_name="Extend Intermediate Sigmas",
            ),
            "ExtendIntermediateSigmas",
        )

    @classmethod
    def execute(
        cls,
        *,
        sigmas: object,
        steps: int,
        start_at_sigma: float,
        end_at_sigma: float,
        spacing: str,
    ) -> Mapping[str, object]:
        materialized: Any = materialize_latent(sigmas)
        torch: Any = importlib.import_module("torch")
        if start_at_sigma < 0:
            start_at_sigma = float("inf")
        positions: Any = torch.linspace(0, 1, steps + 1, device=materialized.device)[1:-1]
        if spacing == "linear":
            spacing_values: Any = positions
        elif spacing == "cosine":
            spacing_values = torch.sin(positions * math.pi / 2)
        elif spacing == "sine":
            spacing_values = 1 - torch.cos(positions * math.pi / 2)
        else:
            raise KeyError(spacing)
        extended: list[Any] = []
        for index in range(len(materialized) - 1):
            current, following = materialized[index], materialized[index + 1]
            extended.append(current)
            if end_at_sigma <= current <= start_at_sigma:
                extended.extend((spacing_values * (following - current) + current).tolist())
        if len(materialized) > 0:
            extended.append(materialized[-1])
        return cls.outputs(sigmas=torch.FloatTensor(extended))


class SamplingPercentToSigma(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.sampling_percent_to_sigma",
                category=_CATEGORY,
                body=(
                    Input("model", _MODEL),
                    Input(
                        "sampling_percent",
                        _FLOAT,
                        default=0.0,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    ),
                    Input(
                        "return_actual_sigma",
                        _BOOLEAN,
                        default=False,
                        tooltip=(
                            "Return the actual sigma value instead of the value used for interval "
                            "checks.\n"
                            "This only affects results at 0.0 and 1.0."
                        ),
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    Output("sigma_value", _FLOAT),
                ),
                display_name="Sampling Percent to Sigma",
            ),
            "SamplingPercentToSigma",
        )

    @classmethod
    def execute(
        cls, *, model: Any, sampling_percent: float, return_actual_sigma: bool
    ) -> Mapping[str, object]:
        sampling = model.get_model_object("model_sampling")
        sigma = sampling.percent_to_sigma(sampling_percent)
        if return_actual_sigma:
            if sampling_percent == 0.0:
                sigma = sampling.sigma_max.item()
            elif sampling_percent == 1.0:
                sigma = sampling.sigma_min.item()
        return cls.outputs(sigma_value=sigma)


class ManualSigmas(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.manual_sigmas",
                category=_CATEGORY,
                search_terms=("custom noise schedule", "define sigmas"),
                body=(
                    Input(
                        "sigmas", _STRING, default="1, 0.5", widget=StringWidget(multiline=False)
                    ),
                    Output("sigmas", _SIGMAS),
                ),
                display_name="Manual Sigmas",
            ),
            "ManualSigmas",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "CustomSigmas",
                    migration=ReplacementMigration(("sigmas_string", "interpolate_to_steps")),
                    source_body=(
                        Input(
                            "sigmas_string",
                            _STRING,
                            default=(
                                "14.615, 6.475, 3.861, 2.697, 1.886, 1.396, "
                                "0.963, 0.652, 0.399, 0.152, 0.029"
                            ),
                            widget=StringWidget(multiline=True),
                        ),
                        Input("interpolate_to_steps", _INT, default=10),
                        Output("SIGMAS", _SIGMAS),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            nodes={
                                "reverse": ReplacementNode("dinkster.sampling.flip_sigmas"),
                                "zero": ReplacementNode("dinkster.sampling.set_first_sigma"),
                                "restore": ReplacementNode("dinkster.sampling.flip_sigmas"),
                            },
                            inputs={
                                "sigmas": MappingSource.copy("sigmas_string"),
                                "zero:sigma": MappingSource.constant(0),
                            },
                            links=(
                                ReplacementLink("sigmas", "reverse:sigmas"),
                                ReplacementLink("reverse:sigmas", "zero:sigmas"),
                                ReplacementLink("zero:sigmas", "restore:sigmas"),
                            ),
                            outputs={"restore:sigmas": "SIGMAS"},
                            warning=(
                                "The sigma list is not resampled to a step count. "
                                "A leading zero becomes 0.0001. A single value becomes 0.0001 "
                                "instead of zero."
                            ),
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, sigmas: str) -> Mapping[str, object]:
        torch: Any = importlib.import_module("torch")
        return cls.outputs(
            sigmas=torch.FloatTensor(
                [float(value) for value in re.findall(r"[-+]?(?:\d*\.*\d+)", sigmas)]
            )
        )
