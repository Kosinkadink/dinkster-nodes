"""Branch-local dense schedules with an independent sparse selection."""

from __future__ import annotations

import importlib
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    ComboOption,
    ComboWidget,
    Formula,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    StringWidget,
    initialize_inference_process,
)
from dinkster_pack_helpers.declaration_types import COMBO, FLOAT, INT, MODEL, STRING

from .sparse_attention import (
    apply_block_sparse_attention,
    attention_block,
    install_override,
    parse_block_list,
    remove_sparse_attention,
)

_DENSE = {
    "auto_exact": "Auto Exact",
    "builtin_fa2_bf16": "Flash Attention 2",
    "builtin_tma_bf16": "TMA BF16",
    "cudnn_bf16": "cuDNN BF16",
    "ck_int8": "CK INT8",
    "sage_int8_fp8": "SageAttention2++",
    "sage2_fp8": "Sage2 FP8 (legacy)",
    "sage3_nvfp4": "SageAttention3 NVFP4",
}


def _blocks(text: str) -> list[int]:
    if not text.strip():
        return []
    if any(
        not re.fullmatch(r"\s*[0-9]{1,4}(?:\s*-\s*[0-9]{1,4})?\s*", part)
        for part in text.split(",")
    ):
        raise ValueError("Enter zero-based block numbers or ranges, e.g. 0,5-8.")
    return sorted(parse_block_list(text))


def _interval(start: float, end: float) -> dict[str, int]:
    if not 0 <= start < end <= 100 or round(start * 10) >= round(end * 10):
        raise ValueError("Expected an increasing percentage range between 0 and 100.")
    return {"start": round(start * 10), "end": round(end * 10)}


def _python_attention(model: Any, plan: dict[str, Any], sparse: str) -> Any:
    initialize_inference_process()
    module = importlib.import_module("dinkster_inference.ldm.modules.attention")
    functions: dict[str, Any] = {}
    for name in {plan["dense"], *(row["method"] for row in plan["intervals"])}:
        python_name = {"auto_exact": "pytorch", "ck_int8": "comfy_kitchen_int8"}.get(name)
        function = module.get_attention_function(python_name, None) if python_name else None
        if function is None:
            if plan["require"]:
                raise ValueError(f"Python cannot guarantee {_DENSE[name]} on this model.")
            logging.warning("Python cannot run %s; using PyTorch attention.", _DENSE[name])
            function = module.get_attention_function("pytorch")
        functions[name] = function

    double_blocks = len(getattr(model.get_model_object("diffusion_model"), "double_blocks", ()))

    def dense(*args: Any, **kwargs: Any) -> Any:
        method = plan["dense"]
        if plan["intervals"]:
            options: Mapping[str, Any] = kwargs.get("transformer_options") or {}
            sigmas, current = options.get("sample_sigmas"), options.get("sigmas")
            if sigmas is not None and current is not None and len(sigmas) > 1:
                step = int((sigmas[:-1] >= current[0]).sum()) - 1
                progress = max(0, step) * 1000 // (len(sigmas) - 1)
                block = attention_block(options, double_blocks)
                for row in plan["intervals"]:
                    if row["start"] <= progress < row["end"] and (
                        not row["blocks"] or block in row["blocks"]
                    ):
                        method = row["method"]
            elif plan["require"]:
                raise ValueError("Scheduled Python attention needs the sampler step.")
        return functions[method](*args, **kwargs)

    result = model.clone()
    options = result.model_options["transformer_options"]
    inherited = getattr(options.get("optimized_attention_override"), "sparse_patch", None)
    result.set_model_optimized_attention(dense)
    if sparse == "inherit":
        if inherited is not None:
            install_override(inherited, options)
        return result
    if sparse in ("disabled", "spark_sparse"):
        remove_sparse_attention(result)
    if sparse == "disabled":
        return result
    if sparse == "spark_sparse" or plan["require"]:
        if plan["require"]:
            raise ValueError("Python cannot guarantee sparse attention for every eligible call.")
        logging.warning("Python does not provide Spark; using the scheduled dense method.")
        return result
    settings = plan["sparse"]
    return apply_block_sparse_attention(
        result,
        tau=settings.get("tau_milli", 1300) / 1000,
        topk_ratio=settings.get("topk_permille", 0) / 1000,
        vsa=sparse == "vsa",
        start_percent=settings["start"] / 1000,
        end_percent=settings["end"] / 1000,
        min_tokens=settings["min_tokens"],
        dense_blocks=set(settings["dense_blocks"]),
        sink_conditioning="exact_kv_and_rows",
        extra_tokens=0,
        verbose=False,
    )


class ModelAttention(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        hybrid = Formula("schedule == 'hybrid'")
        active = Formula("sparse != 'inherit' and sparse != 'disabled'")
        percent = NumberWidget(min=0, max=100, step=0.1)
        return NodeSchema(
            node_type="dinkster.models.model_attention",
            editor_role="execution.approximation",
            display_name="Model Attention",
            category="model",
            description="Choose attention by step and block. Eligible sparse calls run first.",
            body=(
                Input("model", MODEL),
                Input(
                    "schedule",
                    COMBO,
                    default="simple",
                    widget=ComboWidget(
                        (
                            ComboOption("simple", "Simple"),
                            ComboOption("hybrid", "Hybrid"),
                            ComboOption("custom", "Custom"),
                        )
                    ),
                ),
                Input(
                    "method",
                    COMBO,
                    default="auto_exact",
                    widget=ComboWidget(
                        tuple(ComboOption(key, name) for key, name in _DENSE.items())
                    ),
                    tooltip="Hybrid: middle steps. Custom: steps and blocks without a match.",
                ),
                Input(
                    "exact_start",
                    FLOAT,
                    label="Exact start (%)",
                    default=10.0,
                    widget=percent,
                    visible=hybrid,
                ),
                Input(
                    "exact_end",
                    FLOAT,
                    label="Exact end (%)",
                    default=10.0,
                    widget=percent,
                    visible=hybrid,
                ),
                Input(
                    "intervals",
                    STRING,
                    default="10-90 sage_int8_fp8\n20-80 auto_exact 0,5-8",
                    widget=StringWidget(multiline=True),
                    visible=Formula("schedule == 'custom'"),
                    tooltip="One row: start-end (%) method [blocks]. Ends are exclusive. "
                    "Later rows win. Methods: " + ", ".join(_DENSE),
                ),
                Input(
                    "policy",
                    COMBO,
                    default="prefer",
                    widget=ComboWidget(
                        (ComboOption("prefer", "Prefer"), ComboOption("require", "Require"))
                    ),
                    tooltip="Prefer reports fallbacks. Require stops if unavailable.",
                ),
                Input(
                    "sparse",
                    COMBO,
                    default="inherit",
                    widget=ComboWidget(
                        (
                            ComboOption("inherit", "Inherit"),
                            ComboOption("disabled", "Disabled"),
                            ComboOption("sol_sparse", "SOL-Attn"),
                            ComboOption("spark_sparse", "Spark (Rust)"),
                            ComboOption("sla", "SLA (Python)"),
                            ComboOption("vsa", "VSA (Python H3)"),
                        )
                    ),
                ),
                Input(
                    "tau",
                    FLOAT,
                    label="Threshold",
                    default=1.3,
                    widget=NumberWidget(min=0.001, max=65, step=0.01),
                    visible=Formula("sparse == 'sol_sparse'"),
                ),
                Input(
                    "keep_percent",
                    FLOAT,
                    default=10.0,
                    widget=NumberWidget(min=0.1, max=100, step=0.1),
                    visible=Formula(
                        "sparse == 'sla' or sparse == 'vsa' or sparse == 'spark_sparse'"
                    ),
                ),
                Input(
                    "sparse_start",
                    FLOAT,
                    label="Sparse start (%)",
                    default=20.0,
                    widget=percent,
                    visible=active,
                ),
                Input(
                    "sparse_end",
                    FLOAT,
                    label="Sparse end (%)",
                    default=80.0,
                    widget=percent,
                    visible=active,
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    visible=active,
                    rows=(
                        Input(
                            "dense_blocks",
                            STRING,
                            default="",
                            widget=StringWidget(multiline=False),
                            tooltip="Keep these blocks dense, e.g. 0,5-8.",
                        ),
                        Input(
                            "min_tokens",
                            INT,
                            default=12288,
                            widget=NumberWidget(min=0, max=1048576, step=512),
                        ),
                    ),
                ),
                Output("MODEL", MODEL),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        schedule: str = "simple",
        method: str = "auto_exact",
        exact_start: float = 10,
        exact_end: float = 10,
        intervals: str = "",
        policy: str = "prefer",
        sparse: str = "inherit",
        tau: float = 1.3,
        keep_percent: float = 10,
        sparse_start: float = 20,
        sparse_end: float = 80,
        dense_blocks: str = "",
        min_tokens: int = 12288,
    ) -> Mapping[str, object]:
        rows: list[dict[str, Any]] = []
        if schedule == "hybrid":
            rows.append(dict(_interval(exact_start, 100 - exact_end), method=method, blocks=[]))
            method = "auto_exact"
        elif schedule == "custom":
            for line in intervals.strip().splitlines():
                parts = line.split(maxsplit=2)
                if len(parts) < 2 or parts[1] not in _DENSE or parts[0].count("-") != 1:
                    raise ValueError(f"Expected start-end method [blocks], got {line!r}.")
                start, end = parts[0].split("-")
                rows.append(
                    dict(
                        _interval(float(start), float(end)),
                        method=parts[1],
                        blocks=_blocks(parts[2]) if len(parts) == 3 else [],
                    )
                )
            if not rows:
                raise ValueError("Custom attention needs at least one interval.")
        plan: dict[str, Any] = dict(dense=method, intervals=rows, require=policy == "require")
        native = hasattr(model, "attention_schedule")
        if native and sparse in ("sla", "vsa"):
            if plan["require"]:
                raise ValueError(f"{sparse.upper()} needs the Python backend.")
            logging.warning("Rust does not provide %s; using scheduled dense attention.", sparse)
            sparse = "disabled"
        if sparse == "inherit" and native and model.attention_schedule:
            plan["sparse"] = json.loads(model.attention_schedule).get("sparse")
        elif sparse not in ("inherit", "disabled"):
            settings = dict(
                _interval(sparse_start, sparse_end),
                method=sparse,
                min_tokens=min_tokens,
                dense_blocks=_blocks(dense_blocks),
            )
            if sparse == "sol_sparse":
                settings["tau_milli"] = round(tau * 1000)
            else:
                settings["topk_permille"] = round(keep_percent * 10)
            plan["sparse"] = settings
        result = (
            replace(model, attention_schedule=json.dumps(plan))
            if native
            else _python_attention(model, plan, sparse)
        )
        return cls.outputs(MODEL=result)
