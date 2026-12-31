"""Shared placement policy for native model handles."""

import os
from typing import Any


def device_hints_enabled() -> bool:
    return os.environ.get("DINKSTER_DEVICE_HINTS") != "off"


def apply_native_preferences(
    model: Any,
    *,
    max_gpus: int | None = None,
    attention: str | None = None,
    strategy: str | None = None,
) -> Any:
    if not device_hints_enabled():
        return model
    return model.with_execution_preferences(
        max_gpus=max_gpus, attention=attention, strategy=strategy
    )
