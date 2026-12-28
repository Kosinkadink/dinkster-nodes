"""Python diffusion weight placement requested by execution settings."""

from __future__ import annotations

import importlib
import logging
from typing import Any

from dinkster_api.v1 import initialize_inference_process


class _PlacementUnavailable(ValueError):
    """A placement capability is absent, so a plain preference may fall back."""


def apply_weights(model: Any, strategy: str, *, max_gpus: int | None) -> Any:
    request = strategy
    exact = None
    if request.startswith("exact:"):
        _, count, request = request.split(":", 2)
        exact = int(count)
    required = request.startswith("require:")
    request = request.removeprefix("require:")
    if "dinkster_sequence" in getattr(model, "model_options", {}):
        raise ValueError("Python weight placement cannot combine with sequence execution.")
    shares = None
    if request.startswith("weights:"):
        parts = request.removeprefix("weights:").split(",")
        if not all(part.isascii() and part.isdecimal() and int(part) > 0 for part in parts):
            raise ValueError("Weight placement needs positive integer GPU shares.")
        shares = tuple(int(part) for part in parts)
    elif request != "weights":
        raise ValueError(f"Not a weight placement request: {strategy}")

    initialize_inference_process()
    try:
        try:
            placement = importlib.import_module("dinkster_inference.block_placement")
        except ModuleNotFoundError as error:
            if error.name != "dinkster_inference.block_placement":
                raise
            raise _PlacementUnavailable(
                "The installed Python inference library does not support weight placement."
            ) from error
        wrappers = importlib.import_module("dinkster_inference.patcher_extension").WrappersMP
        if model.get_wrappers(wrappers.PREPARE_SAMPLING, "block_placement"):
            raise ValueError("Python weight placement is already configured on this model.")
        if not getattr(model, "cached_patcher_init", None):
            raise _PlacementUnavailable("This loader cannot recreate weights for placement.")
        if not model.is_dynamic():
            raise _PlacementUnavailable("Weight placement requires a dynamic model patcher.")
        management = importlib.import_module("dinkster_inference.model_management")
        devices = management.get_all_torch_devices(exclude_current=False)
        if any(device.type == "cpu" for device in devices) or model.load_device not in devices:
            raise _PlacementUnavailable("Weight placement requires available GPU devices.")
        limit = exact if exact is not None else max_gpus
        if exact is not None and len(devices) < exact:
            raise ValueError(
                f"Weight placement requested exactly {exact} GPUs; "
                f"only {len(devices)} are available."
            )
        limit = len(devices) if limit is None else min(limit, len(devices))
        if limit < 2:
            raise _PlacementUnavailable("Weight placement requires at least two GPU devices.")
        if shares is not None and len(shares) != limit:
            raise ValueError(f"Weight placement needs {limit} GPU shares, not {len(shares)}.")
        multigpu = importlib.import_module("dinkster_inference.multigpu")
        routed = multigpu.create_multigpu_deepclones(model, limit, reuse_loaded=True)
        copies = routed.get_additional_models_with_key("multigpu")
        actual = [routed.load_device, *(copy.load_device for copy in copies)]
        if len(set(actual)) != len(actual):
            raise ValueError("Weight placement received duplicate GPU replicas.")
        if (
            len(actual) != limit
            or any(device not in devices for device in actual)
            or any(not copy.is_multigpu_base_clone for copy in copies)
        ):
            raise ValueError(f"Weight placement expected {limit} GPU replicas; prepared {actual}.")
        try:
            routed, _ = placement.place_blocks(routed, shares=shares)
        except placement.PlacementRefused as error:
            # No room limit is supplied here. With validated shares, construction
            # refuses unsupported model capabilities; sampling admission stays strict.
            raise _PlacementUnavailable(str(error)) from error
        return routed
    except _PlacementUnavailable as error:
        if required or exact is not None:
            raise
        logging.warning(
            "Python weight placement unavailable (%s); keeping existing execution.", error
        )
        return model
