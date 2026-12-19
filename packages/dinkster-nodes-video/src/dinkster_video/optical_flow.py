"""Load RAFT-large optical-flow models from granted model assets."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    ASSET_TYPE,
    OPTICAL_FLOW_TYPE,
    AssetRef,
    AssetWidget,
    Input,
    LocalAssetRef,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    initialize_inference_process,
    with_identity_replacement,
)


class OpticalFlowLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.video.optical_flow_loader",
            display_name="Load Optical Flow Model",
            category="model/loaders",
            body=(
                Input(
                    "model_name",
                    TypeExpr.concrete(ASSET_TYPE),
                    label="model",
                    widget=AssetWidget(
                        accept=("application/octet-stream",), kind="model/optical-flow"
                    ),
                    tooltip=(
                        "Optical flow model to load. Today only torchvision's "
                        "RAFT-large state dict is supported."
                    ),
                ),
                Output("OPTICAL_FLOW", TypeExpr.concrete(OPTICAL_FLOW_TYPE)),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "OpticalFlowLoader")

    @classmethod
    def execute(cls, *, model_name: object) -> Mapping[str, object]:
        if not isinstance(model_name, (AssetRef, LocalAssetRef)):
            raise TypeError("model_name must be an AssetRef or LocalAssetRef")
        path = str(model_name.local_path())
        initialize_inference_process()
        utils = importlib.import_module("dinkster_inference.utils")
        state_dict = utils.load_torch_file(path, safe_load=True)
        if not all(
            any(key.startswith(prefix) for key in state_dict)
            for prefix in ("feature_encoder.", "context_encoder.", "update_block.")
        ):
            raise ValueError(
                "Unrecognized optical flow model format: expected a torchvision "
                "RAFT-large state dict with 'feature_encoder.', 'context_encoder.' "
                "and 'update_block.' prefixes."
            )
        torch = importlib.import_module("torch")
        optical_flow = importlib.import_module("dinkster_inference.ldm.raft.model")
        management = importlib.import_module("dinkster_inference.model_management")
        ops = importlib.import_module("dinkster_inference.ops")
        storage = importlib.import_module("dinkster_inference.storage")
        patcher = importlib.import_module("dinkster_inference.model_patcher")
        load_device = management.get_torch_device()
        offload_device = management.unet_offload_device()
        dtype = torch.float16 if management.should_use_fp16(load_device) else torch.float32
        model = optical_flow.RAFT(device=offload_device, dtype=dtype, operations=ops.manual_cast)
        model.load_state_dict(state_dict)
        model.eval()
        loaded = patcher.CoreModelPatcher(
            model,
            load_device=load_device,
            offload_device=offload_device,
            fast_disk=storage.state_dict_fast_disk(state_dict),
        )
        return cls.outputs(OPTICAL_FLOW=loaded)


class RaftOpticalFlow:
    """Execution-scoped RAFT state and pixel-coordinate flow resizing."""

    def __init__(self, model: Any) -> None:
        prefetch = importlib.import_module("dinkster_inference.model_prefetch")
        prefetch.cleanup_prefetch_queues()
        self.model = model
        self.state: dict[str, Any] = {}

    def _preprocess(self, image: Any, size: tuple[int, int]) -> Any:
        functional = importlib.import_module("torch.nn.functional")
        if image.shape[-2:] != size:
            image = functional.interpolate(
                image[None], size=size, mode="bilinear", align_corners=False
            )[0]
        return (image[None] * 2 - 1).to(self.model.dtype)

    def __call__(self, from_image: Any, to_image: Any) -> Any:
        functional = importlib.import_module("torch.nn.functional")
        _, height, width = from_image.shape
        size = (max(128, height // 8 * 8), max(128, width // 8 * 8))
        flow = self.model(
            self._preprocess(from_image, size), self._preprocess(to_image, size), self.state
        )[0]
        if size != (height, width):
            flow = functional.interpolate(
                flow[None], size=(height, width), mode="bilinear", align_corners=False
            )[0]
            flow[0] *= width / size[1]
            flow[1] *= height / size[0]
        return flow
