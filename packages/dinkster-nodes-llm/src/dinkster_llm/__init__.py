from dinkster_api.v1 import (
    MOUNT_TYPE,
    TypeRegistry,
    comfy_resident_meta,
    default_pool,
    inference_nodes,
    register_inference_types,
    register_mount_type,
    register_region_type,
    register_resident_type,
)
from dinkster_pack_helpers.native_memory import consumers as consumers

from .model_state import MODEL_STATE_TYPE, OpenModelState, SaveModelState
from .qwen3 import LoadQwen3
from .text_generation import TextGenerate, TextGenerateV2
from .wevisone import WeVisOneDetect

NATIVE_ONLY = (LoadQwen3,)
NODES = (TextGenerate, TextGenerateV2, WeVisOneDetect, OpenModelState, SaveModelState)

__all__ = ["NODES", "register_types"]


def register_types(registry: TypeRegistry) -> None:
    if MOUNT_TYPE not in registry:
        register_mount_type(registry)
    register_inference_types(registry)
    register_region_type(registry)
    if MODEL_STATE_TYPE not in registry:
        register_resident_type(
            registry,
            MODEL_STATE_TYPE,
            table=default_pool(),
            meta=comfy_resident_meta,
        )


inference_nodes(NODES + NATIVE_ONLY)
