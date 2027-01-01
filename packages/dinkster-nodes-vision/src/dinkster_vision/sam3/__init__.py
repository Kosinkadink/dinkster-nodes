"""ComfyUI-origin nodes with independent first-party identities."""

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    MODEL_TYPE,
    TypeRegistry,
    comfy_resident_meta,
    default_pool,
    inference_nodes,
    register_media_types,
    register_region_type,
    register_resident_type,
)
from dinkster_inference_wire.conditioning_wire import register_conditioning_type

from .sam3 import SAM3_VideoTrack
from .sam3_detection import SAM3_Detect

NODES = (
    SAM3_Detect,
    SAM3_VideoTrack,
)


def register_types(registry: TypeRegistry) -> None:
    register_media_types(registry)
    register_region_type(registry)
    if CONDITIONING_TYPE not in registry:
        register_conditioning_type(registry, resident_table=default_pool())
    if MODEL_TYPE not in registry:
        register_resident_type(registry, MODEL_TYPE, table=default_pool(), meta=comfy_resident_meta)


inference_nodes(NODES)
