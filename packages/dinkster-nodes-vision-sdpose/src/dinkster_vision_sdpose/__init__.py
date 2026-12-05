"""ComfyUI-origin nodes with independent first-party identities."""

from dinkster_api.v1 import (
    MODEL_TYPE,
    VAE_TYPE,
    TypeRegistry,
    comfy_resident_meta,
    default_pool,
    inference_nodes,
    register_media_types,
    register_region_type,
    register_resident_type,
)
from dinkster_pack_helpers.pose import register_pose_type

from .sdpose import SDPoseFaceBBoxes
from .sdpose_extract import SDPoseKeypointExtractor

NODES = (
    SDPoseFaceBBoxes,
    SDPoseKeypointExtractor,
)


def register_types(registry: TypeRegistry) -> None:
    register_media_types(registry)
    register_region_type(registry)
    for type_id in (MODEL_TYPE, VAE_TYPE):
        if type_id not in registry:
            register_resident_type(
                registry, type_id, table=default_pool(), meta=comfy_resident_meta
            )
    register_pose_type(registry)


inference_nodes(NODES)
