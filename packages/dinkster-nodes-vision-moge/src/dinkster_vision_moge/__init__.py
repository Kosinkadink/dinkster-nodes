"""ComfyUI-origin nodes with independent first-party identities."""

from dinkster_api.v1 import (
    ASSET_TYPE,
    GEOMETRY_TYPE,
    MOGE_MODEL_TYPE,
    TypeRegistry,
    comfy_resident_meta,
    default_pool,
    inference_nodes,
    register_asset_type,
    register_media_types,
    register_mesh_type,
    register_resident_type,
    register_vision_packet_types,
    resolver_from_env,
)

from .loader import LoadMoGeModel
from .moge import MoGeGeometryToFOV
from .moge_inference import MoGeInference
from .moge_panorama import MoGePanoramaInference

NODES = (
    LoadMoGeModel,
    MoGeGeometryToFOV,
    MoGeInference,
    MoGePanoramaInference,
)


def register_types(registry: TypeRegistry) -> None:
    if ASSET_TYPE not in registry:
        register_asset_type(registry, resolver_from_env())
    register_media_types(registry)
    register_mesh_type(registry)
    if MOGE_MODEL_TYPE not in registry:
        register_resident_type(
            registry, MOGE_MODEL_TYPE, table=default_pool(), meta=comfy_resident_meta
        )
    register_vision_packet_types(registry, type_ids=(GEOMETRY_TYPE,))


inference_nodes(NODES)
