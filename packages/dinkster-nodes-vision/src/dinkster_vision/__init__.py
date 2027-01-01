from dinkster_api.v1 import TypeRegistry

from . import (
    background_removal,
    depth_anything_3,
    marigold,
    mediapipe,
    moge,
    rtdetr,
    sam3,
    sam3d_body,
    sdpose,
)

NODES = (
    *background_removal.NODES,
    *depth_anything_3.NODES,
    *marigold.NODES,
    *mediapipe.NODES,
    *moge.NODES,
    *rtdetr.NODES,
    *sam3.NODES,
    *sam3d_body.NODES,
    *sdpose.NODES,
)


def register_types(registry: TypeRegistry) -> None:
    background_removal.register_types(registry)
    depth_anything_3.register_types(registry)
    marigold.register_types(registry)
    mediapipe.register_types(registry)
    moge.register_types(registry)
    rtdetr.register_types(registry)
    sam3.register_types(registry)
    sam3d_body.register_types(registry)
    sdpose.register_types(registry)
