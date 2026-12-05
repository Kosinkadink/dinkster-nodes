"""First-party NVIDIA RTX video nodes with lazy runtime dependencies."""

from dinkster_api.v1 import TypeRegistry, inference_nodes, register_media_types

from .nodes import RTXTrueHDR, RTXVideoFrameGeneration, RTXVideoSuperResolution

NODES = (RTXVideoSuperResolution, RTXTrueHDR, RTXVideoFrameGeneration)


def register_types(registry: TypeRegistry) -> None:
    register_media_types(registry)


inference_nodes(NODES)
