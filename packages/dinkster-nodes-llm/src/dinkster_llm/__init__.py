from dinkster_api.v1 import (
    TypeRegistry,
    inference_nodes,
    register_inference_types,
    register_region_type,
)

from .text_generation import TextGenerate
from .wevisone import WeVisOneDetect

NODES = (TextGenerate, WeVisOneDetect)

__all__ = ["NODES", "register_types"]


def register_types(registry: TypeRegistry) -> None:
    register_inference_types(registry)
    register_region_type(registry)


inference_nodes(NODES)
