from dinkster_api.v1 import inference_nodes
from dinkster_api.v1 import register_inference_types as register_types

from .native_memory import consumers
from .qwen3 import LoadQwen3
from .text_generation import TextGenerate

NODES = (LoadQwen3, TextGenerate)

__all__ = ["NODES", "consumers", "register_types"]

inference_nodes(NODES)
