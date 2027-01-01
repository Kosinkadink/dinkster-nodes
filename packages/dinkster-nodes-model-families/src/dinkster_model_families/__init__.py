from dinkster_api.v1 import InvocationView, ReservationRequest, TypeRegistry

from . import (
    audio_models,
    cosmos,
    flux,
    hidream,
    hunyuan,
    llm,
    ltx,
    minimax,
    misc_models,
    models_3d,
    qwen,
    sd,
    seedvr,
    void,
    wan,
)
from .llm.qwen3 import plan_reservations as qwen3_reservations
from .minimax.native import plan_reservations as native_reservations

NATIVE_ONLY = (*llm.NATIVE_ONLY, *minimax.NATIVE_ONLY)
NODES = (
    *models_3d.NODES,
    *audio_models.NODES,
    *cosmos.NODES,
    *flux.NODES,
    *hidream.NODES,
    *hunyuan.NODES,
    *llm.NODES,
    *ltx.NODES,
    *minimax.NODES,
    *misc_models.NODES,
    *qwen.NODES,
    *sd.NODES,
    *seedvr.NODES,
    *void.NODES,
    *wan.NODES,
)


def register_types(registry: TypeRegistry) -> None:
    models_3d.register_types(registry)
    audio_models.register_types(registry)
    cosmos.register_types(registry)
    flux.register_types(registry)
    hidream.register_types(registry)
    hunyuan.register_types(registry)
    llm.register_types(registry)
    ltx.register_types(registry)
    minimax.register_types(registry)
    misc_models.register_types(registry)
    qwen.register_types(registry)
    sd.register_types(registry)
    seedvr.register_types(registry)
    void.register_types(registry)
    wan.register_types(registry)


def plan_reservations(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    return qwen3_reservations(invocation) or native_reservations(invocation)
