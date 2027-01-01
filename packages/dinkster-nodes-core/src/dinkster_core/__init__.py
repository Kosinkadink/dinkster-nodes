from dinkster_api.v1 import InvocationView, ReservationRequest, TypeRegistry
from dinkster_pack_helpers.native_memory import plan_reservations as native_memory_reservations

from . import conditioning, latent, models, sampling
from .conditioning.types import register_types as register_conditioning_types
from .latent.types import register_types as register_latent_types
from .latent.vae import plan_reservations as vae_reservations
from .models.types import register_types as register_models_types
from .sampling.types import register_types as register_sampling_types

NODES = (
    *models.NODES,
    *conditioning.NODES,
    *latent.NODES,
    *sampling.NODES,
)


def register_types(registry: TypeRegistry) -> None:
    register_models_types(registry)
    register_conditioning_types(registry)
    register_latent_types(registry)
    register_sampling_types(registry)


def plan_reservations(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    return native_memory_reservations(invocation) or vae_reservations(invocation)
