from dinkster_api.v1 import inference_nodes
from dinkster_api.v1 import register_inference_types as register_types
from dinkster_pack_helpers.native_runtime import offer_route

from .cache import FluxKVCache
from .flux_conditioning import (
    CLIPTextEncodeFlux,
    FluxDisableGuidance,
    FluxGuidance,
    FluxKontextMultiReferenceLatentMethod,
)
from .flux_image_layout import Flux3LayoutPrompt, FluxKontextImageScale
from .image_control_patches import USOStyleReference
from .latent_model_specific import EmptyFlux2LatentImage
from .sigma_schedulers import Flux2Scheduler
from .ultratex import UltraTexConditioning

NODES = (
    FluxKVCache,
    CLIPTextEncodeFlux,
    FluxGuidance,
    FluxDisableGuidance,
    FluxKontextMultiReferenceLatentMethod,
    FluxKontextImageScale,
    Flux3LayoutPrompt,
    USOStyleReference,
    EmptyFlux2LatentImage,
    Flux2Scheduler,
    UltraTexConditioning,
)

__all__ = ["NODES", "register_types"]

inference_nodes(NODES)
# Named, not imported: only an install whose Rust add-on lists the route loads the module.
offer_route("flux", f"{__name__}.native:load_flux")
