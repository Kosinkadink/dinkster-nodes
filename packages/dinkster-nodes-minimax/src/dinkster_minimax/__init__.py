"""First-party minimax model nodes."""

from dinkster_api.v1 import (
    ASSET_TYPE,
    AUDIO_TYPE,
    CLIP_TYPE,
    CONDITIONING_TYPE,
    LATENT_UPSCALE_MODEL_TYPE,
    MODEL_PATCH_TYPE,
    MODEL_TYPE,
    VAE_TYPE,
    VIDEO_TYPE,
    TypeRegistry,
    comfy_resident_meta,
    default_pool,
    inference_nodes,
    register_asset_type,
    register_audio_value_type,
    register_media_types,
    register_resident_type,
    register_video_value_type,
    resolver_from_env,
)
from dinkster_inference_wire.conditioning_wire import register_conditioning_type
from dinkster_inference_wire.hook_values import normalize_clip_hook_owners
from dinkster_pack_helpers.native_memory import consumers as consumers
from dinkster_pack_helpers.native_runtime import offer_route

from .audio_generators import EmptyMiniMaxMusic3LatentAudio
from .audio_music_conditioning import MiniMaxMusic3TextEncode, ReferenceTimbreAudio
from .context_windows import MiniMaxH3ContextWindows
from .continuation import MiniMaxH3Continue, MiniMaxH3Join
from .image_conditioning import MiniMaxH3ImageConditioning, PH3ImageConditioning
from .latent_upscale import MiniMaxH3LatentUpscaleWithModel
from .minimax_h3_control import MiniMaxH3FunControlNetApply
from .minimax_h3_latent import EmptyMiniMaxH3LatentAV, MiniMaxH3AddGuide, MiniMaxH3ImageToVideo
from .minimax_h3_reference import MiniMaxH3ReferenceToVideo
from .minimax_h3_sampling import MiniMaxH3SigmaShift
from .native import (
    ROUTE,
    ApplyMiniMaxH3ControlLatent,
    DecodeMiniMaxH3Audio,
    DecodeMiniMaxH3Video,
    LoadNativeMiniMaxH3,
    load_h3,
)

# Nodes of the isolated native catalog, which selects its files on the nodes themselves.
NATIVE_ONLY = (
    DecodeMiniMaxH3Audio,
    DecodeMiniMaxH3Video,
    LoadNativeMiniMaxH3,
)

NODES = (
    ApplyMiniMaxH3ControlLatent,
    EmptyMiniMaxH3LatentAV,
    EmptyMiniMaxMusic3LatentAudio,
    MiniMaxH3AddGuide,
    MiniMaxH3ContextWindows,
    MiniMaxH3Continue,
    MiniMaxH3FunControlNetApply,
    MiniMaxH3ImageConditioning,
    MiniMaxH3ImageToVideo,
    MiniMaxH3Join,
    MiniMaxH3LatentUpscaleWithModel,
    MiniMaxH3ReferenceToVideo,
    MiniMaxH3SigmaShift,
    MiniMaxMusic3TextEncode,
    PH3ImageConditioning,
    ReferenceTimbreAudio,
)


def register_types(registry: TypeRegistry) -> None:
    """Install consumed canonical codecs in this pack's isolated worker."""
    register_media_types(registry)
    if ASSET_TYPE not in registry:
        register_asset_type(registry, resolver_from_env())
    if AUDIO_TYPE not in registry:
        register_audio_value_type(registry, AUDIO_TYPE, resolver_from_env())
    if VIDEO_TYPE not in registry:
        register_video_value_type(registry, VIDEO_TYPE, resolver_from_env())
    if CONDITIONING_TYPE not in registry:
        register_conditioning_type(registry, resident_table=default_pool())
    for type_id in (CLIP_TYPE, MODEL_TYPE, MODEL_PATCH_TYPE, VAE_TYPE, LATENT_UPSCALE_MODEL_TYPE):
        if type_id not in registry:
            register_resident_type(
                registry,
                type_id,
                table=default_pool(),
                meta=comfy_resident_meta,
                coerce=normalize_clip_hook_owners if type_id == CLIP_TYPE else None,
            )


__all__ = ["NODES", "register_types"]

inference_nodes(NODES + NATIVE_ONLY)
# The ordinary loader nodes use this only on an install whose Rust add-on lists the route.
# It calls the runtime's host admission, which runtimes before 0.1.7 do not have.
offer_route(ROUTE, load_h3, needs=("admit_host", "host_demand"))
