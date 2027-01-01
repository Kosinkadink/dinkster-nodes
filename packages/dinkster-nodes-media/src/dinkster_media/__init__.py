from dinkster_api.v1 import TypeRegistry

from . import audio, image, upscale, video

NODES = (
    *image.NODES,
    *video.NODES,
    *audio.NODES,
    *upscale.NODES,
)


def register_types(registry: TypeRegistry) -> None:
    image.register_types(registry)
    video.register_types(registry)
    audio.register_types(registry)
    upscale.register_types(registry)
