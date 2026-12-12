from dinkster_api.v1 import inference_nodes
from dinkster_api.v1 import register_inference_types as register_types

from .clip_model_specific import CLIPTextEncodeHiDream
from .hidream_patches import HiDreamO1PatchSeamSmoothing, HiDreamO1ReferenceImages
from .latent_model_specific import EmptyHiDreamO1LatentImage
from .sensenova import SenseNovaConditioning, SenseNovaInterleaveDecode

NODES = (
    CLIPTextEncodeHiDream,
    HiDreamO1ReferenceImages,
    HiDreamO1PatchSeamSmoothing,
    EmptyHiDreamO1LatentImage,
    SenseNovaConditioning,
    SenseNovaInterleaveDecode,
)

__all__ = ["NODES", "register_types"]

inference_nodes(NODES)
