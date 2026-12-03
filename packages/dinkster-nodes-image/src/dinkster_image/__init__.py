"""First-party image operations with portable media and layer values."""

from functools import partial

from dinkster_api.v1 import (
    ASSET_TYPE,
    BOUNDING_BOXES_TYPE,
    COLOR_TYPE,
    LAYERS_TYPE,
    MOUNT_TYPE,
    WEBCAM_TYPE,
    TypeRegistry,
    decode_latent,
    encode_latent,
    inference_nodes,
    latent_fingerprint,
    register_asset_type,
    register_box_types,
    register_compositor_type,
    register_media_types,
    register_mount_type,
    resolver_from_env,
    validate_latent_encoded,
)

from .bounding_boxes import CreateBoundingBoxes
from .crop import Crop
from .image_compositor import ImageCompositor
from .image_files import LoadImage, LoadImages, SaveAnimatedImage, SaveImage
from .layers_from_bounding_boxes import LayersFromBoundingBoxes
from .mask_tools import NODES as MASK_NODES
from .media_batch import Batch, EditBatch, PickFromBatch
from .paste import CompositeImages, PasteBack
from .points import PointsAlongPath, PointsToText, TextToPoints
from .ported import NODES as PORTED_NODES
from .size import NODES as SIZE_NODES
from .webcam import WebcamCapture

NODES = (
    *PORTED_NODES,
    LoadImage,
    LoadImages,
    SaveImage,
    SaveAnimatedImage,
    Batch,
    PickFromBatch,
    EditBatch,
    *SIZE_NODES,
    *MASK_NODES,
    PasteBack,
    CompositeImages,
    CreateBoundingBoxes,
    Crop,
    LayersFromBoundingBoxes,
    ImageCompositor,
    WebcamCapture,
    TextToPoints,
    PointsToText,
    PointsAlongPath,
)


def register_types(registry: TypeRegistry) -> None:
    if MOUNT_TYPE not in registry:
        register_mount_type(registry)
    if ASSET_TYPE not in registry:
        register_asset_type(registry, resolver_from_env())
    if WEBCAM_TYPE not in registry:
        register_asset_type(registry, resolver_from_env(), type_id=WEBCAM_TYPE)
    register_media_types(registry)
    register_box_types(registry)
    register_compositor_type(registry)
    for type_id in (BOUNDING_BOXES_TYPE, COLOR_TYPE):
        if type_id not in registry:
            registry.register(type_id)
    if LAYERS_TYPE not in registry:
        registry.register(
            LAYERS_TYPE,
            encode=encode_latent,
            decode=partial(decode_latent, require_samples=False),
            fingerprint=latent_fingerprint(LAYERS_TYPE),
            validate_encoded=partial(validate_latent_encoded, require_samples=False),
        )


__all__ = ["NODES", "register_types"]

inference_nodes(NODES)
