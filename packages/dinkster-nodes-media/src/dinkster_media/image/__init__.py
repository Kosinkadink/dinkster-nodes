"""First-party image operations with portable media and layer values."""

from functools import partial

from dinkster_api.v1 import (
    ASSET_TYPE,
    AUDIO_TYPE,
    COLOR_TYPE,
    LAYERS_TYPE,
    MOUNT_TYPE,
    VIDEO_TYPE,
    TypeRegistry,
    decode_latent,
    encode_latent,
    inference_nodes,
    latent_fingerprint,
    register_asset_type,
    register_audio_value_type,
    register_box_types,
    register_compositor_type,
    register_media_types,
    register_mount_type,
    register_region_type,
    register_video_value_type,
    resolver_from_env,
    validate_latent_encoded,
)
from dinkster_pack_helpers.pose import register_pose_type

from .bounding_boxes import CreateBoundingBoxes
from .crop import Crop
from .detection import REGION_NODES
from .drawing import DrawRegions
from .image_compositor import ImageCompositor
from .image_files import LoadImage, LoadImages, SaveImage
from .layers_from_bounding_boxes import LayersFromBoundingBoxes
from .mask_tools import NODES as MASK_NODES
from .measurements import NODES as MEASUREMENT_NODES
from .media_batch import Batch, EditBatch, PickFromBatch, SplitBatch
from .media_lists import BatchToList, ListToBatch
from .paste import CompositeImages, PasteBack
from .points import PointsAlongPath, PointsToText, TextToPoints
from .points_picture import PointsPicture
from .ported import NODES as PORTED_NODES
from .pose import POSE_NODES
from .size import NODES as SIZE_NODES
from .webcam import WebcamCapture

NODES = (
    *PORTED_NODES,
    *MEASUREMENT_NODES,
    LoadImage,
    LoadImages,
    SaveImage,
    Batch,
    PickFromBatch,
    SplitBatch,
    EditBatch,
    ListToBatch,
    BatchToList,
    *SIZE_NODES,
    *MASK_NODES,
    *REGION_NODES,
    DrawRegions,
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
    PointsPicture,
    *POSE_NODES,
)


def register_types(registry: TypeRegistry) -> None:
    if MOUNT_TYPE not in registry:
        register_mount_type(registry)
    if ASSET_TYPE not in registry:
        register_asset_type(registry, resolver_from_env())
    if VIDEO_TYPE not in registry:
        register_video_value_type(registry, VIDEO_TYPE, resolver_from_env())
    if AUDIO_TYPE not in registry:
        register_audio_value_type(registry, AUDIO_TYPE, resolver_from_env())
    register_media_types(registry)
    register_box_types(registry)
    register_region_type(registry)
    register_pose_type(registry)
    register_compositor_type(registry)
    if COLOR_TYPE not in registry:
        registry.register(COLOR_TYPE)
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
