"""First-party latent nodes."""

from dinkster_api.v1 import inference_nodes
from dinkster_pack_helpers.native_memory import consumers as consumers

from .audio_latent import (
    EmptyLatentAudio,
    GetAudioLatentSize,
)
from .audio_vae import (
    VAEDecodeAudio,
    VAEDecodeAudioTiled,
    VAEEncodeAudio,
)
from .image_dimensions import (
    GetLatentSize,
)
from .inpaint import (
    VAEEncodeForInpaint,
)
from .latent import (
    EmptyLatentImage,
    LatentComposite,
    LatentCrop,
    PickFromLatentBatch,
    RepeatLatentBatch,
    ResizeLatent,
    SetLatentNoiseMask,
    SplitLatentBatch,
    TransformLatent,
)
from .latent_advanced import (
    CombineLatents,
    LatentBatchSeedBehavior,
    LatentConcat,
    LatentCut,
    LatentCutToBatch,
    LatentMultiply,
)
from .latent_file_tools import (
    LoadLatent,
    SaveLatent,
)
from .latent_operations import (
    LatentApplyOperation,
    LatentApplyOperationCFG,
    LatentOperationBlend,
    LatentOperationSharpen,
    LatentOperationTonemapReinhard,
    ReplaceVideoLatentFrames,
)
from .post_processing import (
    BatchLatentsNode,
)
from .rebatch import (
    RebatchImages,
    RebatchLatents,
)
from .vae import (
    VAEDecode,
    VAEEncode,
)
from .video_latent_ops import (
    NormalizeVideoLatentStart,
    TrimVideoLatent,
)

NODES = (
    EmptyLatentImage,
    PickFromLatentBatch,
    SplitLatentBatch,
    RepeatLatentBatch,
    ResizeLatent,
    TransformLatent,
    SetLatentNoiseMask,
    LatentComposite,
    LatentCrop,
    CombineLatents,
    LatentMultiply,
    LatentConcat,
    LatentCut,
    LatentCutToBatch,
    LatentBatchSeedBehavior,
    LatentApplyOperation,
    LatentApplyOperationCFG,
    LatentOperationBlend,
    LatentOperationTonemapReinhard,
    LatentOperationSharpen,
    ReplaceVideoLatentFrames,
    VAEDecode,
    VAEEncode,
    VAEEncodeForInpaint,
    GetLatentSize,
    TrimVideoLatent,
    NormalizeVideoLatentStart,
    BatchLatentsNode,
    RebatchImages,
    RebatchLatents,
    EmptyLatentAudio,
    VAEEncodeAudio,
    VAEDecodeAudio,
    VAEDecodeAudioTiled,
    GetAudioLatentSize,
    LoadLatent,
    SaveLatent,
)

inference_nodes(NODES)
