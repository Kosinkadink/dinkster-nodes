"""First-party ComfyUI-origin image nodes."""

from .compare import NativeImageCompare
from .compositing import (
    JoinImageWithAlpha,
    PorterDuffImageComposite,
    SplitImageChannels,
    SplitImageWithAlpha,
)
from .glsl import NativeGlslShader
from .image_color_conversion import (
    ImageColorSpace,
    ImageSDRToHDR,
)
from .image_core import (
    EmptyImage,
    ImageInvert,
)
from .image_file_tools import (
    Painter,
    PreviewImage,
)
from .image_filters import (
    Canny,
    ImageBlur,
    ImageQuantize,
    ImageSharpen,
)
from .image_histogram import (
    ImageHistogram,
)
from .image_layers import (
    AddLayer,
)
from .image_tiles import (
    ImageMergeTileList,
    SplitImageToTileList,
)
from .image_transform import (
    ImageAddNoise,
    ImageStitch,
)
from .mask import (
    InvertMask,
    MaskToImage,
)
from .mask_preview import (
    MaskPreview,
)
from .morphology import (
    ImageRGBToYUV,
    ImageYUVToRGB,
    Morphology,
)
from .post_processing import (
    ColorTransfer,
)
from .svg_save import (
    SaveSVGNode,
)
from .text_overlay import (
    TextOverlay,
)

NODES = (
    PorterDuffImageComposite,
    SplitImageChannels,
    SplitImageWithAlpha,
    JoinImageWithAlpha,
    ImageSDRToHDR,
    ImageColorSpace,
    ImageInvert,
    EmptyImage,
    PreviewImage,
    Painter,
    ImageBlur,
    ImageQuantize,
    ImageSharpen,
    Canny,
    ImageHistogram,
    AddLayer,
    SplitImageToTileList,
    ImageMergeTileList,
    ImageAddNoise,
    ImageStitch,
    MaskToImage,
    InvertMask,
    MaskPreview,
    Morphology,
    ImageRGBToYUV,
    ImageYUVToRGB,
    ColorTransfer,
    SaveSVGNode,
    TextOverlay,
    NativeImageCompare,
    NativeGlslShader,
)

__all__ = ["NODES"]
