# dinkster-image

`dinkster-image` supplies Dinkster's deterministic first-party image and mask
operations. Implementations use channels-last NumPy arrays on CPU and do not
import a tensor framework. `dinkster.image` values use BHWC layout and
`dinkster.mask` values use BHW layout.

The pack owns `dinkster.region`, the shared rectangular spatial value used by
image, mask, detection, and segmentation operations, along with two typed
values built on it: `dinkster.pose`, an immutable per-frame keypoint and skeleton
value whose nodes import and export OpenPose/controlnet_aux JSON and render
human or AP10K animal control images, and `dinkster.detection`, a labeled and
scored region with an optional full-frame soft mask. Detections batch as
`list<dinkster.detection>`; a segmentation result is a list of detections
carrying masks, so no separate segmentation type exists. The region and
detection value classes and byte codecs live in `dinkster-values` so detection
provider packs can produce them in isolated workers; this pack registers the
type ids and owns their node surface. Image and mask array
codecs remain owned by `dinkster-nodes-media-io` and compose
through their registered type ids.

The pack provides consolidated families for image creation and drawing; mask
creation, text rasterization, morphology and component cleanup, composition,
conversion, and inspection; image geometry, composition, adjustment, filtering,
and channel operations; image and mask batch editing and combining; image list conversion
and rebatching; grid composition and decomposition; stitching and overlapping
tiles; image transitions; detection creation, inspection, filtering, sorting,
and mask conversion; and checkpoint-free control-hint preprocessing.
Small-component cleanup classifies pixels strictly above its threshold and
processes each mask frame independently. Components use selectable 4- or
8-neighbor connectivity; areas below `minimum_area` are removed, areas equal to
the boundary are retained, and all unremoved float values stay unchanged. Hole
fill treats only 4-neighbor background connected to the frame border as outside.
Preprocessors cover Canny and pyramid edges, standard line art, scribble and
XDoG, binary thresholding, palette and grayscale hints, content shuffle, tile
hints, inpaint sentinels, and pixel-perfect resolution calculation. Operation
selectors keep related behavior on one node, while adaptive control-hint
resizing preserves categorical maps, binary edges, and continuous images. The
pack also owns stable schemas for model-backed HED, realistic/anime/manga line
art, AnyLine, TEED, M-LSD, and depth preprocessing. Separately installed model
packs provide their execution and populate their provider selectors. The same
owner-schema pattern covers the model-backed vision capabilities:
`dinkster.detection.detect` (prompted object detection producing detections;
`max_results` limits each frame independently, with default count and
source-compatible slice-stop modes), `dinkster.detection.segment` (detection boxes
prompting a segmentation model, returning the detections carrying masks),
`dinkster.detection.segment_text` (text-prompted detection and segmentation in one
operation),
`dinkster.image.matte` (foreground alpha matting), and `dinkster.detection.track`
(video object tracking producing one per-frame-batched mask per tracked
object). Each refuses execution until a provider pack is installed.

`dinkster.image.resize` describes the requested result rather than a source node
pack's mechanics. It accepts images or masks, optional companion masks, and
image-or-mask references; exposes dimensional, scale, total-pixel, fit, fill,
padding, anchor, apply-condition, and divisibility intents; and provides
constant, edge-average, edge-pixel, and blurred-background padding. Legacy
native, KJNodes, and Essentials workflows migrate to this single schema.

`Tracked Crop` and `Tracked Uncrop` process one mask or Region/Detection per
IMAGE or VIDEO frame without temporal broadcasting. Crops use the largest
visible padded selection as a fixed pixel-preserving window, retain empty
frames, and reinsert processed crops with masks and opacity. VIDEO frame rate,
audio, bit depth, and numeric color metadata are retained. Encoded or edited
VIDEO is materialized without re-encoding; inputs whose color space is unknown
or whose bit depth is not 8 or 10 are rejected because component VIDEO cannot
represent that metadata.

Graph-native composition uses `dinkster.layers` as the ordered runtime value and
keeps source pixels in graph topology. Add Layer appends an image batch and its
native placement, Layers From Bounding Boxes maps image frames to regions or
detections, and Create Layered Image renders up to 50 expanded layers on a
bounded canvas. Its strict `dinkster.compositor` value stores only a versioned edit
recipe. The recipe is replayed when its ordered source fingerprints match;
otherwise execution reports stale state and renders the native placements.
Rendering supports per-layer previews, transparency masks, transforms, 20
blend modes, and perceptual or linear-light color math.

Structural tensor `LAYERS` values use the existing portable tensor materializer
before conversion to an image document. The separate-worker transport keeper is
`tests/test_image_compositor.py::test_pack_compositor_executes_tensor_layers_through_separate_worker`.
It covers engine-encoded empty, default and edited compositor values, exact
output pixels and masks, and refusal of malformed compositor payloads.

The compositor widget codec and recipe normalization live in the shared
`dinkster-image-document` module and cross the pack-author API. The default
image PackSpec installs that same codec through `host_types`, so lazy serving
can wrap literals before starting the isolated image worker.

The `dinkster.compositor.state` event's `documentDigest` identifies the canonical
input document, before commands or color-space overrides. Its `document` is
the post-edit preview. Apply sends the input digest with commands relative to
that input; preview edits do not change the replay identity. Both compositor
nodes attach the original canonical bytes to successful execution for host
validation and digest-based retrieval, without exporting to an output folder.

GLSL Shader executes GLSL ES 3.00 fragment shaders in a fresh ANGLE child
process so shader compilation and driver failures cannot corrupt the engine
process. It accepts up to five image inputs, float, integer, boolean, and curve
uniform families, up to four image outputs, custom dimensions, and 1-32 passes.
On passes after the first, `u_image0` reads the previous pass's `fragColor0`.
`u_resolution` and `u_pass` are provided automatically. Native execution is
available on Linux and Windows x86-64/ARM64 and macOS ARM64; unsupported ANGLE
platforms refuse with an explicit runtime error.

Preprocessor and pose-rendering parity are pinned to comfyui_controlnet_aux commit
`59b1fc411ede8623b2997855b8018f0b3b6cf49f`. Content shuffle deliberately uses
its stored seed for every value, including zero, so cached executions remain
deterministic instead of inheriting the reference's process-global RNG state.

`dinkster.image.adjust` declares a GLSL mirror covering all four adjustment
operations (see the GLSL mirror binding contract in the dinkster-schema README).
The parity corpus is `tests/fixtures/mirror-parity/image_adjust_v1.json`,
regenerated with `uv run python tools/generate_image_adjust_mirror_vector.py`.

`dinkster.image.filter` declares a GLSL mirror scoped by `applies` to its
`gaussian_blur` and `sharpen` operations; the remaining filter operations are
outside the one-shader single-pass contract and render no estimate. The
parity corpus is
`tests/fixtures/mirror-parity/image_filter_v1.json`, regenerated with
`uv run python tools/generate_image_filter_mirror_vector.py`.

`dinkster-pack.toml` is the public composition boundary. `IMAGE_NODES`
and `register_image_types` are host wiring, not stable Python APIs for other packs.

## Upstream compatibility

- `BatchImagesNode`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/post_processing.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
- `BatchMasksNode`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/post_processing.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
- `ColorTransfer`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/post_processing.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
- `ImageBatch`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_core.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `ImageBlend`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_filters.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
- `ImageBlur`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_filters.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
- `ImagePadForOutpaint`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_core.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `ImageQuantize`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_filters.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
- `ImageScale`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_core.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `ImageScaleBy`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_core.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `ImageSharpen`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_filters.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
- `LoadImage`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_file_tools.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `LoadImageMask`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_file_tools.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `LoadImageOutput`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_file_tools.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `PreviewImage`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_file_tools.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `ResizeImageMaskNode`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/post_processing.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
- `SaveImage`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_file_tools.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/52f7559d9315cc19fd6958941667ccc18bfae92e/nodes.py).
- `SplitImageChannels`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/eee59185ff4f43ae2d9ad122b245619d27d9daad/comfy_extras/nodes_compositing.py).
- `ImageScaleToTotalPixels`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_filters.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/25c0ed2844592eb4cf4a49513dd3822c0d4991e5/comfy_extras/nodes_post_processing.py).
- `AddLayer`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_layers.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_compositor.py).
- `EmptyImage`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_core.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/nodes.py).
- `GetImageSize`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageAddNoise`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_transform.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageColorSpace`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_color_conversion.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageCompositor`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_compositor.py).
- `ImageCrop`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageCropToMask`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageCropV2`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageFlip`: V3 schema is inherited or assembled dynamically. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageFromBatch`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageInvert`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_core.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/nodes.py).
- `ImageMergeTileList`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_tiles.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageRGBToYUV`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/morphology.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_morphology.py).
- `ImageRotate`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageSDRToHDR`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_color_conversion.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageScaleToMaxDimension`: schema depends on runtime values or an engine capability. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageStitch`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ImageYUVToRGB`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/morphology.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_morphology.py).
- `LayersFromBoundingBoxes`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_compositor.py).
- `Morphology`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/morphology.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_morphology.py).
- `PadImageNode`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `PrimitiveBoundingBox`: schema depends on runtime values or an engine capability. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `RepeatImageBatch`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `ResizeAndPadImage`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `SaveAnimatedPNG`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `SaveAnimatedWEBP`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `SaveImageAdvanced`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `SaveSVGNode`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/svg_save.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
- `SplitImageToTileList`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-image/src/dinkster_image/ported/image_tiles.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/efec4b05cdedf766eaa4cb76135dc22fc35a6a48/comfy_extras/nodes_images.py).
