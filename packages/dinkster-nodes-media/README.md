# dinkster-media

Use `dinkster-media` for image and mask workflows in
[Dinkster](https://github.com/Kosinkadink/Dinkster). Start with Load Image,
connect its image output to Crop, then send the cropped image to Save Image.
See [pack installation and updates](../../README.md#find-and-update-packs)
for released versions. The details below describe this checkout.

The [manifest](dinkster-pack.toml) points to the [node collection](src/dinkster_media/__init__.py).
Implementations include NumPy and PyTorch paths; see the [Crop tests](tests/test_crop_torch.py).
`dinkster.image` values use BHWC layout and `dinkster.mask` values use BHW layout.

The pack provides construction, selection, drawing and mask conversion for
`REGION`: areas grouped by frame, each with a box and optional label, score,
soft or packed mask, and stable tracking id. The value classes and byte codec
live in `dinkster-values`. The pack also provides `dinkster.pose`, an immutable
per-frame keypoint and skeleton value whose nodes import and export
OpenPose/controlnet_aux JSON and render human or AP10K animal control images.
The pack calls the engine's `register_media_types` for image and mask codecs.

The pack provides image and mask I/O, resizing, batch editing, composition,
filtering, color conversion, stitching and overlapping tiles. Mask operations
cover creation, text rasterization, morphology and component cleanup,
composition, conversion, and inspection.
Small-component cleanup classifies pixels strictly above its threshold and
processes each mask frame independently. Components use selectable 4- or
8-neighbor connectivity; areas below `minimum_area` are removed, areas equal to
the boundary are retained, and all unremoved float values stay unchanged. Hole
fill treats only 4-neighbor background connected to the frame border as outside.

`dinkster.image.resize` describes the requested result rather than a source node
pack's mechanics. It accepts images or masks, optional companion masks, and
image-or-mask references; exposes dimensional, scale, total-pixel, fit, fill,
padding, anchor, apply-condition, and divisibility intents; and provides
constant, edge-average, edge-pixel, and blurred-background padding. Legacy
native, KJNodes, and Essentials workflows migrate to this single schema.

`Crop` provides steady or following selections for images, masks and videos.
`Paste Back` places cropped images into each supplied region, with soft mask
coverage and optional feathering. A single regions frame applies to every
image in a batch. Saved documents without an antialias setting migrate to off;
new nodes and executable API graphs that omit it use on. API callers preserving
the older fitting must send `antialias: false` explicitly.

Graph-native composition uses structural `LAYERS` as the ordered runtime value and
keeps source pixels in graph topology. Add Layer appends an image batch and its
native placement, Layers From Bounding Boxes maps image frames to regions or
detections, and Create Layered Image renders up to 50 expanded layers on a
bounded canvas. Its `COMPOSITOR` value stores a versioned edit
recipe. The recipe is replayed when its ordered source fingerprints match;
otherwise execution reports stale state and renders the native placements.
Rendering supports per-layer previews, transparency masks, transforms, 20
blend modes, and perceptual or linear-light color math.

Structural tensor `LAYERS` values use the existing portable tensor materializer
before conversion to an image document.

The compositor widget codec and recipe normalization live in the shared
`dinkster-image-document` module and cross the pack-author API. The default
image PackSpec installs that same codec through `host_types`, so lazy serving
can wrap literals before starting the isolated image worker.

The `dinkster.compositor.state` event's `documentDigest` identifies the canonical
input document, before commands or color-space overrides. Its `document` is
the post-edit preview. Apply sends the input digest with commands relative to
that input; preview edits do not change the replay identity. The compositor
attaches the original canonical bytes to successful execution for host
validation and digest-based retrieval, without exporting to an output folder.

GLSL Shader executes GLSL ES 3.00 fragment shaders in a fresh ANGLE child
process so shader compilation and driver failures cannot corrupt the engine
process. It accepts up to five image inputs, float, integer, boolean, and curve
uniform families, up to four image outputs, custom dimensions, and 1-32 passes.
On passes after the first, `u_image0` reads the previous pass's `fragColor0`.
`u_resolution` and `u_pass` are provided automatically. Native execution is
available on Linux and Windows x86-64/ARM64 and macOS ARM64; unsupported ANGLE
platforms refuse with an explicit runtime error.

Pose-rendering parity is pinned to comfyui_controlnet_aux commit
`59b1fc411ede8623b2997855b8018f0b3b6cf49f`.

`dinkster-pack.toml` is the public composition boundary. `NODES`
and `register_types` are host wiring, not stable Python APIs for other packs.

## Upstream compatibility

- `AddLayer`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/image_layers.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_compositor.py).
- `EmptyImage`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/image_core.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/nodes.py).
- `GetImageSize`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageAddNoise`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/image_transform.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageColorSpace`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/image_color_conversion.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageCompositor`: Choose a node namespace within the consolidated pack. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_compositor.py).
- `ImageCrop`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageCropToMask`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageCropV2`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageFlip`: V3 schema is inherited or assembled dynamically. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageFromBatch`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageInvert`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/image_core.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/nodes.py).
- `ImageMergeTileList`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/image_tiles.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageRGBToYUV`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/morphology.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_morphology.py).
- `ImageRotate`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageSDRToHDR`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/image_color_conversion.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageScaleToMaxDimension`: schema depends on runtime values or an engine capability. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageStitch`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ImageYUVToRGB`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/morphology.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_morphology.py).
- `LayersFromBoundingBoxes`: Choose a node namespace within the consolidated pack. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_compositor.py).
- `Morphology`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/morphology.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_morphology.py).
- `PadImageNode`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `PrimitiveBoundingBox`: schema depends on runtime values or an engine capability. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `RepeatImageBatch`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `ResizeAndPadImage`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `SaveAnimatedPNG`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `SaveAnimatedWEBP`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `SaveImageAdvanced`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `SaveSVGNode`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/svg_save.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
- `SplitImageToTileList`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-media/src/dinkster_media/image/ported/image_tiles.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/507b58302b1a4c466d64be50aca5173c88c30da6/comfy_extras/nodes_images.py).
