# Media (`dinkster-media`)

Media holds the [Dinkster](https://github.com/Kosinkadink/Dinkster) nodes for
images, masks, regions, poses, video, audio and model upscaling. For a first
workflow, start with Load Image, connect its image output to Crop, then send
the cropped image to Save Image. It is one of the seven default packs.

See the [repository guide](../../README.md) for setup and for how packs are
installed and updated. This guide describes the checkout.

## What it contains

| Namespace | Covers |
| --- | --- |
| `dinkster.audio` | Load, save, record, trim, join, merge and adjust audio |
| `dinkster.image` | Image and mask files, resize, crop and paste back, batches, masks, drawing, color, filters, layers and the compositor, GLSL Shader |
| `dinkster.image.region` | Create, filter, sort and inspect regions, and convert them to masks |
| `dinkster.pose` | Import and export pose JSON, render poses and convert them to points |
| `dinkster.upscale` | Load an upscale model and upscale images with it |
| `dinkster.video` | Load, save, trim, repeat, reverse and concatenate video, frame selection, frame interpolation, deflicker and Video Info |

The [manifest](../../packages/dinkster-nodes-media/dinkster-pack.toml) also ships the "Compare sampler results"
[template](../../packages/dinkster-nodes-media/templates/).

## Layout

The [manifest](../../packages/dinkster-nodes-media/dinkster-pack.toml) points to the [node collection](../../packages/dinkster-nodes-media/src/dinkster_media/__init__.py).
Implementations include NumPy and PyTorch paths; see the [Crop tests](../../packages/dinkster-nodes-media/tests/test_crop_torch.py).
`dinkster.image` values use BHWC layout and `dinkster.mask` values use BHW layout.

`dinkster-pack.toml` is the public composition boundary. `NODES`
and `register_types` are host wiring, not stable Python APIs for other packs.

## Images, masks and regions

The pack provides construction, selection, drawing and mask conversion for
`REGION`: areas grouped by frame, each with a box and optional label, score,
soft or packed mask, and stable tracking id. The value classes and byte codec
live in `dinkster-values`.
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
constant, edge-average, edge-pixel, and blurred-background padding. ComfyUI's
resize nodes and KJNodes `ResizeMask` map onto this single schema.

`Crop` provides steady or following selections for images, masks and videos.
`Paste Back` places cropped images into each supplied region, with soft mask
coverage and optional feathering. A single regions frame applies to every
image in a batch. Saved documents without an antialias setting migrate to off;
new nodes and executable API graphs that omit it use on. API callers preserving
the older fitting must send `antialias: false` explicitly.

## Layers and the compositor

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

## GLSL Shader

GLSL Shader executes GLSL ES 3.00 fragment shaders in a fresh ANGLE child
process so shader compilation and driver failures cannot corrupt the engine
process. It accepts up to five image inputs, float, integer, boolean, and curve
uniform families, up to four image outputs, custom dimensions, and 1-32 passes.
On passes after the first, `u_image0` reads the previous pass's `fragColor0`.
`u_resolution` and `u_pass` are provided automatically. Native execution is
available on Linux and Windows x86-64/ARM64 and macOS ARM64; unsupported ANGLE
platforms refuse with an explicit runtime error.

## Poses

`dinkster.pose` is an immutable per-frame keypoint and skeleton value. Its
nodes import and export OpenPose/controlnet_aux JSON and render human or AP10K
animal control images.

## Credits

Most Media nodes have a [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
counterpart.
The ComfyUI files behind them were first added by
[comfyanonymous](https://github.com/comfyanonymous),
[kijai](https://github.com/kijai), Terry Jia,
[pythongosssss](https://github.com/pythongosssss) and seven other
contributors.

Crop and uncrop by mask, Color Match, Grow Mask With Blur and the batch nodes
from kijai's [KJNodes](https://github.com/kijai/ComfyUI-KJNodes) map onto
Media nodes. So do the loaders, Video
Combine and batch nodes of [Video Helper Suite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite),
by Austin Mroz, Jedrzej Kosinski, kijai and other contributors. The pose nodes read and write the OpenPose-style JSON of
[Fannovel16](https://github.com/Fannovel16)'s
[comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux).

See [Credits](../../CREDITS.md) for source files, contributors and node mappings.
