# Vision (`dinkster-vision`)

Vision holds the [Dinkster](https://github.com/Kosinkadink/Dinkster) nodes that
run perception models: detection, segmentation, depth and geometry, pose and
background removal. It is one of the seven default packs.

See the [repository guide](../../README.md) for setup and for how packs are
installed and updated. This guide describes the checkout.

## What it contains

| Namespace | Covers |
| --- | --- |
| `dinkster.vision.background.removal` | Load a background removal model and remove backgrounds |
| `dinkster.vision.depth.anything.3` | Load and run Depth Anything 3 |
| `dinkster.vision.marigold` | Turn a decoded Marigold V2 prediction into an image |
| `dinkster.vision.mediapipe` | MediaPipe face detection, landmarks and face masks |
| `dinkster.vision.moge` | MoGe geometry, panorama inference and field of view |
| `dinkster.vision.rtdetr` | RT-DETR real-time detection |
| `dinkster.vision.sam3` | SAM3 detection and video tracking |
| `dinkster.vision.sam3d.body` | SAM3D Body prediction, smoothing, rendering and animation files |
| `dinkster.vision.sdpose` | SDPose keypoints and face bounding boxes |

## Layout

The [manifest](../../packages/dinkster-nodes-vision/dinkster-pack.toml) names `dinkster_vision:NODES` as the node
collection. Each model is a package under
[src/dinkster_vision](../../packages/dinkster-nodes-vision/src/dinkster_vision/), with tests in
[tests](../../packages/dinkster-nodes-vision/tests/) and node names in [locales](../../packages/dinkster-nodes-vision/locales/). `dinkster-pack.toml` is
the public boundary: `NODES` and `register_types` are host wiring, not a
Python API for other packs.

## Credits

Most Vision nodes have a [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
counterpart.
Of the nine ComfyUI files behind them, [kijai](https://github.com/kijai)
first added seven, and Yousef R. Gamaleldin ([yousef-rafat](https://github.com/yousef-rafat))
and [Talmaj](https://github.com/Talmaj) one each.

See [Credits](../../CREDITS.md) for source files, contributors and node mappings.
