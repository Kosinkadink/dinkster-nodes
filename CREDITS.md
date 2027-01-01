# Credits

Dinkster develops and maintains these packs, and fixes and features are made
in this repository. This page records which outside nodes map onto nodes here
and who created them. The [README](README.md#credits) has the short version.
If something is missing or wrong, please open an issue.

## ComfyUI

[ComfyUI](https://github.com/Comfy-Org/ComfyUI) was created by
[comfyanonymous](https://github.com/comfyanonymous) and is developed by
Comfy-Org and its contributors. The mappings below describe individual node
rules. They do not establish compatibility for an entire workflow.

The repository keeps a [snapshot of ComfyUI's node declarations](tools/data/comfy_core_reference.json)
at commit [`d57b9d0a`](https://github.com/Comfy-Org/ComfyUI/commit/d57b9d0ab8a695304490d90afdad026af1cabfe1).
It lists 705 nodes. Workflow import rules in these packs name 657 of them,
from the 146 files below. Each row names the author of the commit that first
added the file to ComfyUI. Later contributors to a file are in ComfyUI's
history.

| ComfyUI file | First added by | Commit | Packs |
| --- | --- | --- | --- |
| `comfy_extras/nodes_ace.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`16417b40d9`](https://github.com/Comfy-Org/ComfyUI/commit/16417b40d9) | Model Families |
| `comfy_extras/nodes_advanced_samplers.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`eecd69b53a`](https://github.com/Comfy-Org/ComfyUI/commit/eecd69b53a) | Core |
| `comfy_extras/nodes_align_your_steps.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`644a3ae58d`](https://github.com/Comfy-Org/ComfyUI/commit/644a3ae58d) | Core |
| `comfy_extras/nodes_apg.py` | [thot experiment](https://github.com/thot-experiment) | [`4136502b7a`](https://github.com/Comfy-Org/ComfyUI/commit/4136502b7a) | Core |
| `comfy_extras/nodes_ar_video.py` | [Talmaj](https://github.com/Talmaj) | [`fed8d5efa6`](https://github.com/Comfy-Org/ComfyUI/commit/fed8d5efa6) | Model Families |
| `comfy_extras/nodes_attention_multiply.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`059773a6df`](https://github.com/Comfy-Org/ComfyUI/commit/059773a6df) | Core |
| `comfy_extras/nodes_audio.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`bb1969cab7`](https://github.com/Comfy-Org/ComfyUI/commit/bb1969cab7) | Core, Media, Model Families, Utilities |
| `comfy_extras/nodes_audio_encoder.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`914c2a2973`](https://github.com/Comfy-Org/ComfyUI/commit/914c2a2973) | Core, Model Families |
| `comfy_extras/nodes_bernini.py` | [kijai](https://github.com/kijai) | [`f8e51b674c`](https://github.com/Comfy-Org/ComfyUI/commit/f8e51b674c) | Model Families |
| `comfy_extras/nodes_bg_removal.py` | Yousef R. Gamaleldin ([yousef-rafat](https://github.com/yousef-rafat)) | [`d3c18c1636`](https://github.com/Comfy-Org/ComfyUI/commit/d3c18c1636) | Vision |
| `comfy_extras/nodes_boogu.py` | [kijai](https://github.com/kijai) | [`e25c391888`](https://github.com/Comfy-Org/ComfyUI/commit/e25c391888) | Model Families |
| `comfy_extras/nodes_bounding_boxes.py` | Terry Jia | [`dac4ea3a80`](https://github.com/Comfy-Org/ComfyUI/commit/dac4ea3a80) | Media |
| `comfy_extras/nodes_camera.py` | Terry Jia | [`181fc83e1f`](https://github.com/Comfy-Org/ComfyUI/commit/181fc83e1f) | 3D |
| `comfy_extras/nodes_camera_angle.py` | Terry Jia | [`7a5dad695f`](https://github.com/Comfy-Org/ComfyUI/commit/7a5dad695f) | 3D |
| `comfy_extras/nodes_camera_trajectory.py` | [George0726](https://github.com/George0726) | [`c820ef950d`](https://github.com/Comfy-Org/ComfyUI/commit/c820ef950d) | Model Families |
| `comfy_extras/nodes_canny.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`bdba394290`](https://github.com/Comfy-Org/ComfyUI/commit/bdba394290) | Media |
| `comfy_extras/nodes_cfg.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`84fdaf7b0e`](https://github.com/Comfy-Org/ComfyUI/commit/84fdaf7b0e) | Core |
| `comfy_extras/nodes_chroma_radiance.py` | [blepping](https://github.com/blepping) | [`c1297f4eb3`](https://github.com/Comfy-Org/ComfyUI/commit/c1297f4eb3) | Model Families |
| `comfy_extras/nodes_clip_sdxl.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`d94ddd8548`](https://github.com/Comfy-Org/ComfyUI/commit/d94ddd8548) | Model Families |
| `comfy_extras/nodes_color.py` | [pythongosssss](https://github.com/pythongosssss) | [`8aabe2403e`](https://github.com/Comfy-Org/ComfyUI/commit/8aabe2403e) | Utilities |
| `comfy_extras/nodes_compositing.py` | MoonRide303 | [`d06cd2805d`](https://github.com/Comfy-Org/ComfyUI/commit/d06cd2805d) | Media |
| `comfy_extras/nodes_compositor.py` | Terry Jia | [`8fadc7b5be`](https://github.com/Comfy-Org/ComfyUI/commit/8fadc7b5be) | Media |
| `comfy_extras/nodes_cond.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`20e3da6b31`](https://github.com/Comfy-Org/ComfyUI/commit/20e3da6b31) | Core |
| `comfy_extras/nodes_context_windows.py` | Jedrzej Kosinski | [`e4f7ea105f`](https://github.com/Comfy-Org/ComfyUI/commit/e4f7ea105f) | Core, Model Families |
| `comfy_extras/nodes_controlnet.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`8270c62530`](https://github.com/Comfy-Org/ComfyUI/commit/8270c62530) | Core |
| `comfy_extras/nodes_cosmos.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`5cbb01bc2f`](https://github.com/Comfy-Org/ComfyUI/commit/5cbb01bc2f) | Model Families |
| `comfy_extras/nodes_curve.py` | Terry Jia | [`8e73678dae`](https://github.com/Comfy-Org/ComfyUI/commit/8e73678dae) | Media, Utilities |
| `comfy_extras/nodes_custom_sampler.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`1adcc4c3a2`](https://github.com/Comfy-Org/ComfyUI/commit/1adcc4c3a2) | Core |
| `comfy_extras/nodes_dataset.py` | Kohaku-Blueleaf ([KohakuBlueleaf](https://github.com/KohakuBlueleaf)) | [`cc6a8dcd1a`](https://github.com/Comfy-Org/ComfyUI/commit/cc6a8dcd1a) | Media |
| `comfy_extras/nodes_depth_anything_3.py` | [Talmaj](https://github.com/Talmaj) | [`5ece24e73c`](https://github.com/Comfy-Org/ComfyUI/commit/5ece24e73c) | 3D, Vision |
| `comfy_extras/nodes_differential_diffusion.py` | Shiimizu | [`727021bdea`](https://github.com/Comfy-Org/ComfyUI/commit/727021bdea) | Core |
| `comfy_extras/nodes_easycache.py` | Jedrzej Kosinski | [`fc247150fe`](https://github.com/Comfy-Org/ComfyUI/commit/fc247150fe) | Core |
| `comfy_extras/nodes_edit_model.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`ec70ed6aea`](https://github.com/Comfy-Org/ComfyUI/commit/ec70ed6aea) | Core |
| `comfy_extras/nodes_eps.py` | Koratahiu | [`bb32d4ec31`](https://github.com/Comfy-Org/ComfyUI/commit/bb32d4ec31) | Core |
| `comfy_extras/nodes_fibo2.py` | [kijai](https://github.com/kijai) | [`87ed5a066d`](https://github.com/Comfy-Org/ComfyUI/commit/87ed5a066d) | Model Families |
| `comfy_extras/nodes_flux.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`a531001cc7`](https://github.com/Comfy-Org/ComfyUI/commit/a531001cc7) | Model Families |
| `comfy_extras/nodes_frame_interpolation.py` | [kijai](https://github.com/kijai) | [`db85cf03ff`](https://github.com/Comfy-Org/ComfyUI/commit/db85cf03ff) | Media |
| `comfy_extras/nodes_freelunch.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`fd93c759e2`](https://github.com/Comfy-Org/ComfyUI/commit/fd93c759e2) | Core |
| `comfy_extras/nodes_fresca.py` | BVH ([bvhari](https://github.com/bvhari)) | [`19373aee75`](https://github.com/Comfy-Org/ComfyUI/commit/19373aee75) | Core |
| `comfy_extras/nodes_gaussian_splat.py` | [kijai](https://github.com/kijai) | [`c37d2a0dac`](https://github.com/Comfy-Org/ComfyUI/commit/c37d2a0dac) | 3D |
| `comfy_extras/nodes_gits.py` | Zhenyu Zhou ([zhyzhouu](https://github.com/zhyzhouu)) | [`45e10cac19`](https://github.com/Comfy-Org/ComfyUI/commit/45e10cac19) | Core |
| `comfy_extras/nodes_glsl.py` | [pythongosssss](https://github.com/pythongosssss) | [`96d6bd1a4a`](https://github.com/Comfy-Org/ComfyUI/commit/96d6bd1a4a) | Media |
| `comfy_extras/nodes_hidream.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`9ad792f927`](https://github.com/Comfy-Org/ComfyUI/commit/9ad792f927) | Core, Model Families |
| `comfy_extras/nodes_hidream_o1.py` | [kijai](https://github.com/kijai) | [`8e53f001a4`](https://github.com/Comfy-Org/ComfyUI/commit/8e53f001a4) | Model Families |
| `comfy_extras/nodes_hooks.py` | Jedrzej Kosinski | [`0ee322ec5f`](https://github.com/Comfy-Org/ComfyUI/commit/0ee322ec5f) | Core |
| `comfy_extras/nodes_hunyuan.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`6225a7827c`](https://github.com/Comfy-Org/ComfyUI/commit/6225a7827c) | Core, Model Families |
| `comfy_extras/nodes_hunyuan3d.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`11f1b41bab`](https://github.com/Comfy-Org/ComfyUI/commit/11f1b41bab) | 3D, Model Families |
| `comfy_extras/nodes_hypernetwork.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`5282f56434`](https://github.com/Comfy-Org/ComfyUI/commit/5282f56434) | Core |
| `comfy_extras/nodes_hypertile.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`1443caf373`](https://github.com/Comfy-Org/ComfyUI/commit/1443caf373) | Core |
| `comfy_extras/nodes_ideogram4.py` | [kijai](https://github.com/kijai) | [`24f9a020ce`](https://github.com/Comfy-Org/ComfyUI/commit/24f9a020ce) | Model Families |
| `comfy_extras/nodes_image_compare.py` | Terry Jia | [`4609fcd260`](https://github.com/Comfy-Org/ComfyUI/commit/4609fcd260) | Media |
| `comfy_extras/nodes_images.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`8a451234b3`](https://github.com/Comfy-Org/ComfyUI/commit/8a451234b3) | Core, Media |
| `comfy_extras/nodes_ip2p.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`1f8d8e6c77`](https://github.com/Comfy-Org/ComfyUI/commit/1f8d8e6c77) | Model Families |
| `comfy_extras/nodes_joyimage.py` | See the commit | [`03978e1e81`](https://github.com/Comfy-Org/ComfyUI/commit/03978e1e81) | Model Families |
| `comfy_extras/nodes_json_prompt.py` | Terry Jia | [`dac4ea3a80`](https://github.com/Comfy-Org/ComfyUI/commit/dac4ea3a80) | Model Families |
| `comfy_extras/nodes_kandinsky5.py` | [kijai](https://github.com/kijai) | [`fd109325db`](https://github.com/Comfy-Org/ComfyUI/commit/fd109325db) | Core, Model Families |
| `comfy_extras/nodes_latent.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`422d16c027`](https://github.com/Comfy-Org/ComfyUI/commit/422d16c027) | Core |
| `comfy_extras/nodes_load_3d.py` | Terry Jia | [`bdf393792d`](https://github.com/Comfy-Org/ComfyUI/commit/bdf393792d) | 3D |
| `comfy_extras/nodes_logic.py` | Jedrzej Kosinski | [`c120eee5ba`](https://github.com/Comfy-Org/ComfyUI/commit/c120eee5ba) | Utilities |
| `comfy_extras/nodes_lora_debug.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`26c5bbb875`](https://github.com/Comfy-Org/ComfyUI/commit/26c5bbb875) | Core |
| `comfy_extras/nodes_lora_extract.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`22d1241a50`](https://github.com/Comfy-Org/ComfyUI/commit/22d1241a50) | Core |
| `comfy_extras/nodes_lora_stack.py` | jaeone lee ([jaeone94](https://github.com/jaeone94)) | [`926d828e37`](https://github.com/Comfy-Org/ComfyUI/commit/926d828e37) | Core |
| `comfy_extras/nodes_lotus.py` | [thot experiment](https://github.com/thot-experiment) | [`83e839a89b`](https://github.com/Comfy-Org/ComfyUI/commit/83e839a89b) | Model Families |
| `comfy_extras/nodes_lt.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`5e16f1d24b`](https://github.com/Comfy-Org/ComfyUI/commit/5e16f1d24b) | Model Families |
| `comfy_extras/nodes_lt_audio.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`f2b002372b`](https://github.com/Comfy-Org/ComfyUI/commit/f2b002372b) | Model Families |
| `comfy_extras/nodes_lt_keyframes.py` | [Adam Oster](https://github.com/adamoster) | [`efa6c8f804`](https://github.com/Comfy-Org/ComfyUI/commit/efa6c8f804) | Model Families |
| `comfy_extras/nodes_lt_upsampler.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`f2b002372b`](https://github.com/Comfy-Org/ComfyUI/commit/f2b002372b) | Model Families |
| `comfy_extras/nodes_lumina2.py` | Zhong-Yu Li ([lzyhha](https://github.com/lzyhha)) | [`61c8c70c6e`](https://github.com/Comfy-Org/ComfyUI/commit/61c8c70c6e) | Core, Model Families |
| `comfy_extras/nodes_mage.py` | [kijai](https://github.com/kijai) | [`45ffd5430b`](https://github.com/Comfy-Org/ComfyUI/commit/45ffd5430b) | Model Families |
| `comfy_extras/nodes_mahiro.py` | yoinked | [`5bea1d2ec9`](https://github.com/Comfy-Org/ComfyUI/commit/5bea1d2ec9) | Core |
| `comfy_extras/nodes_marigold.py` | [kijai](https://github.com/kijai) | [`1d91a82dc6`](https://github.com/Comfy-Org/ComfyUI/commit/1d91a82dc6) | Vision |
| `comfy_extras/nodes_mask.py` | mligaintart | [`022a9f271b`](https://github.com/Comfy-Org/ComfyUI/commit/022a9f271b) | Core, Media, Utilities |
| `comfy_extras/nodes_math.py` | Dante | [`e544c65db9`](https://github.com/Comfy-Org/ComfyUI/commit/e544c65db9) | Utilities |
| `comfy_extras/nodes_mediapipe.py` | [kijai](https://github.com/kijai) | [`4d6a058bf1`](https://github.com/Comfy-Org/ComfyUI/commit/4d6a058bf1) | Media, Vision |
| `comfy_extras/nodes_mesh_io.py` | Terry Jia | [`a255b96872`](https://github.com/Comfy-Org/ComfyUI/commit/a255b96872) | 3D |
| `comfy_extras/nodes_mesh_postprocess.py` | [kijai](https://github.com/kijai) | [`0e65cb9071`](https://github.com/Comfy-Org/ComfyUI/commit/0e65cb9071) | 3D |
| `comfy_extras/nodes_ming.py` | [kijai](https://github.com/kijai) | [`3b4c0b0e45`](https://github.com/Comfy-Org/ComfyUI/commit/3b4c0b0e45) | Model Families |
| `comfy_extras/nodes_minimax_h3.py` | [kijai](https://github.com/kijai) | [`57500fc5bc`](https://github.com/Comfy-Org/ComfyUI/commit/57500fc5bc) | Core, Model Families |
| `comfy_extras/nodes_minimax_music.py` | rattus ([rattus128](https://github.com/rattus128)) | [`efd4e951a0`](https://github.com/Comfy-Org/ComfyUI/commit/efd4e951a0) | Model Families |
| `comfy_extras/nodes_mochi.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`5cbb01bc2f`](https://github.com/Comfy-Org/ComfyUI/commit/5cbb01bc2f) | Model Families |
| `comfy_extras/nodes_model_advanced.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`844dbf97a7`](https://github.com/Comfy-Org/ComfyUI/commit/844dbf97a7) | Core |
| `comfy_extras/nodes_model_downscale.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`bd07ad1861`](https://github.com/Comfy-Org/ComfyUI/commit/bd07ad1861) | Core |
| `comfy_extras/nodes_model_merging.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`bf3f271775`](https://github.com/Comfy-Org/ComfyUI/commit/bf3f271775) | Core |
| `comfy_extras/nodes_model_merging_model_specific.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`4201181b35`](https://github.com/Comfy-Org/ComfyUI/commit/4201181b35) | Core |
| `comfy_extras/nodes_model_patch.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`0963493a9c`](https://github.com/Comfy-Org/ComfyUI/commit/0963493a9c) | Core, Model Families |
| `comfy_extras/nodes_model_state.py` | rattus ([rattus128](https://github.com/rattus128)) | [`84cae57637`](https://github.com/Comfy-Org/ComfyUI/commit/84cae57637) | Model Families |
| `comfy_extras/nodes_moge.py` | [kijai](https://github.com/kijai) | [`77e2ed5e01`](https://github.com/Comfy-Org/ComfyUI/commit/77e2ed5e01) | 3D, Vision |
| `comfy_extras/nodes_morphology.py` | Dmytro Mishkin | [`6d8834f08f`](https://github.com/Comfy-Org/ComfyUI/commit/6d8834f08f) | Media |
| `comfy_extras/nodes_moss_image.py` | [kijai](https://github.com/kijai) | [`e087d8f6cb`](https://github.com/Comfy-Org/ComfyUI/commit/e087d8f6cb) | Model Families |
| `comfy_extras/nodes_multigpu.py` | Jedrzej Kosinski | [`0a2dd86e78`](https://github.com/Comfy-Org/ComfyUI/commit/0a2dd86e78) | Core |
| `comfy_extras/nodes_nag.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`18927538a1`](https://github.com/Comfy-Org/ComfyUI/commit/18927538a1) | Core |
| `comfy_extras/nodes_number_convert.py` | Dante | [`a0a64c679f`](https://github.com/Comfy-Org/ComfyUI/commit/a0a64c679f) | Utilities |
| `comfy_extras/nodes_optimalsteps.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`644a3ae58d`](https://github.com/Comfy-Org/ComfyUI/commit/644a3ae58d) | Core |
| `comfy_extras/nodes_pag.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`719fb2c81d`](https://github.com/Comfy-Org/ComfyUI/commit/719fb2c81d) | Core |
| `comfy_extras/nodes_painter.py` | Terry Jia | [`73d9599495`](https://github.com/Comfy-Org/ComfyUI/commit/73d9599495) | Media |
| `comfy_extras/nodes_perpneg.py` | Hari | [`574363a8a6`](https://github.com/Comfy-Org/ComfyUI/commit/574363a8a6) | Core |
| `comfy_extras/nodes_photomaker.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`d1533d9c0f`](https://github.com/Comfy-Org/ComfyUI/commit/d1533d9c0f) | Model Families |
| `comfy_extras/nodes_pid.py` | [kijai](https://github.com/kijai) | [`28f4ef277c`](https://github.com/Comfy-Org/ComfyUI/commit/28f4ef277c) | Core |
| `comfy_extras/nodes_pixart.py` | City ([city96](https://github.com/city96)) | [`bddb02660c`](https://github.com/Comfy-Org/ComfyUI/commit/bddb02660c) | Model Families |
| `comfy_extras/nodes_post_processing.py` | EllangoK | [`4c7a9dbcb6`](https://github.com/Comfy-Org/ComfyUI/commit/4c7a9dbcb6) | Core, Media |
| `comfy_extras/nodes_preview_any.py` | Terry Jia | [`065d855f14`](https://github.com/Comfy-Org/ComfyUI/commit/065d855f14) | Utilities |
| `comfy_extras/nodes_primitive.py` | Chenlei Hu | [`a4a956dbbd`](https://github.com/Comfy-Org/ComfyUI/commit/a4a956dbbd) | Utilities |
| `comfy_extras/nodes_qwen.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`4977f203fa`](https://github.com/Comfy-Org/ComfyUI/commit/4977f203fa) | Model Families |
| `comfy_extras/nodes_rebatch.py` | [BlenderNeko](https://github.com/BlenderNeko) | [`1201d2eae5`](https://github.com/Comfy-Org/ComfyUI/commit/1201d2eae5) | Core |
| `comfy_extras/nodes_resolution.py` | Christian Byrne | [`1f1ec377ce`](https://github.com/Comfy-Org/ComfyUI/commit/1f1ec377ce) | Utilities |
| `comfy_extras/nodes_rope.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`614cf9805e`](https://github.com/Comfy-Org/ComfyUI/commit/614cf9805e) | Core |
| `comfy_extras/nodes_rtdetr.py` | [kijai](https://github.com/kijai) | [`a500f1edac`](https://github.com/Comfy-Org/ComfyUI/commit/a500f1edac) | Media, Vision |
| `comfy_extras/nodes_sag.py` | Rafie Walker | [`6761233e9d`](https://github.com/Comfy-Org/ComfyUI/commit/6761233e9d) | Core |
| `comfy_extras/nodes_sam3.py` | [kijai](https://github.com/kijai) | [`749d5b4e8d`](https://github.com/Comfy-Org/ComfyUI/commit/749d5b4e8d) | Media, Vision |
| `comfy_extras/nodes_sam3d_body.py` | [kijai](https://github.com/kijai) | [`82f839f5e7`](https://github.com/Comfy-Org/ComfyUI/commit/82f839f5e7) | Vision |
| `comfy_extras/nodes_save_3d.py` | [kijai](https://github.com/kijai) | [`8505abf52e`](https://github.com/Comfy-Org/ComfyUI/commit/8505abf52e) | 3D |
| `comfy_extras/nodes_scail.py` | [kijai](https://github.com/kijai) | [`184009c2f6`](https://github.com/Comfy-Org/ComfyUI/commit/184009c2f6) | Model Families |
| `comfy_extras/nodes_sd3.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`8c4a9befa7`](https://github.com/Comfy-Org/ComfyUI/commit/8c4a9befa7) | Core, Model Families |
| `comfy_extras/nodes_sdpose.py` | [kijai](https://github.com/kijai) | [`c7f7d52b68`](https://github.com/Comfy-Org/ComfyUI/commit/c7f7d52b68) | Media, Vision |
| `comfy_extras/nodes_sdupscale.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`a7874d1a8b`](https://github.com/Comfy-Org/ComfyUI/commit/a7874d1a8b) | Model Families |
| `comfy_extras/nodes_seed.py` | Yousef R. Gamaleldin ([yousef-rafat](https://github.com/yousef-rafat)) | [`b22d0fb9c0`](https://github.com/Comfy-Org/ComfyUI/commit/b22d0fb9c0) | Utilities |
| `comfy_extras/nodes_seedvr.py` | John Pollock ([pollockjj](https://github.com/pollockjj)) | [`7863cf0e53`](https://github.com/Comfy-Org/ComfyUI/commit/7863cf0e53) | Model Families |
| `comfy_extras/nodes_sensenova.py` | T8star-Aix ([T8mars](https://github.com/T8mars)) | [`3216c62e99`](https://github.com/Comfy-Org/ComfyUI/commit/3216c62e99) | Model Families |
| `comfy_extras/nodes_slg.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`9a0a5d32ee`](https://github.com/Comfy-Org/ComfyUI/commit/9a0a5d32ee) | Core |
| `comfy_extras/nodes_sparse_attention.py` | [kijai](https://github.com/kijai) | [`e308cc73b4`](https://github.com/Comfy-Org/ComfyUI/commit/e308cc73b4) | Core |
| `comfy_extras/nodes_stable3d.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`2258f85159`](https://github.com/Comfy-Org/ComfyUI/commit/2258f85159) | Model Families |
| `comfy_extras/nodes_stable_cascade.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`667c92814e`](https://github.com/Comfy-Org/ComfyUI/commit/667c92814e) | Model Families |
| `comfy_extras/nodes_string.py` | Terry Jia | [`b7ed5f57bd`](https://github.com/Comfy-Org/ComfyUI/commit/b7ed5f57bd) | Utilities |
| `comfy_extras/nodes_tcfg.py` | [chaObserv](https://github.com/chaObserv) | [`f02de13316`](https://github.com/Comfy-Org/ComfyUI/commit/f02de13316) | Core |
| `comfy_extras/nodes_text.py` | Yousef R. Gamaleldin ([yousef-rafat](https://github.com/yousef-rafat)) | [`94fa08223e`](https://github.com/Comfy-Org/ComfyUI/commit/94fa08223e) | Utilities |
| `comfy_extras/nodes_text_overlay.py` | Barish Ozbay ([drozbay](https://github.com/drozbay)) | [`51bf508a0b`](https://github.com/Comfy-Org/ComfyUI/commit/51bf508a0b) | Media |
| `comfy_extras/nodes_textgen.py` | [kijai](https://github.com/kijai) | [`6d11cc7354`](https://github.com/Comfy-Org/ComfyUI/commit/6d11cc7354) | Model Families |
| `comfy_extras/nodes_tomesd.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`18a6c1db33`](https://github.com/Comfy-Org/ComfyUI/commit/18a6c1db33) | Core |
| `comfy_extras/nodes_toolkit.py` | AustinMroz | [`2b70ab9ad0`](https://github.com/Comfy-Org/ComfyUI/commit/2b70ab9ad0) | Utilities |
| `comfy_extras/nodes_torch_compile.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`d0b7ab88ba`](https://github.com/Comfy-Org/ComfyUI/commit/d0b7ab88ba) | Core |
| `comfy_extras/nodes_trellis2.py` | [kijai](https://github.com/kijai) | [`0e65cb9071`](https://github.com/Comfy-Org/ComfyUI/commit/0e65cb9071) | Model Families |
| `comfy_extras/nodes_triposplat.py` | [kijai](https://github.com/kijai) | [`462c27fdb2`](https://github.com/Comfy-Org/ComfyUI/commit/462c27fdb2) | Model Families |
| `comfy_extras/nodes_ultratex.py` | [kijai](https://github.com/kijai) | [`61e524bdba`](https://github.com/Comfy-Org/ComfyUI/commit/61e524bdba) | Model Families |
| `comfy_extras/nodes_upscale_model.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`905857edd8`](https://github.com/Comfy-Org/ComfyUI/commit/905857edd8) | Media |
| `comfy_extras/nodes_video.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`0d4d9222c6`](https://github.com/Comfy-Org/ComfyUI/commit/0d4d9222c6) | Media |
| `comfy_extras/nodes_video_deflicker.py` | [kijai](https://github.com/kijai) | [`ba546e921c`](https://github.com/Comfy-Org/ComfyUI/commit/ba546e921c) | Media |
| `comfy_extras/nodes_video_model.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`42dfae6331`](https://github.com/Comfy-Org/ComfyUI/commit/42dfae6331) | Core, Model Families |
| `comfy_extras/nodes_void.py` | [Talmaj](https://github.com/Talmaj) | [`78b3096bf3`](https://github.com/Comfy-Org/ComfyUI/commit/78b3096bf3) | Media, Model Families |
| `comfy_extras/nodes_wan.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`4ced06b879`](https://github.com/Comfy-Org/ComfyUI/commit/4ced06b879) | Core, Model Families |
| `comfy_extras/nodes_wandancer.py` | [kijai](https://github.com/kijai) | [`3200f28e3a`](https://github.com/Comfy-Org/ComfyUI/commit/3200f28e3a) | Model Families |
| `comfy_extras/nodes_wanmove.py` | [kijai](https://github.com/kijai) | [`982876d59a`](https://github.com/Comfy-Org/ComfyUI/commit/982876d59a) | Model Families |
| `comfy_extras/nodes_webcam.py` | [pythongosssss](https://github.com/pythongosssss) | [`91590adf04`](https://github.com/Comfy-Org/ComfyUI/commit/91590adf04) | Media |
| `comfy_extras/nodes_wevisone.py` | [kijai](https://github.com/kijai) | [`540a82ee72`](https://github.com/Comfy-Org/ComfyUI/commit/540a82ee72) | Model Families |
| `comfy_extras/nodes_yue2.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`b058ec6528`](https://github.com/Comfy-Org/ComfyUI/commit/b058ec6528) | Model Families |
| `comfy_extras/nodes_zimage.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`2108167f9f`](https://github.com/Comfy-Org/ComfyUI/commit/2108167f9f) | Model Families |
| `nodes.py` | [comfyanonymous](https://github.com/comfyanonymous) | [`220afe3310`](https://github.com/Comfy-Org/ComfyUI/commit/220afe3310) | Core, Media, Model Families, Utilities |

## KJNodes

[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) was created by
[kijai](https://github.com/kijai). Workflow import rules here name 95 of its
nodes. 92 of them map onto the 53 nodes below.

### Core

| Dinkster node | KJNodes nodes that map onto it |
| --- | --- |
| Apply Style Model | `StyleModelApplyAdvanced` |
| CFG Guider | `ScheduledCFGGuidance` |
| CFG Zero Star | `CFGZeroStarAndInit` |
| Conditioning (Combine) | `ConditioningMultiCombine` |
| Conditioning Branches Set Properties | `ConditioningSetMaskAndCombine`, `ConditioningSetMaskAndCombine3`, `ConditioningSetMaskAndCombine4`, `ConditioningSetMaskAndCombine5` |
| Context Windows (Manual) | `ContextWindowsVisualizerKJ` |
| Differential Diffusion | `DifferentialDiffusionAdvanced` |
| Empty Latent Image | `EmptyLatentImageCustomPresets`, `EmptyLatentImagePresets` |
| Flip Sigmas | `FlipSigmasAdjusted` |
| Latent Info | `GetLatentSizeAndCount` |
| Load Checkpoint | `CheckpointLoaderKJ` |
| Load Diffusion Model | `DiffusionModelLoaderKJ` |
| Load LoRA (Model) | `DiTBlockLoraLoader`, `LTX2LoraLoaderAdvanced` |
| Load VAE | `VAELoaderKJ` |
| Manual Sigmas | `CustomSigmas` |
| Model Save | `ModelSaveKJ` |
| Pick from Latent Batch | `GetLatentsFromBatchIndexed` |
| Set Union ControlNet Type | `SetShakkerLabsUnionControlNetType` |
| Torch Compile Model | `TorchCompileModelAdvanced`, `TorchCompileModelFluxAdvancedV2`, `TorchCompileModelQwenImage`, `TorchCompileModelWanVideoV2` |

### Media

| Dinkster node | KJNodes nodes that map onto it |
| --- | --- |
| Add Noise to Image | `ImageNoiseAugmentation` |
| Adjust Mask | `BlockifyMask`, `GrowMaskWithBlur`, `RoundMask` |
| Batch | `ImageBatchMulti`, `MaskBatchMulti` |
| Compare | `ImageCompareKJ` |
| Composite Images | `DrawMaskOnImage` |
| Convert Image Color Space | `HDRPreviewKJ` |
| Create Mask | `CreateGradientMask`, `CreateTextMask`, `FloatToMask` |
| Crop | `BatchCropFromMask`, `BatchCropFromMaskAdvanced`, `ImageCropByMask` |
| Edit Batch | `FilterZeroMasksAndCorrespondingImages`, `ImageBatchRepeatInterleaving`, `InsertImageBatchByIndexes`, `InsertImagesToBatchIndexed`, `PadImageBatchInterleaved`, `ReverseImageBatch`, `ShuffleImageBatch` |
| Image Info | `GetImageSizeAndCount`, `GetMaskSizeAndCount` |
| Join Audio | `AudioConcatenate` |
| Pad | `ImagePadForOutpaintMasked`, `ImagePadForOutpaintTargetSize` |
| Paste Back | `BatchUncrop`, `BatchUncropAdvanced`, `ImageUncropByMask` |
| Pick from Batch | `GetImageRangeFromBatch`, `GetImagesFromBatchIndexed`, `RandomImageFromBatch` |
| Region Information | `BboxToInt` |
| Resize | `ResizeMask` |
| Save Image | `SaveImageKJ`, `SaveImageWithAlpha` |
| Sharpen Image | `ImageSharpenKJ` |
| Stitch | `ImageConcanate`, `ImageConcatMulti`, `ImageGridComposite2x2`, `ImageGridComposite3x3` |
| Transfer Color | `ColorMatch`, `ColorMatchV2` |
| Transform | `OffsetMask` |
| Upscale Image (using Model) | `ImageUpscaleWithModelBatched` |
| Webcam Capture | `WebcamCaptureCV2` |

### Utilities

| Dinkster node | KJNodes nodes that map onto it |
| --- | --- |
| Boolean | `BOOLConstant` |
| Concatenate Text | `JoinStrings` |
| Create List | `AppendStringsToList`, `ImageTensorList` |
| Float | `FloatConstant` |
| Format Text | `SomethingToString` |
| Int | `INTConstant` |
| Math Expression | `SimpleCalculatorKJ`, `_IntOperations` |
| Preview | `FastPreview`, `FastPreviewBatch`, `ImageAndMaskPreview`, `PreviewImageOrMask` |
| Save Text | `SaveStringKJ` |
| Switch | `LazySwitchKJ`, `_ConditionalSelect` |
| Text | `StringConstant`, `StringConstantMultiline` |

The other three have no node of their own. The `TensorLoopOpen` and
`TensorLoopClose` pair opens as a Repeat frame with ordinary value nodes, and
`Sleep` is removed with its wires joined. Utilities carries both rules.

## Video Helper Suite

[ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
is by Austin Mroz, who authored most of its commits, with Jedrzej Kosinski,
kijai and other contributors. Workflow import rules here name 36 of its nodes. 33 of them map
onto the 18 nodes below. A [folder-loader test](packages/dinkster-nodes-media/tests/test_image_files.py)
in Media compares against output recorded from Video Helper Suite commit
`775ae691`.

### Core

| Dinkster node | Video Helper Suite nodes that map onto it |
| --- | --- |
| Batch Latents | `VHS_MergeLatents` |
| Latent Info | `VHS_GetLatentCount` |
| Pick from Latent Batch | `VHS_SelectEveryNthLatent`, `VHS_SelectLatents` |
| Repeat Latent Batch | `VHS_DuplicateLatents` |
| Split Latent Batch | `VHS_SplitLatents` |
| VAE Decode | `VHS_VAEDecodeBatched` |
| VAE Encode | `VHS_VAEEncodeBatched` |

### Media

| Dinkster node | Video Helper Suite nodes that map onto it |
| --- | --- |
| Batch | `VHS_MergeImages`, `VHS_MergeMasks` |
| Edit Batch | `VHS_DuplicateImages`, `VHS_DuplicateMasks` |
| Image Info | `VHS_GetImageCount`, `VHS_GetMaskCount` |
| Load Audio | `VHS_LoadAudio`, `VHS_LoadAudioUpload` |
| Load Image | `VHS_LoadImagePath` |
| Load Images | `VHS_LoadImages`, `VHS_LoadImagesPath` |
| Load Video | `VHS_LoadVideo`, `VHS_LoadVideoFFmpeg`, `VHS_LoadVideoFFmpegPath`, `VHS_LoadVideoPath` |
| Pick from Batch | `VHS_SelectEveryNthImage`, `VHS_SelectEveryNthMask`, `VHS_SelectImages`, `VHS_SelectMasks` |
| Save Video | `VHS_VideoCombine` |
| Split Batch | `VHS_SplitImages`, `VHS_SplitMasks` |
| Video Info | `VHS_VideoInfo`, `VHS_VideoInfoLoaded`, `VHS_VideoInfoSource` |

The other three are converters: `VHS_Unbatch`, `VHS_AudioToVHSAudio` and
`VHS_VHSAudioToAudio`. Utilities removes them when a workflow opens and joins
their wires.

## ComfyUI-GGUF

[ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) was created by
[city96](https://github.com/city96). Its six loader nodes map onto Core nodes.

| Dinkster node | ComfyUI-GGUF nodes that map onto it |
| --- | --- |
| Load CLIP | `CLIPLoaderGGUF`, `DualCLIPLoaderGGUF`, `QuadrupleCLIPLoaderGGUF`, `TripleCLIPLoaderGGUF` |
| Load Diffusion Model | `UnetLoaderGGUF`, `UnetLoaderGGUFAdvanced` |

## Nvidia RTX Nodes for ComfyUI

[Nvidia RTX Nodes for ComfyUI](https://github.com/Comfy-Org/Nvidia_RTX_Nodes_ComfyUI)
is by Comfy-Org. The [NVIDIA RTX pack](packages/dinkster-nodes-nvidia-rtx/)
adapts it at commit [`38d790de`](https://github.com/Comfy-Org/Nvidia_RTX_Nodes_ComfyUI/commit/38d790ded00650681fa3645362efe28c8560cf40)
and keeps its [LICENSE](packages/dinkster-nodes-nvidia-rtx/LICENSE) and
[NOTICE](packages/dinkster-nodes-nvidia-rtx/NOTICE).

| Dinkster node | Original nodes that map onto it |
| --- | --- |
| RTX Video Frame Generation | `RTXVideoFrameGeneration` |
| RTX Video HDR | `RTXTrueHDR` |
| RTX Video Super Resolution | `RTXVideoSuperResolution` |

## Other projects

- [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux)
  by [Fannovel16](https://github.com/Fannovel16). The Media pack's pose nodes
  read and write the OpenPose-style JSON it produces. Reference values
  generated with its commit `59b1fc41` are kept for
  [preprocessor](tests/goldens/preprocessors_controlnet_aux_59b1fc4.json) and
  [hint resize](tests/goldens/hint_resize_controlnet_aux_59b1fc4.json) tests.
- [ComfyUI-TiledDiffusion](https://github.com/shiimizu/ComfyUI-TiledDiffusion)
  by [shiimizu](https://github.com/shiimizu). One
  [window sampling record](tests/goldens/inference_parity/records/w0-flux-window-comparison/receipt.json)
  uses its commit `a155b1ba` as a comparison reference.
