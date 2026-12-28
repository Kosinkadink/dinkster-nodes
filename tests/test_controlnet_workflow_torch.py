"""A discovered Qwen asset runs through ordinary ControlNet workflow ports."""

from __future__ import annotations

import pytest
import torch
from dinkster_api.v1 import NodeSchema, Output, initialize_inference_process
from dinkster_assets import LocalAssetLibrary
from dinkster_conditioning.controlnet import ControlNetApplyAdvanced
from dinkster_graph import Graph, GraphNode, Link, validate
from dinkster_library.model_folders import model_mounts
from dinkster_models.model_file_loaders import ControlNetLoader
from dinkster_pack_helpers.declaration_types import CONDITIONING, IMAGE, MASK, VAE
from dinkster_schema.nest import nest_inputs
from safetensors.torch import save_file


class ImageVAE:
    def spacial_compression_encode(self):
        return 1

    def encode(self, image):
        return image.mean(dim=-1).unsqueeze(1).unsqueeze(2).repeat(1, 16, 1, 1, 1)


@torch.inference_mode()
def test_discovered_qwen_controlnet_loads_applies_and_schedules_without_model_patch(tmp_path):
    initialize_inference_process()
    from dinkster_inference import ops
    from dinkster_inference.controlnet_patches import QwenDiffSynthControl
    from dinkster_inference.ldm.qwen_image.diffsynth import QwenImageBlockWiseControlNet

    root = tmp_path / "models"
    folder = root / "controlnet"
    folder.mkdir(parents=True)
    model = QwenImageBlockWiseControlNet(
        additional_in_dim=4,
        num_layers=2,
        dim=8,
        device="cpu",
        dtype=torch.float32,
        operations=ops.manual_cast,
    )
    generator = torch.Generator().manual_seed(2374)
    for parameter in model.parameters():
        parameter.data.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    save_file(model.state_dict(), folder / "qwen-diffsynth.safetensors")
    mounts = model_mounts("local", root, "")
    _, discovered, kind, _ = next(mount for mount in mounts if mount[2] == "model/controlnet")
    assert discovered == folder and kind == ControlNetLoader.schema().inputs[0].widget.kind
    library = LocalAssetLibrary(discovered, namespace="controlnet")
    assert library.scan() == 1
    asset = library.ref("controlnet/qwen-diffsynth.safetensors")
    loaded = ControlNetLoader.execute(control_net_name=asset)["CONTROL_NET"]
    assert isinstance(loaded, QwenDiffSynthControl)

    source = NodeSchema(
        node_type="test.sources",
        body=tuple(
            Output(name, kind)
            for name, kind in (
                ("positive", CONDITIONING),
                ("negative", CONDITIONING),
                ("image", IMAGE),
                ("source_mask", MASK),
                ("vae", VAE),
            )
        ),
    )
    schema = ControlNetApplyAdvanced.schema()
    inputs = {
        **{
            name: Link("source", name)
            for name in ("positive", "negative", "image", "source_mask", "vae")
        },
        "control_net": Link("load", "CONTROL_NET"),
        "strength": 0.8,
        "start_percent": 0.0,
        "end_percent": 0.75,
        "keyframes.keyframe_0.start_percent": 0.0,
        "keyframes.keyframe_0.strength": 0.25,
        "keyframes.keyframe_0.input": [0.5, 1.5],
        "keyframes.keyframe_1.start_percent": 0.5,
        "keyframes.keyframe_1.strength": 0.75,
        "keyframes.keyframe_1.input": [2.0, 0.25],
    }
    graph = Graph(
        {
            "source": GraphNode(source.node_type),
            "load": GraphNode(ControlNetLoader.schema().node_type, {"control_net_name": asset}),
            "apply": GraphNode(schema.node_type, inputs),
        }
    )
    schemas = {s.node_type: s for s in (source, ControlNetLoader.schema(), schema)}
    assert not [
        problem for problem in validate(graph, schemas, ["apply"]) if problem.severity == "error"
    ]

    image = torch.linspace(0, 1, 48).reshape(1, 4, 4, 3)
    mask = torch.tensor([[[0.0, 1.0], [0.25, 0.75]]])
    positive, negative = [["positive", {}]], [["negative", {}]]
    resolved = {
        **inputs,
        "positive": positive,
        "negative": negative,
        "image": image,
        "source_mask": mask,
        "vae": ImageVAE(),
        "control_net": loaded,
    }
    arguments = nest_inputs(schema.body, resolved, {"keyframes": ("keyframe_0", "keyframe_1")}, {})
    result = ControlNetApplyAdvanced.execute(**arguments)
    control = result["positive"][0][1]["control"]
    assert control is result["negative"][0][1]["control"]
    assert loaded.source_mask is None and not loaded.keyframes
    assert positive == [["positive", {}]] and negative == [["negative", {}]]
    torch.testing.assert_close(control.source_mask, mask)
    control.pre_run(None, lambda percent: 1 - percent)
    latent = ImageVAE().encode(image)
    resized = torch.nn.functional.interpolate(
        mask.unsqueeze(1), size=(4, 4), mode="bilinear", align_corners=False
    )
    encoded = model.process_input_latent_image(torch.cat((latent, resized.unsqueeze(2)), dim=1))
    activations = torch.linspace(-0.7, 0.4, 40).reshape(1, 5, 8)
    for timestep, strength in ((1.0, 0.1), (0.75, 0.1), (0.5, 1.2), (0.25, 1.2), (0.24, None)):
        options = {}
        control.get_control(torch.zeros(1, 16, 1, 4, 4), torch.tensor([timestep]), {}, 1, options)
        if strength is None:
            assert "patches" not in options
            continue
        actual = options["patches"]["double_block"][0](
            {"img": activations.clone(), "block_index": 0}
        )["img"]
        expected = activations.clone()
        expected[:, :4] += model.control_block(activations[:, :4], encoded, 0) * strength
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_zimage_asset_uses_shared_apply_and_validates_sources_before_forward(tmp_path):
    initialize_inference_process()
    from dinkster_inference import ops
    from dinkster_inference.controlnet import ControlNet
    from dinkster_inference.ldm.lumina.controlnet import ZImage_Control

    class ZVAE(ImageVAE):
        def encode(self, image):
            return super().encode(image).squeeze(2)

    standard = ControlNet(torch.nn.Identity(), load_device=torch.device("cpu"))
    model = ZImage_Control(
        dim=256,
        n_heads=32,
        n_kv_heads=32,
        multiple_of=8,
        ffn_dim_multiplier=1,
        n_control_layers=3,
        additional_in_dim=17,
        refiner_control=True,
        device="cpu",
        dtype=torch.float32,
        operations=ops.manual_cast,
    )
    generator = torch.Generator().manual_seed(2378)
    for parameter in model.parameters():
        parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    save_file(model.state_dict(), tmp_path / "zimage.safetensors")
    library = LocalAssetLibrary(tmp_path, namespace="controlnet")
    library.scan()
    loaded = ControlNetLoader.execute(
        control_net_name=library.ref("controlnet/zimage.safetensors")
    )["CONTROL_NET"]
    image = torch.linspace(0, 1, 48).reshape(1, 4, 4, 3)
    mask = torch.tensor([[[0.0, 1.0, 0.0, 1.0]]]).expand(1, 4, 4)
    conditioning = [["text", {}]]
    arguments = dict(
        positive=conditioning,
        negative=conditioning,
        control_net=loaded,
        inpaint_image=image,
        source_mask=mask,
        vae=ZVAE(),
    )
    result = ControlNetApplyAdvanced.execute(**arguments)
    control = result["positive"][0][1]["control"]
    assert control is result["negative"][0][1]["control"]
    assert control.cond_hint_original is None and loaded.inpaint_image is None
    torch.testing.assert_close(control.source_mask, mask)
    control.pre_run(None, lambda p: 1 - p)
    options = {}
    control.get_control(torch.zeros(1, 16, 4, 4), torch.tensor([0.5]), {}, 1, options)
    assert len(options["patches"]["double_block"]) == 1
    for changes, match in (
        ({"vae": None}, "VAE"),
        ({"inpaint_image": None}, "guide image"),
        ({"control_net": standard}, "inpaint images"),
    ):
        with pytest.raises(ValueError, match=match):
            ControlNetApplyAdvanced.execute(**{**arguments, **changes})
    ordinary = ControlNetApplyAdvanced.execute(
        positive=conditioning, negative=conditioning, control_net=standard, image=image
    )
    torch.testing.assert_close(
        ordinary["positive"][0][1]["control"].cond_hint_original, image.movedim(-1, 1)
    )
