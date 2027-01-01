"""CPU contracts for portable Wan camera and audio encoder values."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
import torch
from dinkster_api.v1 import (
    AUDIO_ENCODER_OUTPUT_TYPE,
    WAN_CAMERA_EMBEDDING_TYPE,
    Record,
    TypeExpr,
    TypeRegistry,
    initialize_inference_process,
    materialize_latent,
)
from dinkster_core.latent.image_dimensions import GetLatentSize
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_model_families.wan import register_types
from dinkster_model_families.wan.wan22_latent import Wan22ImageToVideoLatent
from dinkster_model_families.wan.wan_animate import WanAnimate2ToVideo, WanAnimateToVideo
from dinkster_model_families.wan.wan_camera_conditioning import WanCameraImageToVideo
from dinkster_model_families.wan.wan_control_conditioning import (
    WanFunControlToVideo,
    WanPhantomSubjectToVideo,
    WanVaceToVideo,
)
from dinkster_model_families.wan.wan_image_conditioning import (
    WanFirstLastFrameToVideo,
    WanImageToVideo,
)
from dinkster_model_families.wan.wan_infinite_talk import WanInfiniteTalkToVideo
from dinkster_model_families.wan.wan_move_conditioning import WanMoveTrackToVideo
from dinkster_model_families.wan.wan_scail_conditioning import WanSCAILToVideo
from dinkster_model_families.wan.wan_sound import (
    WanHuMoImageToVideo,
    WanSoundImageToVideo,
    WanSoundImageToVideoExtend,
)
from dinkster_model_families.wan.wan_track_conditioning import WanTrackToVideo
from dinkster_model_families.wan.wandancer_video import WanDancerVideo

_CAMERA = TypeExpr.concrete(WAN_CAMERA_EMBEDDING_TYPE)
_AUDIO_ENCODER_OUTPUT = TypeExpr.concrete(AUDIO_ENCODER_OUTPUT_TYPE)


def test_wan_video_latents_report_representable_frames_without_a_vae() -> None:
    for node, inputs, output in (
        (WanImageToVideo, {"positive": [], "negative": []}, "latent"),
        (WanCameraImageToVideo, {"positive": [], "negative": []}, "latent"),
        (Wan22ImageToVideoLatent, {}, "LATENT"),
        (WanFunControlToVideo, {"positive": [], "negative": []}, "latent"),
        (WanPhantomSubjectToVideo, {"positive": [], "negative": []}, "latent"),
        (
            WanTrackToVideo,
            {
                "positive": [],
                "negative": [],
                "tracks": '[[{"x": 2, "y": 3}, {"x": 5, "y": 7}]]',
                "temperature": 220.0,
                "topk": 2,
            },
            "latent",
        ),
        (
            WanSCAILToVideo,
            {
                "positive": [],
                "negative": [],
                "pose_strength": 1.0,
                "pose_start": 0.0,
                "pose_end": 1.0,
                "video_frame_offset": 0,
                "previous_frame_count": 5,
            },
            "latent",
        ),
    ):
        for requested, represented in ((1, 1), (5, 5), (6, 5), (9, 9)):
            latent = node.execute(
                vae=None, width=96, height=64, length=requested, batch_size=1, **inputs
            )[output]
            info = GetLatentSize.execute(latent=latent)
            assert info["pixel_width"] == 96 and info["pixel_height"] == 64
            assert info["picture_frames"] == represented
            assert latent["description"] == {
                "kind": "video",
                "temporal": {"axis": 2, "first": 1, "stride": 4},
            }


def test_wan_sound_outputs_report_the_new_segment_picture_count() -> None:
    previous = {"samples": torch.ones(2, 16, 3, 4, 6)}
    for node, inputs in (
        (WanSoundImageToVideo, {"width": 48, "height": 32, "batch_size": 2}),
        (WanHuMoImageToVideo, {"width": 48, "height": 32, "batch_size": 2}),
        (WanSoundImageToVideoExtend, {"video_latent": previous}),
    ):
        for requested, represented in ((1, 1), (5, 5), (6, 5), (9, 9)):
            result = node.execute(positive=[], negative=[], vae=None, length=requested, **inputs)
            info = GetLatentSize.execute(latent=result["latent"])
            assert info["picture_frames"] == represented
            assert info["frames"] == (represented - 1) // 4 + 1
            assert info["batch_size"] == 2
            assert (info["pixel_width"], info["pixel_height"]) == (48, 32)


def test_wan_motion_producers_report_output_pictures_without_start_images() -> None:
    for node, inputs in (
        (WanMoveTrackToVideo, {"batch_size": 2, "strength": 0.7}),
        (WanDancerVideo, {}),
    ):
        for requested, represented in ((1, 1), (5, 5), (6, 5), (9, 9)):
            result = node.execute(
                positive=[], negative=[], vae=None, width=80, height=48, length=requested, **inputs
            )
            info = GetLatentSize.execute(latent=result["latent"])
            assert info["picture_frames"] == represented
            assert info["frames"] == (represented - 1) // 4 + 1
            assert info["batch_size"] == (2 if node is WanMoveTrackToVideo else 1)
            assert (info["pixel_width"], info["pixel_height"]) == (80, 48)


def test_wan_reference_cells_do_not_increase_output_picture_counts() -> None:
    initialize_inference_process()
    from dinkster_inference import ops
    from dinkster_inference.ldm.wan.model_multitalk import MultiTalkAudioProjModel
    from dinkster_inference.model_patcher import CoreModelPatcher
    from dinkster_inference.sd import VAE

    vae = VAE(
        sd={},
        config={
            "params": {
                "ddconfig": {
                    "double_z": True,
                    "z_channels": 16,
                    "resolution": 32,
                    "in_channels": 3,
                    "out_ch": 3,
                    "ch": 32,
                    "ch_mult": [1, 1, 1, 1],
                    "num_res_blocks": 1,
                    "attn_resolutions": [],
                    "conv3d": True,
                    "time_compress": 4,
                },
                "embed_dim": 16,
            }
        },
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    vae.latent_dim = 3
    vae.latent_channels = 16
    with torch.no_grad():
        for parameter in vae.first_stage_model.parameters():
            parameter.fill_(0.01)
    reference = torch.linspace(0, 1, 5 * 32 * 48 * 3).reshape(5, 32, 48, 3)
    for node, inputs, reference_cells in (
        (WanVaceToVideo, {"strength": 0.7}, 0),
        (WanVaceToVideo, {"strength": 0.7, "reference_image": reference}, 1),
        (
            WanAnimateToVideo,
            {
                "continue_motion_max_frames": 5,
                "video_frame_offset": 0,
                "reference_image": reference,
            },
            2,
        ),
        (WanAnimate2ToVideo, {"video_frame_offset": 0, "reference_image": reference}, 1),
    ):
        result = node.execute(
            positive=[], negative=[], vae=vae, width=48, height=32, length=9, batch_size=2, **inputs
        )
        latent = result["latent"]
        info = GetLatentSize.execute(latent=latent)
        assert info["picture_frames"] == 9
        assert info["frames"] == 3 + reference_cells
        assert info["batch_size"] == 2
        assert (info["pixel_width"], info["pixel_height"]) == (48, 32)
        assert result["trim_latent"] == reference_cells
        temporal = latent["description"]["temporal"]
        if reference_cells:
            assert temporal["sizes"] == [0] * reference_cells + [1, 4, 4]

    from dinkster_inference.clip_vision import Output

    vision = Output()
    vision.penultimate_hidden_states = torch.arange(24).reshape(1, 3, 8).float()
    source_values = {
        "positive": [[torch.ones(1, 2, 8), {"kept": "positive"}]],
        "negative": [[torch.zeros(1, 2, 8), {"kept": "negative"}]],
        "vae": vae,
        "clip_vision_output": vision,
        "start_image": reference[:2],
        "end_image": reference[-1:],
    }
    schema = WanFirstLastFrameToVideo.schema()
    for source in ("WanFunInpaintToVideo", "dinkster.wan.wan_fun_inpaint_to_video"):
        for populated in (False, True):
            names = ("positive", "negative", "vae", "clip_vision_output")
            if populated:
                names += ("start_image", "end_image")
            graph = Graph(
                nodes={
                    "inpaint": GraphNode(
                        source,
                        {
                            **{name: Link("source", name) for name in names},
                            "width": 48,
                            "height": 32,
                            "length": 9,
                            "batch_size": 2,
                        },
                    ),
                    "consumer": GraphNode(
                        "consumer",
                        {
                            name: Link("inpaint", name)
                            for name in ("positive", "negative", "latent")
                        },
                    ),
                }
            )
            migrated = migrate_node_replacements(graph, {schema.node_type: schema})
            assert migrated.nodes["consumer"] == graph.nodes["consumer"]
            assert migrated.nodes["inpaint"].inputs["clip_vision_start_image"] == Link(
                "source", "clip_vision_output"
            )
            inputs = {
                name: source_values[value.output_id] if isinstance(value, Link) else value
                for name, value in migrated.nodes["inpaint"].inputs.items()
            }
            result = WanFirstLastFrameToVideo.execute(**inputs)
            image = torch.full((9, 32, 48, 3), 0.5)
            mask = torch.ones(1, 4, 3, 4, 6)
            if populated:
                image[:2] = reference[:2]
                image[-1:] = reference[-1:]
                mask[:, :, 0] = 0
                mask[:, 0, 1] = 0
                mask[:, 3, 2] = 0
            for name in ("positive", "negative"):
                metadata = result[name][0][1]
                assert metadata["kept"] == name
                torch.testing.assert_close(
                    metadata["concat_latent_image"], vae.encode(image), rtol=0, atol=0
                )
                torch.testing.assert_close(metadata["concat_mask"], mask, rtol=0, atol=0)
                torch.testing.assert_close(
                    metadata["clip_vision_output"].penultimate_hidden_states,
                    vision.penultimate_hidden_states,
                    rtol=0,
                    atol=0,
                )
            assert result["latent"]["samples"].shape == (2, 16, 3, 4, 6)

    model = CoreModelPatcher(torch.nn.Identity(), torch.device("cpu"), torch.device("cpu"))
    projection = torch.nn.Module()
    projection.add_module(
        "audio_proj",
        MultiTalkAudioProjModel(
            seq_len_vf=8,
            blocks=2,
            channels=4,
            intermediate_dim=8,
            out_dim=4,
            context_tokens=2,
            operations=ops.manual_cast,
        ),
    )
    with torch.no_grad():
        for parameter in projection.parameters():
            parameter.fill_(0.01)
    model_patch = CoreModelPatcher(projection, torch.device("cpu"), torch.device("cpu"))
    audio = {"encoded_audio_all_layers": [torch.ones(1, 18, 4) * i for i in range(3)]}
    for requested in (5, 9):
        result = WanInfiniteTalkToVideo.execute(
            mode=Record("single_speaker", {}),
            model=model,
            model_patch=model_patch,
            positive=[],
            negative=[],
            vae=vae,
            width=48,
            height=32,
            length=requested,
            audio_encoder_output_1=audio,
            motion_frame_count=5,
            start_image=reference[:1],
        )
        info = GetLatentSize.execute(latent=result["latent"])
        assert (info["picture_frames"], info["frames"], info["batch_size"]) == (
            requested,
            2 if requested == 5 else 3,
            1,
        )
        assert (info["pixel_width"], info["pixel_height"]) == (48, 32)
        assert result["trim_image"] == 0


def _tensor_bytes(value: torch.Tensor) -> bytes:
    return bytes(value.contiguous().reshape(-1).view(torch.uint8).tolist())


def _assert_tensor(actual: object, expected: torch.Tensor) -> None:
    assert type(actual) is torch.Tensor
    assert actual.dtype is expected.dtype
    assert actual.shape == expected.shape
    assert actual.device.type == "cpu"
    assert _tensor_bytes(actual) == _tensor_bytes(expected)


def _camera() -> torch.Tensor:
    return torch.arange(30, dtype=torch.float16).reshape(3, 2, 5).transpose(0, 2)


def _audio(layers_as_tuple: bool) -> dict[str, object]:
    layers: list[torch.Tensor] = [
        torch.arange(30, dtype=torch.float32).reshape(2, 3, 5).transpose(0, 2),
        torch.empty((2, 0, 3), dtype=torch.float16),
    ]
    return {
        "encoded_audio": torch.arange(42, dtype=torch.float32).reshape(2, 3, 7).transpose(0, 2),
        "encoded_audio_all_layers": tuple(layers) if layers_as_tuple else layers,
        "audio_samples": 16001,
        "sample_rate": 16000,
        "metadata": {"source": "cpu", "normalized": False},
    }


def _assert_audio(actual: object, expected: Mapping[str, object]) -> None:
    assert type(actual) is dict
    assert set(actual) == set(expected)
    _assert_tensor(actual["encoded_audio"], expected["encoded_audio"])
    actual_layers = actual["encoded_audio_all_layers"]
    expected_layers = expected["encoded_audio_all_layers"]
    assert type(actual_layers) is type(expected_layers)
    assert len(actual_layers) == len(expected_layers)
    for received, source in zip(actual_layers, expected_layers, strict=True):
        _assert_tensor(received, source)
    assert actual["audio_samples"] == expected["audio_samples"]
    assert type(actual["audio_samples"]) is int
    assert actual["sample_rate"] == expected["sample_rate"]
    assert actual["metadata"] == expected["metadata"]


@pytest.mark.parametrize("layers_as_tuple", (False, True))
def test_wan_portable_value_codecs_preserve_cpu_tensors_and_source_storage(
    layers_as_tuple: bool,
) -> None:
    registry = TypeRegistry()
    registered = register_types(registry)
    assert registry.spec(WAN_CAMERA_EMBEDDING_TYPE) in registered
    assert registry.spec(AUDIO_ENCODER_OUTPUT_TYPE) not in registered
    assert registry.spec(AUDIO_ENCODER_OUTPUT_TYPE).encode is not None
    assert register_types(registry) == registered

    camera = _camera()
    audio = _audio(layers_as_tuple)
    source_storages = (
        camera.untyped_storage().data_ptr(),
        audio["encoded_audio"].untyped_storage().data_ptr(),
        *(layer.untyped_storage().data_ptr() for layer in audio["encoded_audio_all_layers"]),
    )

    camera_spec = registry.spec(WAN_CAMERA_EMBEDDING_TYPE)
    audio_spec = registry.spec(AUDIO_ENCODER_OUTPUT_TYPE)
    decoded_camera = camera_spec.decode(camera_spec.encode(camera))
    decoded_audio = audio_spec.decode(audio_spec.encode(audio))
    materialized_camera = materialize_latent(decoded_camera)
    materialized_audio = materialize_latent(decoded_audio)

    _assert_tensor(materialized_camera, camera)
    _assert_audio(materialized_audio, audio)
    assert camera_spec.fingerprint is not None
    assert audio_spec.fingerprint is not None
    assert camera_spec.fingerprint(camera) == camera_spec.fingerprint(decoded_camera)
    assert audio_spec.fingerprint(audio) == audio_spec.fingerprint(decoded_audio)
    assert materialize_latent(camera) is camera
    assert materialize_latent(audio) is audio
    assert source_storages == (
        camera.untyped_storage().data_ptr(),
        audio["encoded_audio"].untyped_storage().data_ptr(),
        *(layer.untyped_storage().data_ptr() for layer in audio["encoded_audio_all_layers"]),
    )
    _assert_tensor(camera, _camera())
    _assert_audio(audio, _audio(layers_as_tuple))
