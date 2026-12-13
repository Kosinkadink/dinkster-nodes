"""CPU video latent creation, transforms, and ordinary pack execution."""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from dinkster_api.v1 import (
    CORE_STRING,
    LATENT_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    materialize_latent,
)
from dinkster_graph import Graph, GraphNode, Link
from dinkster_inference_wire.latents import MultiStreamLatent
from dinkster_latent.video_latent_ops import (
    NormalizeVideoLatentStart,
    TrimVideoLatent,
)
from dinkster_ltx.video_latent_ops import LTXVFreezeLatent

from dinkster.compose import PackSpec, ServingComposer, _installed_pack_spec


def test_named_picture_conditioning_reports_pixels_without_an_info_vae() -> None:
    from dinkster_api.v1 import Item, Members, initialize_inference_process
    from dinkster_latent.image_dimensions import GetLatentSize
    from dinkster_minimax.image_conditioning import PH3ImageConditioning
    from dinkster_misc_models.fibo2_encoders import TextEncodeFibo2
    from dinkster_misc_models.mage_image_encoders import TextEncodeMageFlowEdit
    from dinkster_qwen.qwen_image_encoders import TextEncodeQwenImage21

    initialize_inference_process()
    from dinkster_inference.sd import CLIP
    from dinkster_inference.sd1_clip import SD1ClipModel, SD1Tokenizer
    from dinkster_inference.supported_models_base import ClipTarget

    clip = CLIP(
        ClipTarget(SD1Tokenizer, SD1ClipModel),
        model_options={
            "dtype": torch.float32,
            "clip_l_model_config": {
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "intermediate_size": 16,
            },
        },
    )
    with torch.no_grad():
        for parameter in clip.cond_stage_model.parameters():
            parameter.fill_(0.01)
    for width, height in ((96, 32), (32, 96)):
        for producer in (TextEncodeFibo2, TextEncodeMageFlowEdit):
            output = producer.execute(
                clip=clip,
                prompt="a blue bird",
                width=width,
                height=height,
                batch_size=2,
            )
            info = GetLatentSize.execute(latent=output["latent"])
            assert info["is_video"] is False
            assert (info["picture_frames"], info["batch_size"]) == (1, 2)
            assert (info["pixel_width"], info["pixel_height"]) == (width, height)
        qwen = TextEncodeQwenImage21.execute(
            clip=clip,
            prompt="a blue bird",
            negative_prompt="blur",
            resolution=0,
            images=Members((Item("image_1", torch.zeros(1, height, width, 3)),)),
        )
        ph3 = PH3ImageConditioning.execute(
            clip=clip, prompt="a blue bird", width=width, height=height
        )
        for latent in (qwen["latent"], ph3["LATENT"]):
            info = GetLatentSize.execute(latent=latent)
            assert info["is_video"] is False
            assert (info["picture_frames"], info["batch_size"]) == (1, 1)
            assert (info["pixel_width"], info["pixel_height"]) == (width, height)
        assert ph3["LATENT"]["samples"].roles == ("video", "audio")
        assert not ph3["LATENT"]["samples"].by_role("audio").count_nonzero()


@pytest.mark.parametrize("producer", ["svd", "sv3d"])
def test_stable_video_conditioning_reports_one_video_instead_of_a_picture_batch(
    producer: str,
) -> None:
    from dinkster_api.v1 import initialize_inference_process
    from dinkster_latent.image_dimensions import GetLatentSize
    from dinkster_sd.stable3d import SV3D_Conditioning
    from dinkster_sd.video_conditioning import SVD_img2vid_Conditioning

    initialize_inference_process()
    from dinkster_inference.clip_vision import ClipVisionModel
    from dinkster_inference.sd import VAE

    vision = ClipVisionModel(
        {
            "model_type": "clip_vision_model",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "hidden_act": "quick_gelu",
            "num_channels": 3,
            "patch_size": 8,
            "image_size": 32,
        }
    )
    vae = VAE(
        sd={},
        config={
            "params": {
                "ddconfig": {
                    "double_z": True,
                    "z_channels": 4,
                    "resolution": 32,
                    "in_channels": 3,
                    "out_ch": 3,
                    "ch": 32,
                    "ch_mult": [1, 1, 1, 1],
                    "num_res_blocks": 1,
                    "attn_resolutions": [],
                },
                "embed_dim": 4,
            }
        },
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    with torch.no_grad():
        for model in (vision.model, vae.first_stage_model):
            for parameter in model.parameters():
                parameter.fill_(0.01)
    images = torch.linspace(0, 1, 2 * 40 * 56 * 3).reshape(2, 40, 56, 3)
    for frames in (1, 5, 7):
        inputs = dict(
            clip_vision=vision,
            init_image=images,
            vae=vae,
            width=48,
            height=32,
            video_frames=frames,
        )
        if producer == "svd":
            result = SVD_img2vid_Conditioning.execute(
                **inputs, motion_bucket_id=127, fps=6, augmentation_level=0
            )
        else:
            result = SV3D_Conditioning.execute(**inputs, elevation=17.0)
        info = GetLatentSize.execute(latent=result["latent"])
        assert info["is_video"] is True
        assert (info["frames"], info["picture_frames"], info["batch_size"]) == (frames, frames, 1)
        assert (info["pixel_width"], info["pixel_height"]) == (48, 32)


def test_video_conditioning_reports_output_pictures_without_a_vae_connection() -> None:
    from dinkster_api.v1 import initialize_inference_process
    from dinkster_latent.image_dimensions import GetLatentSize
    from dinkster_misc_models.ar_video import ARVideoI2V
    from dinkster_misc_models.bernini_conditioning import BerniniConditioning
    from dinkster_misc_models.kandinsky_video import Kandinsky5ImageToVideo
    from dinkster_void.void_conditioning import VOIDInpaintConditioning

    initialize_inference_process()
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
    model = CoreModelPatcher(torch.nn.Linear(1, 1), torch.device("cpu"), torch.device("cpu"))
    images = torch.linspace(0, 1, 2 * 32 * 48 * 3).reshape(2, 32, 48, 3)
    expected_initial = vae.encode(images[:1])
    for requested, represented in ((1, 1), (5, 5), (6, 5), (9, 9), (13, 13)):
        result = ARVideoI2V.execute(
            model=model,
            vae=vae,
            start_image=images,
            width=48,
            height=32,
            length=requested,
            batch_size=2,
        )
        info = GetLatentSize.execute(latent=result["LATENT"])
        assert info["picture_frames"] == represented
        assert info["frames"] == (represented - 1) // 4 + 1
        assert info["batch_size"] == 2
        assert (info["pixel_width"], info["pixel_height"]) == (48, 32)
        initial = result["MODEL"].model_options["transformer_options"]["ar_config"][
            "initial_latent"
        ]
        torch.testing.assert_close(initial, expected_initial, rtol=0, atol=0)
        assert not result["LATENT"]["samples"].count_nonzero()
        for producer, source in (
            (Kandinsky5ImageToVideo, {"start_image": images}),
            (BerniniConditioning, {"source_video": images}),
        ):
            conditioned = producer.execute(
                positive=[[torch.ones(1, 2, 4), {}]],
                negative=[[torch.zeros(1, 2, 4), {}]],
                vae=vae,
                width=48,
                height=32,
                length=requested,
                batch_size=2,
                **source,
            )
            video_info = GetLatentSize.execute(latent=conditioned["latent"])
            assert video_info["picture_frames"] == represented
            assert video_info["batch_size"] == 2
            if producer is Kandinsky5ImageToVideo:
                clean_info = GetLatentSize.execute(latent=conditioned["cond_latent"])
                assert clean_info["is_video"] is True
                assert clean_info["picture_frames"] == 1
        inpaint = VOIDInpaintConditioning.execute(
            positive=[[torch.ones(1, 2, 4), {}]],
            negative=[[torch.zeros(1, 2, 4), {}]],
            vae=vae,
            video=images,
            quadmask=torch.linspace(0, 1, 2 * 32 * 48).reshape(2, 32, 48),
            width=48,
            height=32,
            length=requested,
            batch_size=2,
        )
        assert GetLatentSize.execute(latent=inpaint["latent"])["picture_frames"] == (
            13 if requested == 13 else 5
        )
    assert "transformer_options" not in model.model_options or (
        "ar_config" not in model.model_options["transformer_options"]
    )


def test_relay_conditioning_counts_pictures_across_irregular_keyframes() -> None:
    from dinkster_api.v1 import initialize_inference_process
    from dinkster_latent.image_dimensions import GetLatentSize
    from dinkster_wan.relay_vsr import RelayVSRConditioning

    initialize_inference_process()
    from dinkster_inference.model_patcher import CoreModelPatcher
    from dinkster_inference.supported_models import WAN22_RelayVSR

    config = WAN22_RelayVSR(
        {
            "image_model": "wan2.1",
            "model_type": "relayvsr",
            "upscale_factor": 2,
            "dim": 64,
            "ffn_dim": 128,
            "freq_dim": 16,
            "text_dim": 8,
            "text_len": 3,
            "num_heads": 1,
            "num_layers": 1,
            "in_dim": 48,
            "out_dim": 48,
        }
    )
    config.set_inference_dtype(torch.float32, None)
    model = config.get_model({}, device=torch.device("cpu"))
    model.diffusion_model.positive_conditioning.fill_(0.01)
    patcher = CoreModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    for pictures in (1, 15, 16, 17, 31, 32):
        source = torch.linspace(0, 1, pictures * 17 * 25 * 3).reshape(pictures, 17, 25, 3)
        result = RelayVSRConditioning.execute(model=patcher, images=source)
        info = GetLatentSize.execute(latent=result["latent"])
        assert info["is_video"] is True
        assert info["picture_frames"] == pictures
        assert info["batch_size"] == 1


@pytest.mark.parametrize("trim_amount", (0, 2, 5, 99))
def test_trim_video_latent_slices_only_the_temporal_axis_and_preserves_metadata(
    trim_amount: int,
) -> None:
    samples = torch.arange(2 * 3 * 5 * 7 * 11, dtype=torch.float64).reshape(2, 3, 5, 7, 11)
    noise_mask = torch.full((2, 1, 5, 1, 1), 0.75, dtype=torch.float32)
    latent = {"samples": samples, "noise_mask": noise_mask, "metadata": {"keep": [1, 2]}}
    samples_before, noise_mask_before = samples.clone(), noise_mask.clone()

    result = TrimVideoLatent.execute(samples=latent, trim_amount=trim_amount)["LATENT"]

    assert result is not latent
    assert torch.equal(result["samples"], samples[:, :, trim_amount:])
    assert result["noise_mask"] is noise_mask
    assert result["metadata"] is latent["metadata"]
    assert torch.equal(samples, samples_before)
    assert torch.equal(noise_mask, noise_mask_before)


@pytest.mark.parametrize(
    ("shape", "mask_shape"),
    (
        ((2, 3, 5, 7, 11), (2, 1, 5, 1, 1)),
        ((2, 3, 5, 11), (2, 1, 5, 1)),
    ),
)
def test_freeze_latent_replaces_the_mask_without_mutating_the_source(
    shape: tuple[int, ...], mask_shape: tuple[int, ...]
) -> None:
    samples = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)
    original_mask = torch.full(mask_shape, 0.75, dtype=torch.float64)
    latent = {"samples": samples, "noise_mask": original_mask, "metadata": {"keep": True}}
    samples_before, mask_before = samples.clone(), original_mask.clone()

    result = LTXVFreezeLatent.execute(latent=latent)["latent"]

    assert result is not latent
    assert result["samples"] is samples
    assert result["metadata"] is latent["metadata"]
    assert result["noise_mask"].shape == mask_shape
    assert result["noise_mask"].dtype == torch.float32
    assert result["noise_mask"].device == samples.device
    assert not torch.count_nonzero(result["noise_mask"])
    assert torch.equal(samples, samples_before)
    assert torch.equal(original_mask, mask_before)


@pytest.mark.parametrize("shape", ((2, 3, 5), (2, 3, 5, 7, 11, 13)))
def test_freeze_latent_rejects_unsupported_tensor_ranks(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="Expected a 4D audio or 5D video latent"):
        LTXVFreezeLatent.execute(latent={"samples": torch.zeros(shape)})


def test_freeze_latent_rejects_concatenated_av_latents() -> None:
    multistream = MultiStreamLatent[object].from_pairs(
        (("video", {"samples": torch.zeros((1, 1, 1, 1, 1))}),)
    )
    with pytest.raises(ValueError, match="plain tensor"):
        LTXVFreezeLatent.execute(latent={"samples": multistream})


def test_normalize_video_latent_start_matches_tensor_contract_and_preserves_source() -> None:
    samples = torch.arange(2 * 2 * 6 * 3 * 5, dtype=torch.float64).reshape(2, 2, 6, 3, 5)
    samples[1] = samples[1].flip(2) * -0.7 + 5.0
    latent = {
        "samples": samples,
        "noise_mask": torch.full((2, 1, 6, 1, 1), 0.25),
        "metadata": {"keep": ["value"]},
    }
    source_before = samples.clone()

    result = NormalizeVideoLatentStart.execute(
        latent=latent, start_frame_count=2, reference_frame_count=3
    )["latent"]

    assert result is not latent
    assert hashlib.sha256(result["samples"].numpy().tobytes()).hexdigest() == (
        "5f9a1a558a7d96853766b4d26f5c80e6d29f46c661c0206af975c50af0ea1b1c"
    )
    assert torch.equal(result["samples"][:, :, 2:], samples[:, :, 2:])
    assert torch.equal(samples, source_before)
    assert result["metadata"] is latent["metadata"]
    assert result["noise_mask"] is latent["noise_mask"]


def test_normalize_video_latent_start_uses_nondefault_counts() -> None:
    samples = torch.tensor([[-1, 0, 1, 2, 3, 7], [1, 2, 3, 4, 5, 9]], dtype=torch.float64).reshape(
        1, 2, 6, 1, 1
    )
    result = NormalizeVideoLatentStart.execute(
        latent={"samples": samples}, start_frame_count=4, reference_frame_count=1
    )["latent"]
    deviation = math.sqrt(2) / (math.sqrt(2) + 1e-8)
    expected = torch.tensor(
        [
            [0.35 - deviation, 1.35 - deviation, 2.35 - deviation, 3.35 - deviation, 3, 7],
            [0.35 + deviation, 1.35 + deviation, 2.35 + deviation, 3.35 + deviation, 5, 9],
        ],
        dtype=torch.float64,
    ).reshape(1, 2, 6, 1, 1)
    torch.testing.assert_close(result["samples"], expected)


def test_normalize_video_latent_start_returns_single_frame_mapping_unchanged() -> None:
    latent = {
        "samples": torch.arange(2 * 2 * 1 * 3 * 5, dtype=torch.float64).reshape(2, 2, 1, 3, 5)
    }
    result = NormalizeVideoLatentStart.execute(
        latent=latent, start_frame_count=4, reference_frame_count=5
    )["latent"]
    assert result is latent


def test_normalize_video_latent_start_keeps_empty_reference_nan_semantics() -> None:
    samples = torch.arange(2 * 2 * 3 * 3 * 5, dtype=torch.float64).reshape(2, 2, 3, 3, 5)
    result = NormalizeVideoLatentStart.execute(
        latent={"samples": samples}, start_frame_count=9, reference_frame_count=2
    )["latent"]
    assert torch.isnan(result["samples"]).all()
    assert not torch.isnan(samples).any()


class VideoLatentTransformSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="video-latent-transform-fixture.source",
            body=(
                Output("video", TypeExpr.concrete(LATENT_TYPE)),
                Output("audio", TypeExpr.concrete(LATENT_TYPE)),
                Output("normalization", TypeExpr.concrete(LATENT_TYPE)),
            ),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(
            video={
                "samples": torch.arange(2 * 3 * 5 * 7 * 11, dtype=torch.float64).reshape(
                    2, 3, 5, 7, 11
                ),
                "noise_mask": torch.full((2, 1, 5, 1, 1), 0.75),
                "metadata": "video",
            },
            audio={
                "samples": torch.arange(2 * 3 * 5 * 11, dtype=torch.float64).reshape(2, 3, 5, 11),
                "noise_mask": torch.full((2, 1, 5, 1), 0.75),
                "metadata": "audio",
            },
            normalization={
                "samples": torch.cat(
                    (
                        torch.arange(2 * 2 * 6 * 3 * 5, dtype=torch.float64).reshape(2, 2, 6, 3, 5)[
                            :1
                        ],
                        torch.arange(2 * 2 * 6 * 3 * 5, dtype=torch.float64)
                        .reshape(2, 2, 6, 3, 5)[1:]
                        .flip(3)
                        .mul(-0.7)
                        .add(5.0),
                    )
                ),
                "noise_mask": torch.full((2, 1, 6, 1, 1), 0.25),
                "metadata": {"keep": ["value"]},
            },
        )


class VideoLatentTransformInspect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        latent = TypeExpr.concrete(LATENT_TYPE)
        return NodeSchema(
            node_type="video-latent-transform-fixture.inspect",
            body=(
                *tuple(
                    Input(name, latent)
                    for name in ("video", "trimmed", "audio", "frozen", "normalized")
                ),
                Output("summary", TypeExpr.concrete(CORE_STRING)),
            ),
        )

    @classmethod
    def execute(cls, **latents: object) -> Mapping[str, object]:
        video = materialize_latent(latents["video"])
        trimmed = materialize_latent(latents["trimmed"])
        audio = materialize_latent(latents["audio"])
        frozen = materialize_latent(latents["frozen"])
        normalized = materialize_latent(latents["normalized"])
        assert video["samples"].shape == (2, 3, 5, 7, 11)
        assert torch.equal(video["noise_mask"], torch.full((2, 1, 5, 1, 1), 0.75))
        assert trimmed["samples"].shape == (2, 3, 3, 7, 11)
        assert torch.equal(trimmed["noise_mask"], video["noise_mask"])
        assert trimmed["metadata"] == "video"
        assert audio["samples"].shape == (2, 3, 5, 11)
        assert torch.equal(audio["noise_mask"], torch.full((2, 1, 5, 1), 0.75))
        assert frozen["samples"].shape == (2, 3, 5, 11)
        assert frozen["noise_mask"].shape == (2, 1, 5, 1)
        assert frozen["noise_mask"].dtype == torch.float32
        assert not torch.count_nonzero(frozen["noise_mask"])
        assert frozen["metadata"] == "audio"
        assert normalized["samples"].shape == (2, 2, 6, 3, 5)
        assert hashlib.sha256(normalized["samples"].numpy().tobytes()).hexdigest() == (
            "5f9a1a558a7d96853766b4d26f5c80e6d29f46c661c0206af975c50af0ea1b1c"
        )
        assert normalized["metadata"] == {"keep": ["value"]}
        assert torch.equal(normalized["noise_mask"], torch.full((2, 1, 6, 1, 1), 0.25))
        return cls.outputs(summary="video-latent-transforms")


@pytest.mark.parametrize("in_process", (True,))
def test_ordinary_manifest_executes_video_latent_transforms_twice(
    in_process: bool, tmp_path: Path
) -> None:
    async def scenario() -> None:
        composer = ServingComposer(
            worker_env={
                "CUDA_VISIBLE_DEVICES": "",
                "DINKSTER_ACCELERATOR": "cpu",
                "PYTHONPATH": str(Path(__file__).parent),
            }
        )
        try:
            (tmp_path / "video_latent_transform_fixture.py").write_text(
                "from test_video_latent_torch import (\n"
                "    VideoLatentTransformInspect, VideoLatentTransformSource,\n"
                ")\n"
                "from dinkster_api.v1 import register_inference_types\n"
                "NODES = (VideoLatentTransformSource, VideoLatentTransformInspect)\n",
                encoding="ascii",
            )
            source_manifest = tmp_path / "dinkster-pack.toml"
            source_manifest.write_text(
                '[pack]\nname = "video-latent-transform-fixture"\npublisher = "dinkster"\n'
                'namespaces = ["video-latent-transform-fixture"]\n[pack.entry]\n'
                'nodes = "video_latent_transform_fixture:NODES"\n'
                'types = "video_latent_transform_fixture:register_inference_types"\n',
                encoding="ascii",
            )
            for identity, module in (
                ("dinkster-latent", "dinkster_latent"),
                ("dinkster-conditioning", "dinkster_conditioning"),
                ("dinkster-image", "dinkster_image"),
                ("dinkster-video", "dinkster_video"),
                ("dinkster-models", "dinkster_models"),
                ("dinkster-llm", "dinkster_llm"),
                ("dinkster-ltx", "dinkster_ltx"),
            ):
                await composer.add_pack(
                    _installed_pack_spec(identity, module, in_process=in_process)
                )
            await composer.add_pack(PackSpec(manifest=source_manifest, in_process=in_process))
            graph = Graph(
                nodes={
                    "source": GraphNode("video-latent-transform-fixture.source", {}),
                    "trim": GraphNode(
                        "dinkster.latent.trim_video_latent",
                        {"samples": Link("source", "video"), "trim_amount": 2},
                    ),
                    "freeze": GraphNode(
                        "dinkster.ltx.ltxv_freeze_latent", {"latent": Link("source", "audio")}
                    ),
                    "normalize": GraphNode(
                        "dinkster.latent.normalize_video_latent_start",
                        {
                            "latent": Link("source", "normalization"),
                            "start_frame_count": 2,
                            "reference_frame_count": 3,
                        },
                    ),
                    "inspect": GraphNode(
                        "video-latent-transform-fixture.inspect",
                        {
                            "video": Link("source", "video"),
                            "trimmed": Link("trim", "LATENT"),
                            "audio": Link("source", "audio"),
                            "frozen": Link("freeze", "latent"),
                            "normalized": Link("normalize", "latent"),
                        },
                    ),
                }
            )
            engine = composer.composition.make_engine(lambda _event: None)
            for _ in range(2):
                result = await engine.run(graph, ["inspect"])
                assert result.outputs["inspect"]["summary"].resolve() == "video-latent-transforms"
        finally:
            await composer.close()

    asyncio.run(scenario())
