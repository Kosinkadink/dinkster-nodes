"""Audio latent duration boundaries and ordinary manifest execution on CPU."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pytest
import torch
from dinkster_api.v1 import (
    CORE_INT,
    LATENT_TYPE,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    materialize_latent,
)
from dinkster_engine import ExecutionError
from dinkster_graph import Graph, GraphNode, Link
from dinkster_latent.audio_latent import GetAudioLatentSize

from dinkster.compose import PackSpec, ServingComposer, _installed_pack_spec
from tools.cpu_environment import CPU_CUDA_VISIBLE_DEVICES


@pytest.mark.parametrize("in_process", (True,))
def test_ordinary_manifest_creates_audio_latents_twice(in_process: bool) -> None:
    async def scenario() -> None:
        composer = ServingComposer(
            worker_env={
                "CUDA_VISIBLE_DEVICES": CPU_CUDA_VISIBLE_DEVICES,
                "DINKSTER_ACCELERATOR": "cpu",
            }
        )
        cases = (
            ("dinkster.latent.empty_latent_audio", (3, 64, 22), 2048),
            ("dinkster.audio.models.empty_ace_step_latent_audio", (3, 8, 16, 10), None),
            ("dinkster.audio.models.empty_ace_step1_5_latent_audio", (3, 64, 26), 1764),
            ("dinkster.audio.models.empty_yu_e2_latent_audio", (3, 64, 26), 1920),
        )
        try:
            for identity, module in (
                ("dinkster-latent", "dinkster_latent"),
                ("dinkster-conditioning", "dinkster_conditioning"),
                ("dinkster-audio-models", "dinkster_audio_models"),
            ):
                await composer.add_pack(
                    _installed_pack_spec(identity, module, in_process=in_process)
                )
            graph = Graph(
                nodes={
                    name: GraphNode(name, {"seconds": 1.02, "batch_size": 3})
                    for name, _, _ in cases
                }
            )
            engine = composer.composition.make_engine(lambda _event: None)
            for _ in range(2):
                result = await engine.run(graph, list(graph.nodes))
                for name, shape, ratio in cases:
                    latent = materialize_latent(result.outputs[name]["LATENT"].resolve())
                    samples = latent["samples"]
                    assert samples.shape == shape
                    assert samples.device.type == "cpu"
                    assert samples.dtype == torch.float32
                    assert not samples.count_nonzero()
                    assert latent["type"] == "audio"
                    assert latent.get("downscale_ratio_temporal") == ratio
        finally:
            await composer.close()

    asyncio.run(scenario())


def test_audio_encoder_describes_the_decoded_waveform_timeline() -> None:
    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()
    from dinkster_inference.ldm.audio.autoencoder import AudioOobleckVAE
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.sd import VAE
    from dinkster_latent.audio_vae import VAEDecodeAudio, VAEEncodeAudio

    model = AudioOobleckVAE(
        channels=4, latent_dim=3, c_mults=[1, 2], strides=[2, 4], sample_latent=False
    ).eval()
    for parameter in model.parameters():
        torch.nn.init.constant_(parameter, 0.03)
    vae = VAE(sd={})
    vae.first_stage_model = model
    vae.latent_dim, vae.latent_channels, vae.output_channels = 1, 3, 2
    vae.upscale_ratio = vae.downscale_ratio = 8
    vae.audio_sample_rate = 48000
    vae.device = vae.output_device = torch.device("cpu")
    vae.vae_dtype = torch.float32
    vae.process_input = vae.process_output = lambda audio: audio
    vae.memory_used_encode = vae.memory_used_decode = lambda shape, dtype: 1
    vae.disable_offload = True
    vae.patcher = ModelPatcher(model, load_device=vae.device, offload_device=vae.device)
    waveform = torch.linspace(-0.4, 0.7, 2 * 2 * 35).reshape(2, 2, 35)
    source = waveform.clone()
    with torch.inference_mode():
        latent = VAEEncodeAudio.execute(
            audio={"waveform": waveform, "sample_rate": 48000}, vae=vae
        )["LATENT"]
        decoded = VAEDecodeAudio.execute(samples=latent, vae=vae)["AUDIO"]
    assert torch.isfinite(latent["samples"]).all()
    assert torch.isfinite(decoded["waveform"]).all()
    description = latent["description"]
    assert description["kind"] == "audio"
    assert description["sample_rate"] == decoded["sample_rate"] == 48000
    assert description["temporal"] == {"axis": 2, "first": 8, "stride": 8}
    assert decoded["waveform"].shape[-1] == 32
    assert latent["samples"].shape[2] * 8 == 32
    assert torch.equal(waveform, source)


@pytest.mark.parametrize(
    ("shape", "expected"), (((3, 7, 11), (11, 1, 3)), ((2, 8, 5, 13), (13, 5, 2)))
)
def test_audio_latent_size_preserves_values(shape, expected) -> None:
    samples = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)
    before = samples.clone()
    latent = {"samples": samples, "type": "audio", "extra": "retained"}
    result = GetAudioLatentSize.execute(latent=latent)
    assert result == dict(zip(("length", "audio_channels", "batch_size"), expected, strict=True))
    assert all(type(value) is int for value in result.values())
    assert torch.equal(samples, before)
    assert latent["extra"] == "retained"


def test_audio_latent_size_uses_last_nested_stream() -> None:
    from dinkster_inference.nested_tensor import NestedTensor

    video = torch.zeros((1, 16, 4, 2, 3))
    audio = torch.arange(2 * 8 * 5 * 13, dtype=torch.float64).reshape(2, 8, 5, 13)
    nested = NestedTensor((video, audio))
    result = GetAudioLatentSize.execute(latent={"samples": nested})
    assert result == {"length": 13, "audio_channels": 5, "batch_size": 2}
    assert torch.equal(nested.unbind()[-1], audio)


@pytest.mark.parametrize("audio_last", (True, False))
def test_audio_size_canonical_streams_preserve_last_stream_semantics(audio_last: bool) -> None:
    video = torch.arange(1 * 16 * 4 * 2 * 3, dtype=torch.float64).reshape(1, 16, 4, 2, 3)
    audio = torch.arange(2 * 8 * 5 * 13, dtype=torch.float32).reshape(2, 8, 5, 13)
    pairs = (("video", video), ("audio", audio))
    samples = MultiStreamLatent.from_pairs(pairs if audio_last else pairs[::-1])
    if audio_last:
        assert GetAudioLatentSize.execute(latent={"samples": samples}) == {
            "length": 13,
            "audio_channels": 5,
            "batch_size": 2,
        }
    else:
        with pytest.raises(ValueError, match="too many values to unpack"):
            GetAudioLatentSize.execute(latent={"samples": samples})
    assert samples.by_role("video") is video
    assert samples.by_role("audio") is audio
    assert torch.equal(video.flatten(), torch.arange(video.numel(), dtype=torch.float64))
    assert torch.equal(audio.flatten(), torch.arange(audio.numel(), dtype=torch.float32))


class SizeSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "audio-size-fixture.source",
            body=(
                *tuple(
                    Output(name, TypeExpr.concrete(LATENT_TYPE))
                    for name in ("plain", "channel", "joint", "reverse")
                ),
            ),
        )

    @classmethod
    def execute(cls) -> dict[str, object]:
        audio = torch.arange(2 * 8 * 5 * 13, dtype=torch.float64).reshape(2, 8, 5, 13)
        video = torch.zeros((1, 16, 4, 2, 3))
        return cls.outputs(
            plain={"samples": torch.zeros((3, 7, 11))},
            channel={"samples": audio},
            joint={"samples": MultiStreamLatent.from_pairs((("video", video), ("audio", audio)))},
            reverse={"samples": MultiStreamLatent.from_pairs((("audio", audio), ("video", video)))},
        )


class SizeInspect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "audio-size-fixture.inspect",
            body=(
                *tuple(
                    Input(name, TypeExpr.concrete(CORE_INT))
                    for name in ("length", "audio_channels", "batch_size")
                ),
                Output("length", TypeExpr.concrete(CORE_INT)),
            ),
        )

    @classmethod
    def execute(cls, *, length: int, audio_channels: int, batch_size: int) -> dict[str, object]:
        assert all(type(value) is int for value in (length, audio_channels, batch_size))
        assert (length, audio_channels, batch_size) in ((11, 1, 3), (13, 5, 2))
        return cls.outputs(length=length)


@pytest.mark.parametrize("in_process", (True, False))
def test_audio_size_production_manifest_both_hosts_twice(tmp_path: Path, in_process: bool) -> None:
    async def scenario() -> None:
        composer = ServingComposer(
            worker_env={
                "CUDA_VISIBLE_DEVICES": CPU_CUDA_VISIBLE_DEVICES,
                "DINKSTER_ACCELERATOR": "cpu",
                "PYTHONPATH": str(Path(__file__).parent),
            }
        )
        (tmp_path / "audio_size_fixture.py").write_text(
            "from test_audio_latent_torch import SizeSource, SizeInspect\n"
            "from dinkster_api.v1 import register_inference_types\n"
            "NODES = (SizeSource, SizeInspect)\n",
            encoding="ascii",
        )
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "audio-size-fixture"\npublisher = "dinkster"\n'
            'namespaces = ["audio-size-fixture"]\n[pack.entry]\n'
            'nodes = "audio_size_fixture:NODES"\n'
            'types = "audio_size_fixture:register_inference_types"\n',
            encoding="ascii",
        )
        try:
            await composer.add_pack(
                _installed_pack_spec("dinkster-latent", "dinkster_latent", in_process=in_process)
            )
            await composer.add_pack(PackSpec(manifest=manifest, in_process=in_process))
            nodes = {"source": GraphNode("audio-size-fixture.source")}
            for name in ("plain", "channel", "joint"):
                nodes[name] = GraphNode(
                    "dinkster.latent.get_audio_latent_size", {"latent": Link("source", name)}
                )
                nodes[name + "_inspect"] = GraphNode(
                    "audio-size-fixture.inspect",
                    {
                        field: Link(name, field)
                        for field in ("length", "audio_channels", "batch_size")
                    },
                )
            engine = composer.composition.make_engine(lambda _event: None)
            for _ in range(2):
                result = await engine.run(
                    Graph(nodes=nodes),
                    [name + "_inspect" for name in ("plain", "channel", "joint")],
                )
                for name, expected in (("plain", 11), ("channel", 13), ("joint", 13)):
                    assert result.outputs[name + "_inspect"]["length"].resolve() == expected
                reverse = Graph(
                    nodes={
                        "source": nodes["source"],
                        "reverse": GraphNode(
                            "dinkster.latent.get_audio_latent_size",
                            {"latent": Link("source", "reverse")},
                        ),
                    }
                )
                with pytest.raises(ExecutionError, match="too many values to unpack"):
                    await engine.run(reverse, ["reverse"])
        finally:
            await composer.close()

    asyncio.run(scenario())
