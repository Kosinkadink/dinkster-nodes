"""VAE interfaces and candidate engine/pack inference execution contracts."""

from __future__ import annotations

import asyncio
import importlib
import inspect
from typing import Any, cast

import pytest
from dinkster_api.v1 import MultiStreamLatent, Node, inference_nodes, initialize_inference_process
from dinkster_latent.audio_vae import VAEDecodeAudio, VAEDecodeAudioTiled
from dinkster_latent.image_dimensions import GetLatentSize
from dinkster_latent.vae import VAEDecode, VAEEncode


@pytest.mark.parametrize("seed", [0, 2**64 - 1, None])
def test_decode_provenance_survives_cached_latents_and_retry(seed: int | None) -> None:
    import torch
    from dinkster_api.v1 import (
        LATENT_TYPE,
        NodeSchema,
        Output,
        TypeExpr,
        TypeRegistry,
        materialize_latent,
        register_inference_types,
    )
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_graph import Graph, GraphNode
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import register_core_types
    from dinkster_workers import InProcessWorker

    initialize_inference_process()

    class NoiseVAE:
        def decode_options(self, seed: int | None = None) -> dict[str, Any]:
            generator = torch.Generator()
            if seed is None:
                generator.seed()
            else:
                generator.manual_seed(seed)
            return {"generator": generator}

        def temporal_compression_decode(self) -> int:
            return 1

        def spacial_compression_decode(self) -> int:
            return 1

        def decode(self, samples: Any, vae_options: Any) -> Any:
            return (torch.rand(samples.shape, generator=vae_options["generator"]) / 10).movedim(
                1, -1
            )

        def decode_tiled(self, samples: Any, vae_options: Any, **kwargs: Any) -> Any:
            self.tile_preview = self.decode(samples, vae_options)
            raise torch.OutOfMemoryError("after consuming decode noise")

    vae = NoiseVAE()
    payload: dict[str, Any] = {"samples": torch.zeros(1, 3, 2, 3)}
    if seed is not None:
        payload["sampling_noise_seed"] = seed
    global_state = torch.random.get_rng_state()
    source_calls = 0

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "vae-test.source", body=(Output("latent", TypeExpr.concrete(LATENT_TYPE)),)
            )

        @classmethod
        def execute(cls) -> Any:
            nonlocal source_calls
            source_calls += 1
            return cls.outputs(latent=payload)

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_inference_types(registry)
        nodes = (Source,)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph({"source": GraphNode("vae-test.source")})
        results = []
        for _ in range(2):
            result = await engine.run(graph, ["source"])
            latent = materialize_latent(result.outputs["source"]["latent"].resolve())
            assert latent.get("sampling_noise_seed") == seed
            results.append(VAEDecode.execute(vae=vae, samples=latent)["IMAGE"])
            retried = VAEDecode.execute(vae=vae, samples=latent, tiles=True)["IMAGE"]
            torch.testing.assert_close(retried, vae.tile_preview, rtol=0, atol=0)
            audio = cast(Any, VAEDecodeAudio.execute(vae=vae, samples=latent)["AUDIO"])
            if seed is not None:
                expected = (
                    torch.rand(
                        payload["samples"].shape, generator=torch.Generator().manual_seed(seed)
                    )
                    / 10
                )
                torch.testing.assert_close(results[-1], expected.movedim(1, -1), rtol=0, atol=0)
                torch.testing.assert_close(retried, results[-1], rtol=0, atol=0)
                torch.testing.assert_close(audio["waveform"], expected, rtol=0, atol=0)
        if seed is not None:
            torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
        else:
            from concurrent.futures import ThreadPoolExecutor
            from threading import Barrier

            barrier = Barrier(2)

            def decode(_: int) -> Any:
                barrier.wait(timeout=10)
                return VAEDecode.execute(vae=vae, samples=payload)["IMAGE"]

            with ThreadPoolExecutor(max_workers=2) as pool:
                first, second = pool.map(decode, range(2))
            assert not torch.equal(first, second)
            assert not torch.equal(results[0], results[1])
        assert source_calls == 1
        assert torch.equal(global_state, torch.random.get_rng_state())
        assert set(payload) == (
            {"samples", "sampling_noise_seed"} if seed is not None else {"samples"}
        )

    asyncio.run(scenario())


@pytest.fixture
def tiny_vae(request: pytest.FixtureRequest) -> Any:
    torch = pytest.importorskip("torch")
    initialize_inference_process()
    runtime = importlib.import_module("dinkster_inference.sd")
    compression = getattr(request, "param", 1)
    vae = runtime.VAE(
        sd={},
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={
            "params": {
                "embed_dim": 4,
                "ddconfig": {
                    "double_z": True,
                    "z_channels": 4,
                    "resolution": 8,
                    "in_channels": 3,
                    "out_ch": 3,
                    "ch": 32,
                    "ch_mult": [1] if compression == 1 else [1, 1, 1],
                    "num_res_blocks": 1,
                    "attn_resolutions": [],
                    "dropout": 0.0,
                    "conv3d": True,
                    "time_compress": compression,
                },
            }
        },
    )
    # A tiny image/video decoder with known RGB output exercises the real
    # tiled scaler and in-place VAE process_output, without model downloads.
    with torch.no_grad():
        for parameter in vae.first_stage_model.parameters():
            parameter.zero_()
        vae.first_stage_model.decoder.conv_out.conv.bias.copy_(torch.tensor([-2.0, 0.0, 2.0]))
    vae.upscale_ratio = (lambda size: size, 1, 1)
    vae.downscale_ratio = (lambda size: size, 1, 1)
    vae.latent_dim = 3
    return vae


def test_tiled_image_vae_runtime_decodes_on_cpu(tiny_vae: Any) -> None:
    torch = pytest.importorskip("torch")
    samples = torch.linspace(-1, 1, 4 * 3 * 5 * 7).reshape(1, 4, 3, 5, 7)
    assert not torch.is_inference_mode_enabled()
    result = VAEDecode.execute(
        vae=tiny_vae,
        samples={"samples": samples},
        tiles=True,
        tile_size=4,
        overlap=1,
        temporal_size=2,
        temporal_overlap=1,
    )["IMAGE"]
    assert not torch.is_inference_mode_enabled()
    expected = torch.tensor([0.0, 0.5, 1.0]).expand(3, 5, 7, 3)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tiles", [False, True])
def test_joint_vae_decode_selects_named_streams(tiny_vae: Any, tiles: bool) -> None:
    torch = pytest.importorskip("torch")
    video = torch.zeros(1, 4, 3, 5, 7)
    audio = torch.linspace(-0.1, 0.1, 12).reshape(1, 2, 6)
    samples = {"samples": MultiStreamLatent.from_pairs((("audio", audio), ("video", video)))}

    class AudioVAE:
        def decode(self, latent: Any, **kwargs: Any) -> Any:
            return latent.movedim(1, -1)

        decode_tiled = decode

    frames = VAEDecode.execute(vae=tiny_vae, samples=samples, tiles=tiles)["IMAGE"]
    torch.testing.assert_close(frames, torch.tensor([0.0, 0.5, 1.0]).expand(3, 5, 7, 3))
    decoder = VAEDecodeAudioTiled if tiles else VAEDecodeAudio
    sound = cast(Any, decoder.execute(vae=AudioVAE(), samples=samples)["AUDIO"])
    torch.testing.assert_close(sound["waveform"], audio)
    with pytest.raises(ValueError, match="video"):
        VAEDecode.execute(
            vae=tiny_vae, samples={"samples": MultiStreamLatent.from_pairs((("audio", audio),))}
        )
    with pytest.raises(ValueError, match="audio"):
        decoder.execute(
            vae=AudioVAE(), samples={"samples": MultiStreamLatent.from_pairs((("video", video),))}
        )


@pytest.mark.parametrize("tiny_vae", [4], indirect=True)
def test_loop_decode_splices_video_and_leaves_short_video_alone(tiny_vae: Any) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(2279)
    with torch.no_grad():
        for parameter in tiny_vae.first_stage_model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    samples = torch.linspace(-2, 3, 4 * 9 * 3 * 5).reshape(1, 4, 9, 3, 5)
    with torch.inference_mode():
        normal = tiny_vae.decode(samples)
        for overlap, temp_start, main_start in ((1, 5, 3), (2, 9, 5), (3, 13, 10)):
            seam = tiny_vae.decode(
                torch.cat((samples[:, :, -(overlap + 1) :], samples[:, :, :overlap]), dim=2)
            )
            expected = torch.cat((seam[:, temp_start:], normal[:, main_start:]), dim=1)
            actual = VAEDecode.execute(
                vae=tiny_vae, samples={"samples": samples}, loop_overlap=overlap
            )["IMAGE"]
            torch.testing.assert_close(actual, expected.flatten(0, 1), rtol=0, atol=0)
        for tensor in (samples, samples[:, :, :4]):
            baseline = VAEDecode.execute(vae=tiny_vae, samples={"samples": tensor})["IMAGE"]
            if tensor is samples:
                torch.testing.assert_close(baseline, normal.flatten(0, 1), rtol=0, atol=0)
                continue
            actual = VAEDecode.execute(vae=tiny_vae, samples={"samples": tensor}, loop_overlap=2)[
                "IMAGE"
            ]
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)


def test_vae_encode_uses_backend_frame_spans(tiny_vae: Any) -> None:
    torch = pytest.importorskip("torch")
    tiny_vae.video_frame_spans = lambda shape: [1, 4, 2][: shape[2]]
    result = cast(
        dict[str, Any],
        VAEEncode.execute(vae=tiny_vae, pixels=torch.zeros(3, 5, 7, 3))["LATENT"],
    )
    assert result["description"]["temporal"] == {"axis": 2, "sizes": [1, 4, 2]}
    assert result["picture_frames"] == 7


def test_vae_encode_preserves_scale_and_exact_video_frames(tiny_vae: Any) -> None:
    torch = pytest.importorskip("torch")
    pixels = torch.linspace(0, 1, 3 * 5 * 7 * 3).reshape(3, 5, 7, 3)
    for tiles in (False, True):
        result = cast(
            dict[str, Any],
            VAEEncode.execute(
                vae=tiny_vae,
                pixels=pixels,
                tiles=tiles,
                tile_size=4,
                overlap=1,
                temporal_size=2,
                temporal_overlap=1,
            )["LATENT"],
        )
        torch.testing.assert_close(result["samples"], torch.zeros(1, 4, 3, 5, 7))
        assert result["downscale_ratio_spacial"] == 1
        assert result["picture_frames"] == 3 and result["frame_count_latent"] == 3
        description = result["description"]
        assert description["kind"] == "video"
        packing = description["temporal"]
        decoded = cast(Any, VAEDecode.execute(vae=tiny_vae, samples=result)["IMAGE"])
        cells = result["samples"].shape[packing["axis"]]
        assert packing["first"] + (cells - 1) * packing["stride"] == decoded.shape[0]

        guided = {
            "samples": torch.cat((result["samples"], result["samples"][:, :, :1]), dim=2),
            "description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 1, 1, 0]}},
        }
        for vae in (None, tiny_vae):
            info = GetLatentSize.execute(latent=guided, vae=vae)
            assert info["picture_frames"] == decoded.shape[0]
            assert info["frames"] == 4 and info["is_video"] is True
        axis0 = {
            "samples": result["samples"][0].movedim(1, 0),
            "description": {"kind": "video", "temporal": {"axis": 0, "first": 1, "stride": 1}},
        }
        info = GetLatentSize.execute(latent=axis0, vae=tiny_vae)
        assert info["picture_frames"] == 3 and info["frames"] == 3
        assert info["is_video"] is True and info["batch_size"] == 1

    tiny_vae.not_video = True
    pictures = cast(dict[str, Any], VAEEncode.execute(vae=tiny_vae, pixels=pixels)["LATENT"])
    assert pictures["samples"].ndim == result["samples"].ndim
    assert pictures["description"]["kind"] == "picture"
    assert "temporal" not in pictures["description"]
    info = GetLatentSize.execute(latent=pictures, vae=tiny_vae)
    assert info["is_video"] is False and info["frames"] == 1
    assert info["picture_frames"] == 1


def test_spatial_vae_encode_keeps_canonical_pixels_across_batch_lengths() -> None:
    torch = pytest.importorskip("torch")
    from dinkster_api.v1 import Record, assemble_video
    from dinkster_values import edited_image_from_array
    from dinkster_video.video_frames import GetVideoFrames
    from dinkster_video.video_load import LoadVideo

    initialize_inference_process()
    runtime = importlib.import_module("dinkster_inference.sd")
    vae = runtime.VAE(
        sd={},
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={
            "params": {
                "embed_dim": 4,
                "ddconfig": {
                    "double_z": True,
                    "z_channels": 4,
                    "resolution": 16,
                    "in_channels": 3,
                    "out_ch": 3,
                    "ch": 32,
                    "ch_mult": [1, 2],
                    "num_res_blocks": 1,
                    "attn_resolutions": [],
                    "dropout": 0.0,
                },
            }
        },
    )
    generator = torch.Generator().manual_seed(2492)
    with torch.no_grad():
        for name, parameter in vae.first_stage_model.named_parameters():
            if parameter.ndim == 1 and name.endswith("weight"):
                parameter.fill_(1)
            else:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.02)
    stored = torch.randint(0, 256, (5, 16, 24, 3), generator=generator, dtype=torch.uint8)
    pixels = stored.float() / 255
    with torch.inference_mode():
        expected = torch.cat([vae.encode(frame[None]) for frame in pixels])
    for count in (1, 3, 5):
        for source in (
            pixels[:count],
            stored[:count],
            stored[:count].numpy(),
            edited_image_from_array(stored[:count].numpy()),
        ):
            result = cast(dict[str, Any], VAEEncode.execute(vae=vae, pixels=source)["LATENT"])
            torch.testing.assert_close(result["samples"], expected[:count], rtol=0, atol=0)
            assert not result["samples"].requires_grad
        video = assemble_video(stored[:count].numpy(), fps=12)
        options = {"load_as": Record("latent", {"vae": vae})}
        for result in (
            GetVideoFrames.execute(video=video, load_as=options["load_as"]),
            LoadVideo.execute(file=video, frames=Record("on", options))["frames"],
        ):
            samples = cast(Any, result)["load_as"]["latent"]["samples"]
            torch.testing.assert_close(samples, expected[:count], rtol=0, atol=0)


@pytest.mark.parametrize("loader", ("encode", "load", "frames"))
def test_vae_encode_reports_recovered_tiles_only_for_the_affected_result(
    monkeypatch: pytest.MonkeyPatch,
    loader: str,
) -> None:
    torch = pytest.importorskip("torch")
    from dinkster_api.v1 import Record, assemble_video
    from dinkster_schema import use_reporter
    from dinkster_video.video_frames import GetVideoFrames
    from dinkster_video.video_load import LoadVideo

    initialize_inference_process()
    runtime = importlib.import_module("dinkster_inference.sd")
    vae = runtime.VAE(
        sd={"pixel_space_vae": torch.tensor(1.0)},
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    pixels = torch.linspace(0, 1, 3 * 24 * 32 * 3).reshape(3, 24, 32, 3)
    untiled = (pixels * 2 - 1).movedim(-1, 1)

    def run() -> Any:
        if loader == "encode":
            return VAEEncode.execute(vae=vae, pixels=pixels)["LATENT"]
        video = assemble_video(pixels.numpy(), fps=12)
        load_as = Record("latent", {"vae": vae})
        if loader == "load":
            result = LoadVideo.execute(file=video, frames=Record("on", {"load_as": load_as}))
            return cast(Any, result)["frames"]["load_as"]["latent"]
        result = GetVideoFrames.execute(video=video, load_as=load_as)
        return cast(Any, result)["load_as"]["latent"]

    with torch.inference_mode():
        expected = torch.cat(
            [
                vae.encode_tiled(pixels[:1], tile_x=512, tile_y=512, overlap=64),
                vae.encode_tiled(pixels[1:2], tile_x=512, tile_y=512, overlap=64),
                untiled[2:],
            ]
        )
    records: list[dict[str, Any]] = []

    def capture(name: str, data: Any, blob: Any) -> None:
        if name == "log":
            records.append(dict(data))

    forward = vae.first_stage_model.encode

    def allocation_failure(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(vae.first_stage_model, "encode", forward)
        raise torch.OutOfMemoryError("injected allocation failure")

    normal_encode = vae.encode
    calls = 0

    def encode_under_pressure(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        if calls < 2:
            monkeypatch.setattr(vae.first_stage_model, "encode", allocation_failure)
        calls += 1
        return normal_encode(*args, **kwargs)

    monkeypatch.setattr(vae, "encode", encode_under_pressure)
    with use_reporter(capture):
        result = run()
    torch.testing.assert_close(result["samples"], expected, rtol=0, atol=0)
    assert len(records) == 1
    assert records[0]["level"] == "info"
    assert records[0]["logOnly"] is True
    assert records[0]["message"] == (
        "Memory ran out, so this was encoded in tiles. The result can differ slightly."
    )
    assert records[0]["parts"] == [
        {"part": part, "tile_settings": {"tile_x": 512, "tile_y": 512, "overlap": 64}}
        for part in (1, 2)
    ]
    records.clear()
    with use_reporter(capture):
        normal = run()
    torch.testing.assert_close(normal["samples"], untiled, rtol=0, atol=0)
    assert records == []


@pytest.mark.parametrize("fail", (False, True))
def test_ported_execution_restores_mode_and_preserves_ordinary_gradients(fail: bool) -> None:
    torch = pytest.importorskip("torch")

    class ModeVAE:
        def decode(self, samples: Any) -> Any:
            assert torch.is_inference_mode_enabled()
            assert not torch.is_grad_enabled()
            if fail:
                raise ValueError("decode failed")
            return samples.movedim(1, -1)

    class GradientNode(Node):
        @classmethod
        def execute(cls, *, value: Any) -> Any:
            assert not torch.is_inference_mode_enabled()
            return value.square().sum()

    assert not torch.is_inference_mode_enabled()
    samples = torch.ones(1, 3, 2, 5)
    if fail:
        with pytest.raises(ValueError, match="decode failed"):
            VAEDecode.execute(vae=ModeVAE(), samples={"samples": samples})
    else:
        result = VAEDecode.execute(vae=ModeVAE(), samples={"samples": samples})["IMAGE"]
        torch.testing.assert_close(result, torch.ones(1, 2, 5, 3), rtol=0, atol=0)
    assert not torch.is_inference_mode_enabled()
    value = torch.tensor([-3.0, 2.0], requires_grad=True)
    GradientNode.execute(value=value).backward()
    torch.testing.assert_close(value.grad, torch.tensor([-6.0, 4.0]), rtol=0, atol=0)


def test_inference_nodes_preserve_class_binding_and_async_isolation() -> None:
    torch = pytest.importorskip("torch")

    class InferenceBody(Node):
        @classmethod
        def execute(cls, *, value: Any) -> Any:
            assert torch.is_inference_mode_enabled()
            return cls, value + 2

    class AsyncBody(Node):
        @classmethod
        async def execute(cls, *, value: Any) -> Any:
            assert not torch.is_inference_mode_enabled()
            await asyncio.sleep(0)
            assert not torch.is_inference_mode_enabled()
            return value * 3

    signature = inspect.signature(InferenceBody.execute)
    nodes = inference_nodes((InferenceBody, AsyncBody))
    assert inference_nodes(nodes) == nodes
    assert inspect.signature(InferenceBody.execute) == signature

    class Child(InferenceBody):
        pass

    cls, value = Child.execute(value=torch.tensor(5.0))
    assert cls is Child
    assert value.item() == 7.0
    assert not torch.is_inference_mode_enabled()
    value = asyncio.run(AsyncBody.execute(value=torch.tensor(5.0, requires_grad=True)))
    value.backward()
    assert not torch.is_inference_mode_enabled()
