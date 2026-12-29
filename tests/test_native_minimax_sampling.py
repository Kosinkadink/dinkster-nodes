"""Native conditioning and AV latents cross the standard sampling nodes."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from dinkster_api.v1 import (
    InvocationView,
    Item,
    LocalAssetRef,
    Members,
    MultiStreamLatent,
    Record,
    assemble_video,
)
from dinkster_conditioning.clip import CLIPTextEncode
from dinkster_inference_wire.conditioning_wire import (
    ConditioningCarrier,
    decode_conditioning_carrier,
    encode_conditioning_carrier,
)
from dinkster_latent.audio_vae import VAEDecodeAudio
from dinkster_latent.vae import VAEDecode
from dinkster_memory import resident
from dinkster_memory.reservations import plan_for_invocation
from dinkster_minimax import (
    EmptyMiniMaxH3LatentAV,
    MiniMaxH3AddGuide,
    MiniMaxH3ContextWindows,
    MiniMaxH3Continue,
    MiniMaxH3ImageToVideo,
    MiniMaxH3Join,
    MiniMaxH3ReferenceToVideo,
    native,
)
from dinkster_models.device_routing import (
    apply_model_preferences,
)
from dinkster_models.lora_file_loaders import LoraLoaderModelOnly
from dinkster_models.model_advanced import ModelAttentionBackend
from dinkster_pack_helpers import native_memory
from dinkster_sampling.standard_sampling import KSampler
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent
from dinkster_values.latent_codec import decode_latent, encode_latent, latent_storage_meta
from dinkster_workers.execution import ExecutionContext, use_execution_context


def test_managed_text_crosses_python_and_native_guides_without_losing_tokens(monkeypatch):
    import torch

    rows = np.arange(2 * 5120, dtype="f").reshape(2, 5120)
    encoder = SimpleNamespace(encode_buffer=lambda ids: memoryview(rows))
    monkeypatch.setattr(native, "MIXED_WORKER", True)
    monkeypatch.setattr(native, "_engine", lambda *_: encoder)
    monkeypatch.setattr(native.native_pool, "use_devices", lambda _: nullcontext())
    clip = native.NativeClip(LocalAssetRef("clip", "model/text-encoder", 1, "clip"), None, 1, 1, 1)
    managed = clip.encode_from_tokens_scheduled([7, 11])
    assert isinstance(managed, list)
    assert torch.equal(managed[0][0], torch.from_numpy(rows)[None])
    latent = EmptyMiniMaxH3LatentAV.execute(width=64, height=32, length=5)["LATENT"]

    def guide(positive):
        return MiniMaxH3AddGuide.execute(
            positive=positive,
            latent=latent,
            frame_idx=0,
            guide_latent={"samples": torch.zeros(1, 24, 1, 2, 4)},
        )["positive"]

    tags = torch.ones(2, dtype=torch.long)
    python = [[torch.from_numpy(rows)[None], {"minimax_token_tags": tags}]]
    assert guide(python) == guide(managed)
    tags[1] = 0
    with pytest.raises(ValueError, match="text-only"):
        guide(python)


def test_native_decode_preserves_frame_order_and_stereo_layout(monkeypatch):
    samples = EmptyMiniMaxH3LatentAV.execute(width=64, height=32, length=5)["LATENT"]
    assert isinstance(samples, dict)
    asset = LocalAssetRef("vae", "model/vae", 1, "vae")
    pixels = np.arange(5 * 32 * 64 * 3, dtype="f").reshape(1, 5, 32, 64, 3) / 40000
    stereo = np.array([[[0.0, 1.0], [-1.0, 0.5], [0.25, -0.25]]], dtype="f")

    def engine(item, role):
        assert item is asset

        def decode_buffer(view):
            assert view.format == "f"
            if role == "video":
                assert view.shape == (1, 24, 2, 2, 4)
                return memoryview(pixels)
            assert role == "audio" and view.shape[:3] == (1, 32, 2)
            return memoryview(stereo.copy())

        return SimpleNamespace(decode_buffer=decode_buffer)

    monkeypatch.setattr(native, "_engine", engine)
    image = native.DecodeMiniMaxH3Video.execute(samples=samples, native_vae=asset)["IMAGE"]
    audio = native.DecodeMiniMaxH3Audio.execute(samples=samples, native_vae=asset)["AUDIO"]
    vae = native.NativeVAE(asset)
    np.testing.assert_array_equal(VAEDecode.execute(samples=samples, vae=vae)["IMAGE"], pixels[0])
    # An in-process sampler can return a live, noncontiguous stream.
    live = MultiStreamLatent.from_pairs(
        (("audio", np.zeros((1, 32, 2, 16), dtype="f")[..., ::2]), ("video", object()))
    )
    standard = VAEDecodeAudio.execute(samples={"samples": live}, vae=vae)["AUDIO"]
    assert isinstance(standard, dict) and standard["sample_rate"] == 32000
    with pytest.raises(ValueError, match="tiles"):
        VAEDecode.execute(samples=samples, vae=vae, tiles=True)
    np.testing.assert_array_equal(image, pixels[0])
    assert isinstance(audio, dict)
    np.testing.assert_array_equal(standard["waveform"], audio["waveform"])
    assert audio["sample_rate"] == 32000
    np.testing.assert_allclose(
        audio["waveform"], stereo.transpose(0, 2, 1) / (5 * stereo.std(ddof=1))
    )


def test_continuation_rounds_the_joined_audio_clock_and_checks_both_tails():
    def streams(v, a):
        return EncodedMultiStreamLatent(
            tuple(
                (role, EncodedLatentTensor("float32", x.shape, x.tobytes()))
                for role, x in (("video", v), ("audio", a))
            )
        )

    video = np.arange(24 * 7 * 2 * 4, dtype="f").reshape(1, 24, 7, 2, 4)
    audio = np.arange(64 * 37, dtype="f").reshape(1, 32, 2, 37)
    source = {"samples": streams(video, audio)}
    target = MiniMaxH3Continue.execute(previous=source, length=22, overlap=5)["LATENT"]
    target = decode_latent(encode_latent(target))
    assert isinstance(target, dict)
    v, a = (
        np.frombuffer(x.data, "f").reshape(x.shape).copy() for _, x in target["samples"].streams
    )
    np.testing.assert_array_equal(v[:, :, :2], video[:, :, -2:])
    np.testing.assert_array_equal(a[..., :8], audio[..., -8:])
    assert a.shape[-1] == 36
    v[:, :, 2:] = -1
    a[..., 8:] = -2
    target["samples"] = streams(v, a)
    result = MiniMaxH3Join.execute(previous=source, continuation=target)["LATENT"]
    assert isinstance(result, dict)
    assert result["stream_metadata"]["video"]["picture_frames"] == 39
    assert result["samples"] == streams(
        np.concatenate((video, v[:, :, 2:]), axis=2), np.concatenate((audio, a[..., 8:]), axis=3)
    )
    assert "noise_mask" not in result
    # Reuse all 22 frames of the carried clip, which has 36 rather than 37 ticks.
    full = MiniMaxH3Continue.execute(previous=target, length=39, overlap=22)["LATENT"]
    assert isinstance(full, dict)
    extended = MiniMaxH3Join.execute(previous=source, continuations=[target, full])["LATENT"]
    assert isinstance(extended, dict)
    assert extended["stream_metadata"]["video"]["picture_frames"] == 56
    assert extended["samples"].streams[1][1].shape == (1, 32, 2, 93)
    # The next carry rounds up instead. Lock all 66 ticks, including the first.
    longer = MiniMaxH3Continue.execute(previous=full, length=39, overlap=22)["LATENT"]
    assert isinstance(longer, dict)
    whole = MiniMaxH3Continue.execute(previous=longer, length=56, overlap=39)["LATENT"]
    assert isinstance(whole, dict)
    mask = whole["noise_mask"].streams[1][1]
    np.testing.assert_array_equal(np.frombuffer(mask.data, "f"), [0] * 66 + [1] * 28)
    chain = [target, full, longer, whole]
    final = MiniMaxH3Join.execute(previous=source, continuations=chain)["LATENT"]
    assert isinstance(final, dict)
    assert final["samples"].streams[1][1].shape == (1, 32, 2, 150)
    # Repeat carries only the most recent sample. At 40 Hz, 17 new frames
    # alternate between 28 and 29 ticks depending on the absolute endpoint.
    clips = [target]
    for _ in range(5):
        next_clip = MiniMaxH3Continue.execute(previous=clips[-1], length=22, overlap=5)["LATENT"]
        decoded = decode_latent(encode_latent(next_clip))
        assert isinstance(decoded, dict)
        clips.append(decoded)
    joined = MiniMaxH3Join.execute(previous=source, continuations=clips)["LATENT"]
    assert isinstance(joined, dict)
    assert joined["stream_metadata"]["video"]["picture_frames"] == 124
    assert joined["samples"].streams[0][1].shape == (1, 24, 37, 2, 4)
    assert joined["samples"].streams[1][1].shape == (1, 32, 2, 207)
    assert MiniMaxH3Join.execute(previous=source, continuations=[])["LATENT"] == source
    # A sampler may return the locked values one rounding step away.
    v[:, :, :2] = np.nextafter(v[:, :, :2], np.float32(np.inf))
    a[..., :8] = np.nextafter(a[..., :8], np.float32(np.inf))
    rounded = MiniMaxH3Join.execute(
        previous=source, continuation={**target, "samples": streams(v, a)}
    )["LATENT"]
    assert rounded == result
    for data in (video, audio):
        data.flat[-1] += 1
        with pytest.raises(ValueError, match="does not start from the previous clip"):
            MiniMaxH3Join.execute(previous={"samples": streams(video, audio)}, continuation=target)
        data.flat[-1] -= 1


@pytest.mark.parametrize("overlap", (5, 22, 39))
def test_live_continuation_matches_records_and_preserves_decode_seed(overlap):
    import torch
    from dinkster_values.latent_codec import tensor_record

    # Strided time and spatial axes expose slicing or contiguity mistakes.
    video = torch.arange(24 * 12 * 2 * 8, dtype=torch.float32).reshape(1, 24, 12, 2, 8)
    video = video[..., ::2]
    audio = torch.arange(64 * 130, dtype=torch.float32).reshape(1, 32, 2, 130)[..., ::2]
    live = MultiStreamLatent.from_pairs((("video", video), ("audio", audio)))
    records = EncodedMultiStreamLatent(
        tuple((stream.role, tensor_record(stream.payload)) for stream in live.streams)
    )
    expected = MiniMaxH3Continue.execute(previous={"samples": records}, length=56, overlap=overlap)[
        "LATENT"
    ]
    actual = MiniMaxH3Continue.execute(previous={"samples": live}, length=56, overlap=overlap)[
        "LATENT"
    ]
    assert actual == expected
    assert live.by_role("video") is video and live.by_role("audio") is audio
    assert torch.equal(video.flatten(), torch.arange(24 * 12 * 2 * 8)[::2].float())
    assert torch.equal(audio.flatten(), torch.arange(64 * 130)[::2].float())

    class Decoder:
        def decode_options(self, *, seed):
            return {"seed": seed}

        def decode(self, tensor, *, vae_options):
            assert vae_options == {"seed": 71}
            if tensor.ndim == 5:
                return tensor[:, :3].permute(0, 2, 3, 4, 1)
            return tensor[:, 0].movedim(1, -1).clone() / 100000

    for streams in (records, live):
        latent = {"samples": streams, "sampling_noise_seed": 71, "sample_rate": 32000}
        image = VAEDecode.execute(vae=Decoder(), samples=latent)["IMAGE"]
        torch.testing.assert_close(image, video[:, :3].permute(0, 2, 3, 4, 1).flatten(0, 1))
        decoded = VAEDecodeAudio.execute(vae=Decoder(), samples=latent)["AUDIO"]
        assert isinstance(decoded, dict)
        torch.testing.assert_close(decoded["waveform"], audio[:, 0] / 100000)
        assert decoded["sample_rate"] == 32000


def test_native_lora_preserves_order_strength_and_active_rank_cost(monkeypatch):
    monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
    runtime = SimpleNamespace(
        DinksterDiffusionSampler=SimpleNamespace(
            lora_host_capacity=lambda path: {Path("first"): 12, Path("second"): 7}[path],
            sampling_ranks=lambda devices, steps, cfg, **options: 1 if cfg == 1 else devices,
        ),
        cuda_device_capacity=lambda _: 8 << 30,
    )
    monkeypatch.setattr(native, "import_module", lambda _: runtime)
    monkeypatch.setattr(native_memory, "import_module", lambda _: runtime)
    monkeypatch.setattr(native_memory, "native_pool", native_memory.NativePoolConsumer())
    residents = resident.ResidentPool()
    monkeypatch.setattr(native_memory, "default_pool", lambda: residents)
    base = native._Model(LocalAssetRef("base", "base", 100, "base"), 2, 100, 0, 0, 80, 20)

    def apply(model, name, strength):
        result = LoraLoaderModelOnly.execute(
            model=model, lora_name=LocalAssetRef(name, name, 1, name), strength_model=strength
        )["MODEL"]
        assert isinstance(result, native._Model)
        return result

    assert apply(base, "missing", 0.0) is base
    first = apply(base, "first", 0.5)
    stack = apply(first, "second", -1.0)
    reverse = apply(apply(base, "second", -1.0), "first", 0.5)
    models = (base, first, apply(base, "first", 1.0), stack, reverse)
    assert len({m._dinkster_reservation_plan[0] for m in models}) == len(models)

    def request(cfg):
        invocation = SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": SimpleNamespace(
                    meta={"reservationPlan": stack._dinkster_reservation_plan}
                ),
                "cfg": SimpleNamespace(resolve=lambda cfg=cfg: cfg),
                "steps": SimpleNamespace(resolve=lambda: 4),
                "latent_image": SimpleNamespace(meta={"stream_shapes": {"video": [], "audio": []}}),
                "positive": SimpleNamespace(meta={"storage_bytes": 20}),
                "negative": SimpleNamespace(meta={"storage_bytes": 20}),
            },
        )
        assert isinstance(invocation, InvocationView)
        with ExitStack() as holds:
            requests = plan_for_invocation(native_memory.plan_reservations, invocation, holds)
            # MiniMax 0.0.41 uses the admitted count rather than the offered count.
            assert native_memory.planned_device_count() == (1 if cfg == 1 else 2)
        assert native_memory.planned_device_count() is None
        return requests[0].nbytes

    assert (request(1), request(3)) == (139, 178)
    key, *_, checkpoint = first._dinkster_reservation_plan
    pool = native_memory.native_pool
    pool.track_model(key, first, checkpoint=checkpoint)
    assert request(1) == 139  # An unpinned peer can disappear during admission.
    residents.obtain(key, lambda: first, ram_bytes=lambda _: 0)

    @contextmanager
    def hold_host_weights(models):
        assert models == (active,)
        yield 80

    active = first
    runtime.hold_host_weights = hold_host_weights
    assert (request(1), request(3)) == (59, 98)

    active = stack
    stack_key = stack._dinkster_reservation_plan[0]
    residents.obtain(stack_key, lambda: stack, ram_bytes=lambda _: 0)
    pool.track_model(stack_key, stack, checkpoint=checkpoint)

    @contextmanager
    def hold_factors(model, devices):
        assert model is stack
        yield 12 * devices

    runtime.DinksterDiffusionSampler.hold_factors = hold_factors
    assert (request(1), request(3)) == (47, 74)


def test_control_latent_stays_with_conditioning_and_rejects_mixed_graph_branches(monkeypatch):
    monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
    sampler = SimpleNamespace(control_host_layout=lambda _: (90, 70, 30, 42))
    monkeypatch.setattr(
        native, "import_module", lambda _: SimpleNamespace(DinksterDiffusionSampler=sampler)
    )
    patch = LocalAssetRef("control", "model/patch", 1, "patch")
    base = native._Model(LocalAssetRef("base", "base", 100, "base"), 2, 100, 0, 0, 80, 20)
    text = native.PayloadBinding("text", (1, 2, 3), "F32", "minimax_h3.qwen3_vl", bytes(24))
    positive = native.make_conditioning_carrier(native._text_record(text), (text,))
    hint = EmptyMiniMaxH3LatentAV.execute(width=64, height=32, length=5)["LATENT"]
    assert isinstance(hint, dict)
    apply = native.ApplyMiniMaxH3ControlLatent.execute
    unpruned = replace(base, projection_bytes=10)
    inactive = apply(model=unpruned, positive=positive, hint=hint, patch=patch, strength=0)
    assert inactive["MODEL"] is unpruned and inactive["positive"] is positive
    with pytest.raises(ValueError, match="curve-pruned"):
        apply(model=unpruned, positive=positive, hint=hint, patch=patch)
    result = apply(model=base, positive=positive, hint=hint, patch=patch, strength=0.8)
    model = result["MODEL"]
    assert isinstance(model, native._Model)
    assert isinstance(result["positive"], ConditioningCarrier)
    value = decode_conditioning_carrier(encode_conditioning_carrier(result["positive"]))
    assert model.host_bytes == 190 + 24 * 2 * 2 * 4 * 4
    assert model.blocks == 150 and model.scratch == 30
    rows = 2 * 1 * 2 * 196 * 4
    assert model._dinkster_reservation_plan[9] == rows + 42
    windowed = replace(model, windows={"temporal": {}})
    assert windowed._dinkster_reservation_plan[9] == rows + 24 * 2 * 2 * 4 * 4
    chained = apply(model=model, positive=value, hint=hint, patch=patch)["MODEL"]
    assert isinstance(chained, native._Model)
    assert chained._dinkster_reservation_plan[9] == 2 * rows + 42
    assert model.controls[0].reference.id in {b.reference_id for b in value.bindings}
    assert model._dinkster_reservation_plan[0] == base._dinkster_reservation_plan[0]
    with pytest.raises(ValueError, match="both MiniMax control outputs"):
        apply(model=model, positive=positive, hint=hint, patch=patch)


def test_native_admission_counts_only_growth_and_does_not_credit_other_backends(monkeypatch):
    pool = native_memory.NativePoolConsumer()
    monkeypatch.setattr(native_memory, "native_pool", pool)
    budget = 48 << 30
    protected = set()

    @contextmanager
    def hold_host_weights(models):
        protected.update(models)
        try:
            yield 75
        finally:
            protected.clear()

    def sampling_ranks(devices, steps, cfg, windows, *, image):
        assert image == [1, 16, 8, 12]
        return devices

    runtime = SimpleNamespace(
        hold_host_weights=hold_host_weights,
        cuda_device_capacity=lambda _: budget,
        DinksterDiffusionSampler=SimpleNamespace(sampling_ranks=sampling_ranks),
    )
    monkeypatch.setattr(native_memory, "import_module", lambda _: runtime)

    class Backend:
        device_ordinal = 0
        _handle = object()
        allocated_vmm_bytes = 540

        @staticmethod
        def idle_context_bytes(ordinal):
            return 35

        @staticmethod
        def last_process_vram_bytes(ordinal):
            return 35

        def reclaim_vram(self, nbytes: int) -> int:
            pytest.fail("Planning must not evict device weights")

        def release_host_ram(self, nbytes: int) -> int:
            pytest.fail("Planning must not evict host weights")

        def pool_residency(self):
            return dict(
                revision=1,
                host_pool=1,
                host_bytes=200,
                device_uuid="a",
                device_pool=2,
                device_bytes=500,
                shared_context_bytes=40,
            )

    def plan(*expected_owners):
        model = SimpleNamespace(meta={"reservationPlan": ["sampler", 100, 2, 0, {}, 0, 90, 20]})
        invocation = SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": model,
                "steps": SimpleNamespace(resolve=lambda: 2),
                "latent_image": SimpleNamespace(meta={"stream_shapes": {"image": [1, 16, 8, 12]}}),
                "cfg": SimpleNamespace(resolve=lambda: 1.0),
                "positive": SimpleNamespace(meta={"storage_bytes": 20}),
            },
        )
        assert isinstance(invocation, InvocationView)
        with ExitStack() as holds:
            requests = plan_for_invocation(native_memory.plan_reservations, invocation, holds)
            assert protected == set(expected_owners)
            assert requests[0].reusable_bytes == (75 if expected_owners else 0)
            assert requests[0].required == (45 if expected_owners else 70)
            assert all(r.required == 0 for r in requests if r.residency.startswith("vram:"))
        assert not protected
        return {r.residency: r.nbytes for r in requests}

    assert plan() == {"ram": 120, "vram:cuda:0": budget, "vram:cuda:1": budget}
    backend = Backend()
    pool.track(backend, shared=True)
    encoder = Backend()
    pool.track_model("encoder", encoder)
    residents = resident.ResidentPool()
    monkeypatch.setattr(native_memory, "default_pool", lambda: residents)
    residents.obtain("encoder", lambda: encoder, ram_bytes=lambda _: 0)
    assert plan() == {"ram": 120, "vram:cuda:0": budget, "vram:cuda:1": budget}
    pool.track_model("sampler", backend)
    assert plan()["ram"] == 120
    residents.obtain("sampler", lambda: backend, ram_bytes=lambda _: 0)
    assert plan(backend)["ram"] == 45
    assert pool.footprint("vram:cuda:0") == 540
    grant = (8 << 30) - 540
    monkeypatch.setattr(native_memory, "granted_bytes", lambda device, default: grant)
    invocation = SimpleNamespace(node_type="image", inputs={})
    assert isinstance(invocation, InvocationView)
    with ExitStack() as holds:
        request = plan_for_invocation(
            lambda _: pool.requests("sampler", 200, 1, 0, None, 0, 180, 40, True),
            invocation,
            holds,
        )[0]
        assert not protected
        assert (request.required, request.nbytes, request.reusable_bytes) == (60, 200, 75)
    with ExitStack() as holds:
        plan_for_invocation(
            lambda _: pool.requests("encoder", 100, 1, 0, None, 0, 90, 20, False),
            invocation,
            holds,
        )
        backend.allocated_vmm_bytes = 400
        assert pool.device_budget(0) == grant + 400
        backend.allocated_vmm_bytes = 540
        assert pool.device_budget(0) == grant + 400
        with pytest.raises(MemoryError, match="outside the native allocation plan"):
            pool.device_budget(1)
    assert pool.device_budget(0) == 8 << 30
    assert pool.device_budget(1) == grant
    grant = budget
    assert pool.device_budget(0) == budget
    grant = 0
    assert pool.device_budget(0) == 540
    with pytest.raises(MemoryError):
        pool.device_budget(1)
    unrelated = Backend()
    pool.track(unrelated)
    assert plan(backend) == {"ram": 45, "vram:cuda:0": budget, "vram:cuda:1": budget}
    grant = 40 << 30
    assert pool.device_budget(0) == grant
    unrelated._handle = backend._handle = None
    assert pool.footprint("vram:cuda:0") == 35
    assert pool.device_uuids() == {"vram:cuda:0": "a"}
    assert pool.device_budget(0) == grant + 35
    assert pool.device_budget(1) == grant


@pytest.mark.parametrize(
    "temporary, required, grant, staging",
    [
        (80, 90, 167, (47, None)),
        (80, 90, 90, (30, 0)),
        (0, 60, 120, (0, None)),
        (0, 60, 73, (0, 13)),
    ],
)
def test_projection_grant_excludes_persistent_and_cached_rows(
    monkeypatch, temporary, required, grant, staging
):
    import torch

    sampler = SimpleNamespace(
        hold_schedule=lambda *args: nullcontext((120 + temporary, temporary, 0))
    )
    runtime = SimpleNamespace(DinksterDiffusionSampler=sampler, cuda_device_capacity=lambda _: 500)
    monkeypatch.setattr(native_memory, "import_module", lambda _: runtime)
    monkeypatch.setattr(native_memory, "granted_bytes", lambda device, default: grant)
    invocation = SimpleNamespace(
        node_type="dinkster.sampling.k_sampler",
        inputs={
            "model": SimpleNamespace(
                meta={"reservationPlan": ["model", 100, 1, 80, {}, 30, 80, 20]}
            ),
            "cfg": SimpleNamespace(resolve=lambda: 1.0),
            "positive": SimpleNamespace(
                meta={}, resolve=lambda: [[torch.zeros(1, 1, 5, dtype=torch.float16), {}]]
            ),
            "steps": SimpleNamespace(resolve=lambda: 4),
            "sampler_name": SimpleNamespace(resolve=lambda: "res_multistep"),
        },
    )
    assert isinstance(invocation, InvocationView)
    with ExitStack() as holds:
        ram, _ = plan_for_invocation(native_memory.plan_reservations, invocation, holds)
        assert (ram.nbytes, ram.required) == (120 + temporary, required)
        assert native_memory.staging_budget() == staging
    with pytest.raises(MemoryError, match="Missing native"):
        native_memory.staging_budget()


@pytest.mark.parametrize("freenoise, sequential", [(True, 0), (False, 0), (True, 2)])
def test_native_context_is_request_local_and_rechecks_cached_assets(
    monkeypatch, freenoise, sequential
):
    monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
    revoked = set()
    calls = []

    def local_revision(asset):
        if asset.binding in revoked:
            raise ValueError("revoked")
        return Path(asset.name), (2 if asset.binding == "replacement" else 1,)

    monkeypatch.setattr(LocalAssetRef, "local_revision", local_revision)
    monkeypatch.setattr(LocalAssetRef, "read_bytes", lambda _: b"{}")

    opened = []

    class Backend:
        def __init__(self, device_ordinal, budget_gib):
            self.device_ordinal = device_ordinal
            opened.append((device_ordinal, budget_gib))

        def set_host_reclaimer(self, callback):
            self.reclaim = callback

    audio_label = []

    class Encoder:
        mapped_vmm_bytes = 13

        def __init__(self, backend, path):
            self.backend = backend

        def encode_buffer(self, ids):
            return memoryview(bytes(24)).cast("f", (2, 3))

        def encode_images_buffer(self, ids, tags, images):
            if len(images) == 3:
                assert images[-1][:3] == (61, 8, 12)
                pair = images[-1][3]
                assert (pair[0, 0], pair[0, 256]) == (-1, 1)
                assert tags == ([1, 1] + [0] * 26) * 2 + [1] * 4 + [0] * 26 + [1, 1]
                return memoryview(bytes(len(ids) * 3 * 4)).cast("f", (len(ids), 3))
            assert ids == [1, 2, 151652, *([151643] * 24), 151653] * len(images) + audio_label + [
                1,
                2,
            ]
            assert tags == [1, 1, *([0] * 26)] * len(images) + [1] * len(audio_label) + [1, 1]
            for image, expected in zip(
                images, [(3, 8, 12), (31, 12, 8)][: len(images)], strict=True
            ):
                assert image[:3] == expected
                assert image[3].shape == (96, 1536)
                assert image[3][0, 0] == image[3][0, 256] == 1
            return memoryview(bytes(len(ids) * 3 * 4)).cast("f", (len(ids), 3))

    loads = []
    sampled_guides = []
    sampled_images = []
    sampled_ratios = []
    sampled_audio = []
    sampled_tags = []
    policies = []

    class Sampler:
        @staticmethod
        def sampling_ranks(devices, steps, cfg, windows, video, audio, strategy, controlled):
            assert (devices, steps) == (2, 2)
            assert not controlled
            if strategy == "sequence":
                assert not windows and cfg == 1
                return 2
            assert tuple(video) == (1, 24, 12, 8, 12) and tuple(audio) == (1, 32, 2, 65)
            if windows:
                assert windows["temporal"]["context_length"] == 7
                assert windows["sequential_steps"] == sequential
                return 1 if sequential == 2 else 2
            return 2 if cfg == 3 else 1

        @staticmethod
        def host_capacities(path, *, encoder):
            assert path == Path("encoder" if encoder else "model")
            return (90 if encoder else 120), 0, 0, 80, 20

        def __init__(self, path, *, backends, adapters):
            assert adapters == ()
            loads.append(len(backends))

        def ensure_backends(self, backends):
            self.ordinals = [b.device_ordinal for b in backends]
            self.backends = backends

        def mapped_bytes_by_rank(self):
            return [45, 32][: len(self.backends)]

        def sample_av(
            self, pos, neg, *, positive_prune_ratio=None, negative_prune_ratio=None, **kw
        ):
            assert pos.shape == (len(kw["positive_tags"]) or 2, 3)
            assert (neg is None) == (kw["cfg"] == 1)
            sampled_tags.append(kw["positive_tags"])
            policies.append(kw["attention"])
            assert kw["granted_devices"] == len(self.ordinals)
            assert self.ordinals == (
                [0, 1]
                if (kw["windows"] and sequential < 2)
                or kw["cfg"] == 3
                or kw["strategy"] == "sequence"
                else [0]
            )
            assert (kw["frames"], kw["height"], kw["width"], kw["audio_frames"]) == (12, 8, 12, 65)
            if kw["cancelled"] is not None and kw["cancelled"]():
                raise RuntimeError("sampling cancelled")
            calls.append(kw["windows"])
            sampled_guides.append([(index, view.tobytes()) for index, view in kw["keyframes"]])
            sampled_images.append([view.tobytes() for view in kw["positive_images"]])
            sampled_ratios.append((positive_prune_ratio, negative_prune_ratio))
            sampled_audio.append([view.tobytes() for view in kw["positive_audio"]])
            return (
                memoryview(bytes(4 * 24 * 12 * 8 * 12)).cast("f", (1, 24, 12, 8, 12)),
                memoryview(bytes(4 * 32 * 2 * 65)).cast("f", (1, 32, 2, 65)),
            )

    tokenizer = SimpleNamespace(
        encode=lambda text, **kw: SimpleNamespace(ids=[3] if text == "<Audio 1>: " else [1, 2])
    )
    modules = {
        "tokenizers": SimpleNamespace(
            Tokenizer=SimpleNamespace(from_buffer=lambda data: tokenizer)
        ),
        "dinkster_runtime": SimpleNamespace(
            cuda_visible_device_count=lambda: 2,
            cuda_device_capacity=lambda ordinal: (32, 10)[ordinal] << 30,
            DinksterBackend=Backend,
            DinksterDiffusionSampler=Sampler,
            DinksterQwen3VlEncoder=Encoder,
            hold_host_weights=lambda models: nullcontext(120),
            host_weight_bytes_by_model=lambda models: [
                90 if isinstance(model, Encoder) else 120 for model in models
            ],
        ),
    }
    monkeypatch.setattr(native, "import_module", modules.__getitem__)
    monkeypatch.setattr(native_memory, "import_module", modules.__getitem__)
    assets = {k: LocalAssetRef(k, k, 2, k) for k in ("model", "encoder", "tokenizer")}
    loaded = native.LoadNativeMiniMaxH3.execute(**assets, devices=2)
    base = loaded["MODEL"]
    assert isinstance(base, native._Model)
    clip = loaded["CLIP"]
    assert isinstance(clip, native.NativeClip)
    with monkeypatch.context() as disabled:
        disabled.setenv("DINKSTER_DEVICE_HINTS", "off")
        single = native.LoadNativeMiniMaxH3.execute(**assets, devices=1)
        ignored = native.LoadNativeMiniMaxH3.execute(**assets, devices=2)
        assert ignored["MODEL"] is single["MODEL"] and single["MODEL"] is not base
        assert ignored["CLIP"] is single["CLIP"] is clip
        other = native.LoadNativeMiniMaxH3.execute(
            model=assets["model"],
            encoder=assets["encoder"],
            tokenizer=LocalAssetRef("other", "tokenizer", 2, "tokenizer"),
        )
        assert other["CLIP"] is not clip and other["MODEL"] is single["MODEL"]
    assert base._dinkster_reservation_plan[1:4] == (120, 2, 0)
    assert clip._dinkster_reservation_plan[1:4] == (90, 1, 2)
    windowed = MiniMaxH3ContextWindows.execute(
        model=base,
        context_length=22,
        context_overlap=5,
        fuse_method="pyramid",
        freenoise=freenoise,
        sequential_steps=sequential,
        carry_frames=22,
    )["MODEL"]
    latent = EmptyMiniMaxH3LatentAV.execute(width=192, height=128, length=39)["LATENT"]

    def encode():
        value = CLIPTextEncode.execute(clip=loaded["CLIP"], text="clouds")["CONDITIONING"]
        assert isinstance(value, ConditioningCarrier)
        return decode_conditioning_carrier(encode_conditioning_carrier(value))

    text = encode()

    def sample(model, cfg=1.0, positive=text, negative: ConditioningCarrier | None = text):
        invocation = SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": SimpleNamespace(
                    meta={"reservationPlan": model._dinkster_reservation_plan}
                ),
                "cfg": SimpleNamespace(resolve=lambda: cfg),
                "steps": SimpleNamespace(resolve=lambda: 2),
                "latent_image": SimpleNamespace(meta=latent_storage_meta(latent)),
                "positive": SimpleNamespace(meta={"storage_bytes": 24}),
                "negative": SimpleNamespace(meta={"storage_bytes": 36}),
            },
        )
        if negative is None:
            del invocation.inputs["negative"]
        assert isinstance(invocation, InvocationView)
        with ExitStack() as holds:
            requests = plan_for_invocation(native_memory.plan_reservations, invocation, holds)
            assert ("vram:cuda:1" in {r.residency for r in requests}) == (
                (model is windowed and sequential < 2)
                or (cfg == 3 and negative is not None)
                or model.strategy == "sequence"
            )
            expected = (0 if loads else 120) + (24 if cfg == 1 or negative is None else 60)
            assert next(r.nbytes for r in requests if r.residency == "ram") == expected
            with monkeypatch.context() as admitted:
                admitted.setattr(Sampler, "sampling_ranks", lambda *args: pytest.fail("replanned"))
                return KSampler.execute(
                    model=model,
                    seed=42,
                    steps=2,
                    cfg=cfg,
                    sampler_name="res_multistep",
                    scheduler="simple",
                    positive=positive,
                    **({"negative": negative} if negative is not None else {}),
                    latent_image=decode_latent(encode_latent(latent)),
                    denoise=1.0,
                )["LATENT"]

    # A sampled latent also carries the seed of its sampling.
    assert isinstance(latent, dict)
    sampled = {**latent, "sampling_noise_seed": 42}
    assert sample(base) == sampled
    assert opened == [(0, 32)]
    calls.clear()
    with (
        use_execution_context(ExecutionContext(None, None, cancelled=lambda: True)),
        pytest.raises(RuntimeError, match="sampling cancelled"),
    ):
        sample(windowed)
    assert sample(windowed) == sample(base) == sample(base, cfg=3.0) == sampled
    assert sample(base, cfg=3.0, negative=None) == sampled
    assert sample(apply_model_preferences(base, strategy="sequence")) == sampled
    rows = {
        item.display_name: item.bytes_by_residency for item in resident.default_pool().details()
    }
    assert rows["Diffusion: model"] == {"ram": 120, "vram:cuda:0": 45, "vram:cuda:1": 32}
    assert rows["Text encoder: encoder"] == {"ram": 90, "vram:cuda:0": 13}
    assert resident.default_pool().footprint("vram:cuda:0") == 0
    kitchen = ModelAttentionBackend.execute(model=base, attention="comfy kitchen attention")
    assert sample(kitchen["MODEL"]) == sampled
    assert sample(single["MODEL"]) == sampled
    with monkeypatch.context() as disabled:
        disabled.setenv("DINKSTER_DEVICE_HINTS", "off")
        ignored = ModelAttentionBackend.execute(model=base, attention="comfy kitchen attention")
        assert ignored["MODEL"] is base
    assert sample(base, cfg=1.0000005) == sampled
    assert policies[-3:] == ["ck_int8", "auto_exact", "auto_exact"]
    assert loads == [1]
    assert opened == [(0, 32), (1, 10)]
    assert calls[0]["temporal"]["context_length"] == 7
    assert calls[0]["temporal"]["context_overlap"] == 2
    assert calls[0]["temporal"]["freenoise"] is (freenoise and not sequential)
    assert calls[0]["sequential_steps"] == sequential
    assert calls[0]["sequential_carry"] == 7
    assert calls[1] is None
    frame = EncodedLatentTensor("float32", (1, 24, 1, 8, 12), bytes(24 * 8 * 12 * 4))
    portrait = EncodedLatentTensor(
        "float32", (1, 24, 1, 12, 8), np.ones(24 * 8 * 12, "f").tobytes()
    )

    class FrameEncoder:
        mapped_vmm_bytes = 17

        def __init__(self, backend, path):
            assert path == Path("video_vae") and backend.device_ordinal == 0
            self.backend = backend

        def encode_buffer(self, pixels):
            if pixels.ndim == 4:
                assert pixels.shape == (22, 3, 128, 192)
                return memoryview(frame.data * 7).cast("f", (1, 24, 7, 8, 12))
            if pixels.shape == (3, 192, 128):
                return memoryview(portrait.data).cast("f", portrait.shape)
            assert pixels.shape == (3, 128, 192)
            assert (pixels[0, 0, 0], pixels[1, 0, 0], pixels[2, 0, 0]) == (1, -1, -1)
            assert pixels[2, 127, 191] == 1
            return memoryview(frame.data).cast("f", frame.shape)

    modules["dinkster_runtime"].DinksterMiniMaxFrameEncoder = FrameEncoder
    image = np.zeros((1, 128, 200, 4), dtype=np.uint8)
    image[0, 0, 4, 0] = image[0, -1, -5, 2] = 255
    weights = LocalAssetRef("video_vae", "video_vae", 2, "video_vae")
    anchored = MiniMaxH3AddGuide.execute(
        positive=text, latent=latent, frame_idx=-1, image=image, native_vae=weights
    )["positive"]
    vae = native.NativeVAE(weights)
    assert (
        MiniMaxH3AddGuide.execute(positive=text, latent=latent, frame_idx=-1, image=image, vae=vae)[
            "positive"
        ]
        == anchored
    )

    def add(value, index):
        guided = MiniMaxH3AddGuide.execute(
            positive=value, latent=latent, frame_idx=index, guide_latent={"samples": frame}
        )["positive"]
        assert isinstance(guided, ConditioningCarrier)
        return decode_conditioning_carrier(encode_conditioning_carrier(guided))

    assert anchored == add(text, 38)
    vision = MiniMaxH3ImageToVideo.execute(
        clip=clip,
        vae=vae,
        prompt="clouds",
        width=192,
        height=128,
        length=39,
        last_frame=image,
    )["positive"]
    assert isinstance(vision, ConditioningCarrier)
    sample(windowed, positive=decode_conditioning_carrier(encode_conditioning_carrier(vision)))
    assert sampled_guides[-1] == [(38, frame.data)]
    assert sampled_tags[-1] == b"\x01\x01" + bytes(26) + b"\x01\x01"
    assert sampled_images[-1] == []

    def reference(videos=(), audio=None, optimization=None):
        value = MiniMaxH3ReferenceToVideo.execute(
            clip=clip,
            vae=vae,
            audio_latent=audio,
            reference_optimization=optimization,
            prompt="clouds",
            width=192,
            height=128,
            length=39,
            ref_images=Members(
                (
                    Item("ref_image_0", image[:, :, 4:-4]),
                    Item("ref_image_1", image[:, :, 4:-4].swapaxes(1, 2)),
                )
            ),
            ref_videos=Members(videos),
            ref_video_audios=Members[Item](()),
            ref_audios=Members[Item](()),
        )["positive"]
        assert isinstance(value, ConditioningCarrier)
        return value

    ref = decode_conditioning_carrier(encode_conditioning_carrier(reference()))
    sample(windowed, positive=ref)
    assert sampled_images[-1] == [frame.data, portrait.data]
    assert sampled_guides[-1] == []
    assert sampled_tags[-1] == (b"\x01\x01" + bytes(26)) * 2 + b"\x01\x01"
    sample(windowed, positive=add(ref, 17))
    assert sampled_images[-1] == [frame.data, portrait.data]
    assert sampled_guides[-1] == [(17, frame.data)]
    assert sampled_audio[-1] == []
    pixels = np.zeros((23, 128, 192, 3), dtype=np.uint8)
    pixels[12] = 255
    codec_opsd = Record("CodecOPSD", {"prune_ratio": 0.7})
    # An unpruned request sends no ratios, so it stays valid on a runtime without them.
    for source, option, ratios in (
        (pixels, None, (None, None)),
        (assemble_video(pixels), codec_opsd, (0.7, 0.0)),
    ):
        video_ref = decode_conditioning_carrier(
            encode_conditioning_carrier(
                reference((Item("ref_video_0", source),), optimization=option)
            )
        )
        sample(windowed, positive=video_ref)
        assert sampled_images[-1] == [frame.data, portrait.data, frame.data * 7]
        assert sampled_audio[-1] == []
        assert sampled_ratios[-1] == ratios

    class OlderSampler(Sampler):
        def sample_av(self, pos, neg, **kw):
            return super().sample_av(pos, neg, **kw)

    with monkeypatch.context() as older:
        older.setattr(modules["dinkster_runtime"], "DinksterDiffusionSampler", OlderSampler)
        sample(windowed, positive=ref)
        assert sampled_images[-1] == [frame.data, portrait.data]
        assert sampled_ratios[-1] == (None, None)
        # Pictures are never pruned, so the choice alone asks nothing of the runtime.
        pictures = decode_conditioning_carrier(
            encode_conditioning_carrier(reference(optimization=codec_opsd))
        )
        sample(windowed, positive=pictures)
        assert sampled_images[-1] == [frame.data, portrait.data]
        assert sampled_ratios[-1] == (None, None)
        with pytest.raises(ValueError, match="dinkster-runtime cannot prune"):
            sample(windowed, positive=video_ref)
        with pytest.raises(ValueError, match="dinkster-runtime cannot prune"):
            reference((Item("ref_video_0", pixels),), optimization=codec_opsd)
        with pytest.raises(ValueError, match="dinkster-runtime cannot encode MiniMax H3 video"):
            reference((Item("ref_video_0", pixels),))
    stereo = EncodedLatentTensor("float32", (1, 32, 2, 7), bytes(range(256)) * 7)
    audio_label.append(3)
    mixed = reference(audio={"samples": stereo})
    sample(windowed, positive=decode_conditioning_carrier(encode_conditioning_carrier(mixed)))
    assert sampled_images[-1] == [frame.data, portrait.data]
    assert sampled_audio[-1] == [stereo.data]
    with pytest.raises(ValueError, match="stereo audio"):
        reference(audio={"samples": frame})
    with pytest.raises(ValueError, match="at least 5 frames"):
        reference((Item("ref_video_0", image),))
    with pytest.raises(ValueError, match="outside"):
        add(text, 39)
    guided = add(add(text, 0), -1)
    assert len(guided.bindings) == 2
    sample(windowed, positive=guided)
    sample(base)
    assert sampled_guides[-2:] == [[(0, frame.data), (38, frame.data)], []]
    assert sampled_tags[-2:] == [b"", b""]
    revoked.add("model")
    with pytest.raises(ValueError, match="revoked"):
        sample(base)
    renewed = native.LoadNativeMiniMaxH3.execute(
        model=replace(assets["model"], binding="renewed"),
        encoder=assets["encoder"],
        tokenizer=assets["tokenizer"],
    )["MODEL"]
    assert isinstance(renewed, native._Model)
    assert sample(renewed) == sampled
    assert loads == [1]
    replaced = replace(renewed, weights=replace(assets["model"], binding="replacement"))
    assert replaced._dinkster_reservation_plan[0] != renewed._dinkster_reservation_plan[0]
    for name in ("encoder", "tokenizer"):
        revoked.clear()
        revoked.add(name)
        with pytest.raises(ValueError, match="revoked"):
            encode()
