"""Native conditioning and AV latents cross the standard sampling nodes."""

from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from dinkster_api.v1 import LocalAssetRef
from dinkster_conditioning.clip import CLIPTextEncode
from dinkster_inference_wire.conditioning_wire import (
    ConditioningCarrier,
    decode_conditioning_carrier,
    encode_conditioning_carrier,
)
from dinkster_memory import resident
from dinkster_memory.reservations import plan_for_invocation
from dinkster_minimax import EmptyMiniMaxH3LatentAV, MiniMaxH3ContextWindows, native
from dinkster_pack_helpers import native_memory
from dinkster_sampling.standard_sampling import KSampler
from dinkster_values.latent_codec import decode_latent, encode_latent
from dinkster_workers.execution import ExecutionContext, use_execution_context


def test_native_admission_counts_only_growth_and_does_not_credit_other_backends(monkeypatch):
    pool = native_memory.NativePoolConsumer()
    monkeypatch.setattr(native_memory, "native_pool", pool)
    budget = 24 << 30
    protected = set()

    @contextmanager
    def hold_host_weights(models):
        protected.update(models)
        try:
            yield 75
        finally:
            protected.clear()

    runtime = SimpleNamespace(hold_host_weights=hold_host_weights)
    monkeypatch.setattr(native_memory, "import_module", lambda _: runtime)

    class Backend:
        device_ordinal = 0
        _handle = object()

        def pool_residency(self):
            return dict(
                revision=1,
                host_pool=1,
                host_bytes=200,
                device_uuid="a",
                device_pool=2,
                device_bytes=500,
            )

    def plan(*expected_owners):
        model = SimpleNamespace(meta={"reservationPlan": ["sampler", 100, 2, 0, True]})
        invocation = SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": model,
                "cfg": SimpleNamespace(resolve=lambda: 1.0),
                "positive": SimpleNamespace(meta={"storage_bytes": 20}),
            },
        )
        with ExitStack() as holds:
            requests = plan_for_invocation(native_memory.plan_reservations, invocation, holds)
            assert protected == set(expected_owners)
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
    assert plan() == {"ram": 120, "vram:cuda:0": budget - 500, "vram:cuda:1": budget}
    pool.track_model("sampler", backend)
    assert plan()["ram"] == 120
    residents.obtain("sampler", lambda: backend, ram_bytes=lambda _: 0)
    assert plan(backend)["ram"] == 45
    grant = (12 << 30) - 500
    monkeypatch.setattr(native_memory, "granted_bytes", lambda device, default: grant)
    assert pool.device_budget(0) == 12 << 30
    with pytest.raises(MemoryError):
        pool.device_budget(1)
    grant = 0
    with pytest.raises(MemoryError):
        pool.device_budget(0)
    unrelated = Backend()
    pool.track(unrelated)
    assert plan(backend) == {"ram": 45, "vram:cuda:0": budget, "vram:cuda:1": budget}
    grant = 13 << 30
    assert pool.device_budget(0) == grant


@pytest.mark.parametrize("freenoise, sequential", [(True, 0), (False, 0), (True, 2)])
def test_native_context_is_request_local_and_rechecks_cached_assets(
    monkeypatch, freenoise, sequential
):
    monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
    revoked = set()
    calls = []

    def local_path(asset):
        if asset.binding in revoked:
            raise ValueError("revoked")
        return Path(asset.name)

    monkeypatch.setattr(LocalAssetRef, "local_path", local_path)
    monkeypatch.setattr(LocalAssetRef, "read_bytes", lambda _: b"{}")

    opened = []

    class Backend:
        def __init__(self, device_ordinal, budget_gib):
            self.device_ordinal = device_ordinal
            opened.append((device_ordinal, budget_gib))

    class Encoder:
        def __init__(self, backend, path):
            self.backend = backend

        def encode_buffer(self, ids):
            return memoryview(bytes(24)).cast("f", (2, 3))

    loads = []

    class Sampler:
        @staticmethod
        def host_capacities(path, *, encoder):
            assert path == Path("encoder" if encoder else "model")
            return (90 if encoder else 120), 0

        def __init__(self, path, *, backends):
            loads.append(len(backends))

        def ensure_backends(self, backends):
            self.ordinals = [b.device_ordinal for b in backends]

        def sample_empty_av(self, pos, neg, **kw):
            assert pos.shape == (2, 3) and (neg is None) == (kw["cfg"] == 1)
            assert self.ordinals == ([0, 1] if kw["windows"] or neg is not None else [0])
            assert (kw["frames"], kw["height"], kw["width"], kw["audio_frames"]) == (12, 8, 12, 65)
            if kw["cancelled"] is not None and kw["cancelled"]():
                raise RuntimeError("sampling cancelled")
            calls.append(kw["windows"])
            return (
                memoryview(bytes(4 * 24 * 12 * 8 * 12)).cast("f", (1, 24, 12, 8, 12)),
                memoryview(bytes(4 * 32 * 2 * 65)).cast("f", (1, 32, 2, 65)),
            )

    tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[1, 2]))
    modules = {
        "tokenizers": SimpleNamespace(
            Tokenizer=SimpleNamespace(from_buffer=lambda data: tokenizer)
        ),
        "dinkster_runtime": SimpleNamespace(
            DinksterBackend=Backend,
            DinksterDiffusionSampler=Sampler,
            DinksterQwen3VlEncoder=Encoder,
            hold_host_weights=lambda models: nullcontext(120),
        ),
    }
    monkeypatch.setattr(native, "import_module", modules.__getitem__)
    monkeypatch.setattr(native_memory, "import_module", modules.__getitem__)
    assets = {k: LocalAssetRef(k, k, 2, k) for k in ("model", "encoder", "tokenizer")}
    loaded = native.LoadNativeMiniMaxH3.execute(**assets, devices=2)
    base = loaded["MODEL"]
    assert base._dinkster_reservation_plan[1:4] == (120, 2, 0)
    assert loaded["CLIP"]._dinkster_reservation_plan[1:4] == (90, 1, 2)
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

    def sample(model, cfg=1.0):
        invocation = SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": SimpleNamespace(
                    meta={"reservationPlan": model._dinkster_reservation_plan}
                ),
                "cfg": SimpleNamespace(resolve=lambda: cfg),
                "positive": SimpleNamespace(meta={"storage_bytes": 24}),
                "negative": SimpleNamespace(meta={"storage_bytes": 36}),
            },
        )
        with ExitStack() as holds:
            requests = plan_for_invocation(native_memory.plan_reservations, invocation, holds)
            assert ("vram:cuda:1" in {r.residency for r in requests}) == (
                model is windowed or cfg != 1
            )
            expected = (0 if loads else 120) + (24 if cfg == 1 else 60)
            assert next(r.nbytes for r in requests if r.residency == "ram") == expected
        return KSampler.execute(
            model=model,
            seed=42,
            steps=2,
            cfg=cfg,
            sampler_name="res_multistep",
            scheduler="simple",
            positive=text,
            negative=text,
            latent_image=decode_latent(encode_latent(latent)),
            denoise=1.0,
        )["LATENT"]

    assert sample(base) == latent
    assert opened == [(0, 24)]
    calls.clear()
    with (
        use_execution_context(ExecutionContext(None, None, cancelled=lambda: True)),
        pytest.raises(RuntimeError, match="sampling cancelled"),
    ):
        sample(windowed)
    assert sample(windowed) == sample(base) == sample(base, cfg=3.0) == latent
    assert loads == [1]
    assert opened == [(0, 24), (1, 24)]
    assert calls[0]["temporal"]["context_length"] == 7
    assert calls[0]["temporal"]["context_overlap"] == 2
    assert calls[0]["temporal"]["freenoise"] is (freenoise and not sequential)
    assert calls[0]["sequential_steps"] == sequential
    assert calls[0]["sequential_carry"] == 7
    assert calls[1] is None
    revoked.add("model")
    with pytest.raises(ValueError, match="revoked"):
        sample(base)
    for name in ("encoder", "tokenizer"):
        revoked.clear()
        revoked.add(name)
        with pytest.raises(ValueError, match="revoked"):
            encode()
