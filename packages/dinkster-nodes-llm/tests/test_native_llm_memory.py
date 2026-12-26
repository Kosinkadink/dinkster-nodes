"""Native pool accounting uses physical identities without owning decoders."""

import asyncio
import contextvars
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from dinkster_api.v1 import LocalAssetRef, PressureSignal, ReservationRequest
from dinkster_llm import qwen3
from dinkster_memory import resident
from dinkster_memory.reservations import invocation_grants
from dinkster_pack_helpers.native_memory import NativePoolConsumer
from dinkster_values import ResourcePins, resident_resource_id


class Backend:
    def __init__(self, device_ordinal=0, *, snapshot=None):
        self.device_ordinal = device_ordinal
        self._handle = object()
        self.snapshot = (
            snapshot
            if snapshot is not None
            else {
                "revision": 1,
                "host_pool": 1,
                "host_bytes": 80,
                "device_pool": 2,
                "device_uuid": "GPU-a",
                "device_bytes": 150,
                "shared_context_bytes": 0,
            }
        )
        self.idle_device = 35
        self.idle_host = 23
        self.concurrent_allocation = 0
        self.unrelated_release = 0

    @property
    def allocated_vmm_bytes(self):
        return self.snapshot["device_bytes"]

    @staticmethod
    def idle_context_bytes(ordinal):
        return 0

    @staticmethod
    def last_process_vram_bytes(ordinal):
        return None if ordinal == 0 else 0

    def pool_residency(self):
        return dict(self.snapshot)

    def reclaim_vram(self, nbytes):
        released = min(self.idle_device, nbytes)
        self.idle_device -= released
        self.snapshot["device_bytes"] -= released
        self.snapshot["device_bytes"] += self.concurrent_allocation
        self.snapshot["device_bytes"] -= self.unrelated_release
        self.concurrent_allocation = 0
        self.unrelated_release = 0
        self.snapshot["revision"] += 1
        return released

    def release_host_ram(self, nbytes):
        released = min(self.idle_host, nbytes)
        self.idle_host -= released
        self.snapshot["host_bytes"] -= released
        self.snapshot["host_bytes"] -= self.unrelated_release
        self.unrelated_release = 0
        self.snapshot["revision"] += 1
        return released


def test_full_release_trims_idle_storage_only_after_the_last_device_lease():
    consumer = NativePoolConsumer()
    backend = Backend()
    consumer.track(backend)
    with consumer.use_devices(2):
        assert asyncio.run(consumer.full_release()).status == "busy"
        assert (backend.idle_host, backend.idle_device) == (23, 35)
    assert asyncio.run(consumer.full_release()).status == "complete"
    assert (backend.idle_host, backend.idle_device) == (0, 0)
    assert consumer.footprint("ram") == 57
    assert consumer.footprint("vram:cuda:0") == 115


def test_rank_callback_only_reaches_the_active_device_lease():
    consumer = NativePoolConsumer()
    reclaim = consumer.peer_reclaimer(1)
    calls = []

    def peer(device, size):
        calls.append((device, size))
        return 23

    with ThreadPoolExecutor(1) as rank:
        with invocation_grants(peer), consumer.use_devices(1):
            assert rank.submit(reclaim, 40).result() == 0
        with invocation_grants(peer), consumer.use_devices(2):
            assert rank.submit(reclaim, 40).result() == 23
        assert rank.submit(reclaim, 40).result() == 0
    assert calls == [("vram:cuda:1", 40)]


def test_cpu_workspace_and_shared_weights_are_distinct_ram_pools():
    consumer = NativePoolConsumer()
    backend = Backend()
    backend.snapshot.update(device_uuid="cpu", device_pool=1)
    consumer.track(backend)
    assert consumer.device_uuids() == {}
    assert consumer.footprint_devices() == ("ram",)
    assert consumer.footprint("ram") == 230
    assert asyncio.run(consumer.shed(PressureSignal("ram", 50))) == 50
    assert backend.idle_host == 0 and backend.idle_device == 8


def test_independent_budgets_share_one_context_and_all_pool_pages():
    consumer = NativePoolConsumer()
    first, second = Backend(), Backend()
    for backend in (first, second):
        backend.snapshot.update(shared_context_bytes=50)
        consumer.track(backend)
    assert consumer.footprint("vram:cuda:0") == 200
    assert consumer.unmeasured_process_devices() == ("vram:cuda:0",)
    first._handle = None
    second.snapshot.update(device_bytes=75)
    assert consumer.footprint("vram:cuda:0") == 125
    second._handle = None
    assert consumer.footprint("vram:cuda:0") == 0
    assert consumer.unmeasured_process_devices() == ("vram:cuda:0",)


@pytest.mark.parametrize("reverse", [False, True])
def test_newest_shared_pools_and_distinct_devices(reverse):
    consumer = NativePoolConsumer()
    old = Backend()
    current = Backend(snapshot={**old.snapshot, "revision": 3, "device_bytes": 120})
    other = Backend(
        2,
        snapshot={
            **old.snapshot,
            "revision": 2,
            "host_bytes": 99,
            "device_uuid": "GPU-b",
            "device_bytes": 230,
        },
    )
    backends = [old, current, other]
    for backend in reversed(backends) if reverse else backends:
        consumer.track(backend)
        consumer.track(backend)
    assert consumer.footprint_devices() == ("ram", "vram:cuda:0", "vram:cuda:2")
    assert consumer.footprint("ram") == 80
    assert consumer.footprint("vram:cuda:0") == 120
    assert consumer.footprint("vram:cuda:2") == 230
    assert consumer.footprint("vram:cuda:1") == 0
    assert consumer.device_uuids() == {"vram:cuda:0": "GPU-a", "vram:cuda:2": "GPU-b"}
    # An alias for the same physical pool must not introduce a second charge.
    alias = Backend(5, snapshot={**current.snapshot, "revision": 4, "device_bytes": 110})
    consumer.track(alias)
    assert consumer.footprint("vram:cuda:0") == 0
    assert consumer.footprint("vram:cuda:5") == 110
    alias._handle = None
    assert consumer.footprint("vram:cuda:5") == 0
    assert consumer.footprint("vram:cuda:0") == 120


@pytest.mark.parametrize("device,expected", [("ram", 23), ("vram:cuda:0", 24)])
def test_shed_measures_idle_net_delta_without_dropping_references(device, expected):
    consumer = NativePoolConsumer()
    backend = Backend()
    backend.concurrent_allocation = 11
    shared = Backend(snapshot=backend.snapshot)
    other = Backend(2, snapshot={**backend.snapshot, "device_uuid": "GPU-b"})
    for handle in (backend, shared, other):
        consumer.track(handle)
    before = consumer.footprint(device)
    with consumer.use_devices(1):
        assert asyncio.run(consumer.shed(PressureSignal("vram:cuda:0", 100))) == 0
        assert consumer.footprint(device) == before
    assert asyncio.run(consumer.shed(PressureSignal(device, 100))) == expected
    assert consumer.footprint(device) == before - expected
    assert consumer.footprint("vram:cuda:2") == 150
    assert backend.snapshot["device_bytes"] >= 115  # Live device storage survives.
    assert backend.snapshot["host_bytes"] >= 57
    assert asyncio.run(consumer.shed(PressureSignal(device, 100))) == 0
    assert asyncio.run(consumer.shed(PressureSignal(device, 100, items=("decoder",)))) == 0
    assert asyncio.run(consumer.shed(PressureSignal(device, 0))) == 0
    assert asyncio.run(consumer.shed(PressureSignal("disk", 100))) == 0


@pytest.mark.parametrize("device,expected", [("ram", 23), ("vram:cuda:0", 35)])
@pytest.mark.parametrize("idle", [True, False])
def test_unrelated_release_is_not_credited(device, expected, idle):
    consumer = NativePoolConsumer()
    backend = Backend()
    backend.unrelated_release = 13
    if not idle:
        backend.idle_host = backend.idle_device = 0
        expected = 0
    consumer.track(backend)
    before = consumer.footprint(device)
    assert asyncio.run(consumer.shed(PressureSignal(device, 100))) == expected
    assert before - consumer.footprint(device) == expected + 13


def test_reclaim_leaves_event_loop_and_backend_registration_responsive():
    entered = threading.Event()
    release = threading.Event()
    progressed = threading.Event()

    class BlockingBackend(Backend):
        def reclaim_vram(self, nbytes):
            entered.set()
            assert release.wait(10)
            return super().reclaim_vram(nbytes)

    backend = BlockingBackend()
    consumer = NativePoolConsumer()
    consumer.track(backend)

    async def run():
        first = asyncio.create_task(consumer.shed(PressureSignal("vram:cuda:0", 100)))
        assert await asyncio.to_thread(entered.wait, 10)
        other = Backend(2, snapshot={**backend.snapshot, "device_uuid": "GPU-b"})
        consumer.track(other)
        second = asyncio.create_task(consumer.shed(PressureSignal("vram:cuda:0", 100)))
        progressed.set()
        return sum(await asyncio.gather(first, second))

    # The outer thread can release a deliberately blocked native call even if
    # a regression stalls the event loop or registration behind its registry lock.
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(asyncio.run, run())
        try:
            assert entered.wait(10)
            assert progressed.wait(10)
        finally:
            release.set()
        assert result.result(timeout=10) == 35


def test_concurrent_shedding_does_not_credit_the_same_bytes_twice():
    entered = threading.Event()
    release = threading.Event()
    second_started = threading.Event()

    class BlockingBackend(Backend):
        def reclaim_vram(self, nbytes):
            entered.set()
            assert release.wait(10)
            return super().reclaim_vram(nbytes)

    backend = BlockingBackend()
    consumer = NativePoolConsumer()
    consumer.track(backend)

    def shed(second=False):
        if second:
            second_started.set()
        return asyncio.run(consumer.shed(PressureSignal("vram:cuda:0", 100)))

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(shed)
        try:
            assert entered.wait(10)
            second = executor.submit(shed, True)
            assert second_started.wait(10)
        finally:
            release.set()
        assert first.result(timeout=10) + second.result(timeout=10) == 35
    assert consumer.footprint("vram:cuda:0") == 115


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_loader_plans_before_backend_creation(monkeypatch, device):
    monkeypatch.setenv("DK_BACKEND", "auto")
    monkeypatch.setattr(LocalAssetRef, "local_path", lambda asset: Path(asset.name))

    def estimate(path, *, devices):
        assert path == Path("weights.safetensors") and devices == (device,)
        return {"host_bytes": 71, "devices": {device: {"workspace_bytes": 19, "kv_bytes": 23}}}

    runtime = SimpleNamespace(
        cuda_visible_device_count=lambda: int(device != "cpu"),
        DinksterLlmEngine=SimpleNamespace(estimate_generation=estimate),
    )
    monkeypatch.setattr(qwen3, "import_module", lambda _: runtime)
    weights = LocalAssetRef("weights", "weights.safetensors", 100, "weights")
    tokenizer = LocalAssetRef("tok1", "tokenizer.json", 17, "tokenizer")
    invocation = SimpleNamespace(
        node_type="dinkster.llm.load_qwen3",
        inputs={
            "weights": SimpleNamespace(resolve=lambda: weights),
            "config": SimpleNamespace(resolve=lambda: LocalAssetRef("c", "config.json", 20, "c")),
            "tokenizer": SimpleNamespace(resolve=lambda: tokenizer),
        },
    )
    expected = (ReservationRequest("ram", 88),)
    if device != "cpu":
        expected += (ReservationRequest("vram:cuda:0", 42),)
    assert qwen3.plan_reservations(invocation) == expected
    invocation.node_type = "dinkster.llm.text_generate"
    assert qwen3.plan_reservations(invocation) == ()


def test_loader_reuses_decoder_preserves_gates_and_does_not_retain_it(monkeypatch):
    pool = resident.ResidentPool()
    consumer = NativePoolConsumer()
    monkeypatch.setattr(resident, "_pool", pool)
    monkeypatch.setattr(qwen3, "native_pool", consumer)
    monkeypatch.setenv("DK_BACKEND", "auto")
    revoked = set()

    def local_path(asset):
        if asset.binding in revoked:
            raise ValueError("revoked")
        return Path(asset.name)

    monkeypatch.setattr(LocalAssetRef, "local_path", local_path)

    class Engine:
        def __init__(self, backend, path):
            self.backend = backend

    class Encoder:
        def __init__(self, *, weights, config, tokenizer, get_engine, authorize):
            self.engine = get_engine()
            self._dinkster_resident_refs = (self.engine,)

    modules = {
        "dinkster_runtime.patcher": SimpleNamespace(
            DinksterBackend=Backend, DinksterLlmEngine=Engine, cuda_visible_device_count=lambda: 1
        ),
        "dinkster_runtime.qwen3": SimpleNamespace(Qwen3TextEncoder=Encoder),
    }
    monkeypatch.setattr(qwen3, "import_module", modules.__getitem__)
    weights = LocalAssetRef("weights", "weights.safetensors", 100, "weights")
    config = LocalAssetRef("config", "config.json", 20, "config")
    tokenizer = LocalAssetRef("tok1", "tokenizer.json", 17, "tokenizer")
    tokenizer2 = LocalAssetRef("tok2", "tokenizer2.json", 29, "tokenizer2")

    first = qwen3.LoadQwen3.execute(weights=weights, config=config, tokenizer=tokenizer)["CLIP"]
    assert (
        qwen3.LoadQwen3.execute(weights=weights, config=config, tokenizer=tokenizer)["CLIP"]
        is first
    )
    second = qwen3.LoadQwen3.execute(weights=weights, config=config, tokenizer=tokenizer2)["CLIP"]
    assert isinstance(first, Encoder)
    assert isinstance(second, Encoder)
    assert first is not second
    assert first.engine is second.engine
    assert pool.footprint("ram") == 46  # Tokenizers only; native host bytes are separate.
    assert consumer.footprint("ram") == 80
    revoked.add("weights")
    with pytest.raises(ValueError, match="revoked"):
        qwen3.LoadQwen3.execute(weights=weights, config=config, tokenizer=tokenizer)

    decoder = first.engine
    reference = weakref.ref(decoder)
    backend_ref = weakref.ref(decoder.backend)
    pins = ResourcePins()
    pool.register_pins(pins)
    resource_id = resident_resource_id(pool.rid_for(decoder))
    assert pins.pin(resource_id)
    assert not pool.release_resident(decoder)
    pins.unpin(resource_id)
    invalidation_blocked = True

    def refuse_invalidation(resource_id):
        if invalidation_blocked:
            raise ValueError("reference still held")

    pool.register_invalidator(refuse_invalidation)
    assert not pool.release_resident(decoder)
    assert len(pool) == 3
    # The resident pool owns the lifetime, never the native consumer.
    invalidation_blocked = False
    assert pool.release_resident(decoder)
    assert len(pool) == 0
    del first, second, decoder
    gc.collect()
    assert reference() is None
    assert backend_ref() is None
    assert consumer.footprint_devices() == ()
    assert consumer.footprint("ram") == 0


def test_a_call_the_worker_manages_gets_no_qwen3_model_and_a_direct_caller_does(monkeypatch):
    monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
    monkeypatch.setattr(qwen3, "native_pool", NativePoolConsumer())
    monkeypatch.setenv("DK_BACKEND", "cpu")
    resolved = []
    monkeypatch.setattr(
        LocalAssetRef, "local_path", lambda asset: resolved.append(asset) or Path(asset.name)
    )
    opened = []

    class Engine:
        def __init__(self, backend, path):
            self.backend = backend

    class Encoder:
        def __init__(self, *, weights, config, tokenizer, get_engine, authorize):
            self.get_engine = get_engine
            self.authorize = authorize
            self.engine = get_engine()
            self._dinkster_resident_refs = (self.engine,)

    def open_backend():
        opened.append(Backend())
        return opened[-1]

    modules = {
        "dinkster_runtime.patcher": SimpleNamespace(
            DinksterBackend=open_backend, DinksterLlmEngine=Engine
        ),
        "dinkster_runtime.qwen3": SimpleNamespace(Qwen3TextEncoder=Encoder),
    }
    monkeypatch.setattr(qwen3, "import_module", modules.__getitem__)
    assets = {
        name: LocalAssetRef(name, f"{name}.bin", 10, name)
        for name in ("weights", "config", "tokenizer")
    }

    def load():
        return qwen3.LoadQwen3.execute(**assets)["CLIP"]

    refusal = pytest.raises(MemoryError, match="does not run under a memory grant")
    # A warm plan is an empty grant; a grant of any size is no more of a plan for it.
    for granted in ({}, {"ram": 1 << 40, "vram:cuda:0": 1 << 40}):
        with invocation_grants() as grants, refusal:
            grants.update(granted)
            load()
    assert opened == [] and resolved == []

    clip = load()
    assert len(opened) == 1
    clip.authorize()
    assert clip.get_engine() is clip.engine

    # The model a direct caller loaded is no more a managed call's than a new one, nor
    # the copy of a managed call's context's once that call has ended.
    for use in (load, clip.get_engine, clip.authorize):
        with invocation_grants(), refusal:
            ended = contextvars.copy_context()
            use()
        with refusal:
            ended.run(use)
    assert len(opened) == 1
    assert load() is clip
