"""Native pool accounting uses physical identities without owning decoders."""

import asyncio
import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
from dinkster_api.v1 import LocalAssetRef, PressureSignal, ReservationRequest
from dinkster_llm import qwen3
from dinkster_memory import resident
from dinkster_memory.reservations import invocation_grants, plan_for_invocation
from dinkster_pack_helpers import native_memory, native_ranks
from dinkster_pack_helpers.native_memory import NativePoolConsumer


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


CAPACITY = 16 << 30


class _Worker:
    """A direct caller's process with a stand-in runtime: the backends the shared pool
    opened with the budget each was given, the engines the pack built, and the layouts
    the runtime was asked for. `devices` is how many CUDA devices the runtime sees."""

    def __init__(self, monkeypatch, *, devices=1):
        self.opened = []
        self.engines = []
        self.laid_out = []
        self.pool = NativePoolConsumer()
        self.residents = resident.ResidentPool()
        self.revoked = set()
        # Whether the runtime fails to measure a device it sees.
        self.unmeasured = False
        worker = self

        class Opened(Backend):
            def __init__(self, *, device_ordinal, budget_gib=None):
                super().__init__(device_ordinal)
                self.budget = None if budget_gib is None else round(budget_gib * (1 << 30))
                worker.opened.append(self)

            def set_host_reclaimer(self, reclaimer):
                pass

        class Engine:
            def __init__(self, backends, path, *, grant, mode):
                self.backends, self.path, self.grant, self.mode = backends, path, grant, mode
                worker.engines.append(self)

            def mapped_bytes_by_rank(self):
                return [0] * len(self.backends)

            def generate(self, prompt_ids, *, grant, **sampling):
                assert grant is self.grant is None, "a direct caller passes no grant"
                return [*prompt_ids, sampling["max_new_tokens"]], {}

        class TextModel:
            """What the runtime's text model does with the engine the pack hands it."""

            def __init__(self, *, weights, config, tokenizer, get_engine):
                self.tokenizer = tokenizer
                self.engine = get_engine()
                self._dinkster_resident_refs = (self.engine,)

            def with_execution_preferences(self, **preferences):
                other = copy.copy(self)
                other.engine = self.engine.with_execution_preferences(**preferences)
                return other

            def generate(self, prompt_ids):
                return self.engine.generate(prompt_ids, max_new_tokens=8)[0]

        def capacity(ordinal):
            if not devices or self.unmeasured:
                raise OSError("Could not load CUDA driver library")
            return CAPACITY

        def text_encoder_ranks(weights, budgets, *, strategy, ordinals):
            self.laid_out.append((weights, budgets, strategy))
            asked = strategy.rsplit(":", 1)[-1]
            split = "single" if asked == "auto" or len(budgets) == 1 else asked
            return SimpleNamespace(devices=tuple(range(len(budgets))), split=split, reason="")

        runtime = SimpleNamespace(
            cuda_visible_device_count=lambda: devices,
            cuda_device_capacity=capacity,
            DinksterBackend=Opened,
            DinksterLlmEngine=Engine,
            text_encoder_ranks=text_encoder_ranks,
            host_weight_bytes_by_model=lambda models: [0] * len(models),
        )
        modules = {
            "dinkster_runtime": runtime,
            "dinkster_runtime.patcher": runtime,
            "dinkster_runtime.qwen3": SimpleNamespace(Qwen3TextEncoder=TextModel),
        }
        monkeypatch.setenv("DK_BACKEND", "auto")
        monkeypatch.setattr(resident, "_pool", self.residents)
        for module in (qwen3, native_memory):
            monkeypatch.setattr(module, "import_module", modules.__getitem__)
            monkeypatch.setattr(module, "native_pool", self.pool)
        monkeypatch.setattr(native_ranks, "native_pool", self.pool)

        def local_path(asset):
            if asset.binding in self.revoked:
                raise ValueError("revoked")
            return Path(asset.name)

        monkeypatch.setattr(LocalAssetRef, "local_path", local_path)
        self.weights = LocalAssetRef("weights", "weights.safetensors", 100, "weights")
        self.config = LocalAssetRef("config", "config.json", 20, "config")
        self.tokenizer = LocalAssetRef("tok1", "tokenizer.json", 17, "tokenizer")

    def load(self, tokenizer=None):
        return qwen3.LoadQwen3.execute(
            weights=self.weights, config=self.config, tokenizer=tokenizer or self.tokenizer
        )["CLIP"]

    def plan(self, node_type, **inputs):
        """What the worker would reserve for a call of `node_type`."""
        invocation = SimpleNamespace(node_type=node_type, inputs=inputs)
        with ExitStack() as holds:
            return plan_for_invocation(qwen3.plan_reservations, invocation, holds)


def _input(value, **meta):
    return SimpleNamespace(meta=meta, resolve=lambda: value)


def test_the_loader_keeps_the_tokenizer_and_loads_no_model(monkeypatch):
    worker = _Worker(monkeypatch)
    assets = {
        "weights": _input(worker.weights),
        "config": _input(worker.config),
        "tokenizer": _input(worker.tokenizer),
    }
    assert worker.plan("dinkster.llm.load_qwen3", **assets) == (ReservationRequest("ram", 17),)

    first = worker.load()
    assert worker.load() is first
    second = worker.load(LocalAssetRef("tok2", "tokenizer2.json", 29, "tokenizer2"))
    assert second is not first and second.engine == first.engine
    # The tokenizers are this pack's residents. The model is the shared pool's once a
    # call has loaded it, and the call that generates plans it.
    assert worker.residents.footprint("ram") == 46
    assert first._dinkster_resident_refs == () and first._dinkster_reservation_plan == "native"
    assert worker.opened == [] and worker.engines == []
    # A text model that is resident needs nothing reserved again.
    assert worker.plan("dinkster.llm.load_qwen3", **assets) == ()

    worker.revoked.add("weights")
    with pytest.raises(ValueError, match="revoked"):
        worker.load()
    with pytest.raises(ValueError, match="revoked"):
        first.generate([1, 2])
    assert worker.opened == [] and worker.engines == []


@pytest.mark.parametrize("devices", [1, 0], ids=["cuda", "no_cuda_device"])
def test_a_direct_caller_generates_on_the_shared_pools_backend(monkeypatch, devices):
    """Outside a worker that manages memory the first generation loads the model whole
    on the shared pool's backend with no grant, and later ones find it there, whichever
    tokenizer they came with. A worker that sees no CUDA device computes in host memory
    on a backend the runtime sizes itself."""
    worker = _Worker(monkeypatch, devices=devices)
    first = worker.load()
    second = worker.load(LocalAssetRef("tok2", "tokenizer2.json", 29, "tokenizer2"))

    assert first.generate([1, 2]) == [1, 2, 8]
    (backend,) = worker.opened
    (engine,) = worker.engines
    assert backend.budget == (CAPACITY if devices else None) and backend.device_ordinal == 0
    assert (engine.backends, engine.path, engine.mode) == (
        (backend,),
        Path("weights.safetensors"),
        "single",
    )
    assert second.generate([3]) == [3, 8]
    assert worker.opened == [backend] and worker.engines == [engine]
    # Another file is another model, on the same backend.
    worker.weights = LocalAssetRef("other", "other.safetensors", 100, "other")
    assert worker.load().generate([4]) == [4, 8]
    assert [made.path.name for made in worker.engines] == [
        "weights.safetensors",
        "other.safetensors",
    ]
    assert worker.opened == [backend]
    # A model without preferences asks the runtime for no layout.
    assert worker.laid_out == []


def test_a_cuda_device_the_runtime_cannot_measure_opens_no_backend(monkeypatch):
    worker = _Worker(monkeypatch)
    worker.unmeasured = True
    with pytest.raises(OSError, match="Could not load CUDA driver library"):
        worker.load().generate([1])
    assert worker.opened == [] and worker.engines == []


def test_execution_preferences_lay_the_model_out_as_the_runtime_chooses(monkeypatch):
    worker = _Worker(monkeypatch, devices=2)
    whole = worker.load()
    pipeline = whole.with_execution_preferences(max_gpus=2, strategy="require:pp")
    assert whole.engine == qwen3.NativeQwen3Decoder(worker.weights)

    assert pipeline.generate([5]) == [5, 8]
    ((weights, budgets, strategy),) = worker.laid_out[-1:]
    assert weights == [{"kind": "qwen3_llm.generation", "path": Path("weights.safetensors")}]
    assert (budgets, strategy) == ([CAPACITY, CAPACITY], "require:pp")
    (engine,) = worker.engines
    assert [backend.device_ordinal for backend in engine.backends] == [0, 1]
    assert engine.mode == "pp"
    # The whole model of the same file is another resident.
    assert whole.generate([5]) == [5, 8]
    assert [made.mode for made in worker.engines] == ["pp", "single"]
    assert len(worker.opened) == 2

    # A chosen GPU holds the whole model, apart from the one on the first device.
    chosen = whole.with_execution_preferences(max_gpus=None, strategy="auto", device=1)
    assert chosen.generate([5]) == [5, 8]
    (*_, engine) = worker.engines
    assert [backend.device_ordinal for backend in engine.backends] == [1]
    assert engine.mode == "single" and len(worker.engines) == 3 and len(worker.opened) == 2

    # Tensor parallel ranks are declared with the weights, as the runtime counts them.
    ranks = whole.with_execution_preferences(max_gpus=2, strategy="tp").engine
    plan = ranks.native_host_plan()
    assert plan.weights == (
        {"kind": "qwen3_llm.generation", "path": Path("weights.safetensors"), "tp_ranks": 2},
    )
    assert plan.encoder[:2] == ((0, 1), "tp") and plan.key != whole.engine.native_host_plan().key


def test_only_a_native_text_model_is_planned_by_the_node_that_generates(monkeypatch):
    worker = _Worker(monkeypatch)
    clip = worker.load()
    generate = "dinkster.llm.text_generate_v2"
    # A text model the inference library runs reserves through its own patcher.
    assert worker.plan(generate, clip=_input(object())) == ()
    assert worker.plan("dinkster.llm.open_model_state") == ()
    assert worker.plan("dinkster.other.node", clip=_input(clip, reservationPlan="native")) == ()
    assert worker.opened == [] and worker.engines == []


def test_a_worker_that_manages_memory_refuses_the_cpu_backend_when_it_plans(monkeypatch):
    """The shared pool reserves CUDA devices. A model that computes in host memory is
    refused by name when its call is planned, before anything is reserved or opened."""
    worker = _Worker(monkeypatch, devices=0)
    clip = worker.load()
    with pytest.raises(MemoryError, match="grants native models CUDA devices only"):
        worker.plan("dinkster.llm.text_generate_v2", clip=_input(clip, reservationPlan="native"))
    with invocation_grants(), pytest.raises(MemoryError, match="planned no native weights"):
        clip.generate([1])
    assert worker.opened == [] and worker.engines == []
