"""In a worker that manages memory, native models load and run only under the grant of
a call that planned them."""

import contextvars
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dinkster_api.v1 import InvocationView, LocalAssetRef
from dinkster_flux import native as flux
from dinkster_memory import resident
from dinkster_memory.reservations import invocation_grants, plan_for_invocation
from dinkster_minimax import native as minimax
from dinkster_pack_helpers import native_memory

_GIB = 1 << 30


class _Grant:
    """The runtime's grant for one call, open until its planner's holds are released."""

    def __init__(self, weights, call):
        self.weights = weights
        self.call = call
        self.required, self.persistent = 50, 300
        self.open = True
        self.assigned = []
        self.loaded = lambda model: None

    def assign(self, backend, nbytes):
        assert self.open
        self.assigned.append((backend, nbytes))
        return nbytes


class _Model:
    """A runtime model that records the grant it loaded with and each grant bound later."""

    mapped_vmm_bytes = 0

    def __init__(self, backend, *paths, grant):
        assert grant is not None and grant.open and (backend, _GIB) in grant.assigned
        self.backend = backend
        self.paths = paths
        self.grants = [grant]

    def bind(self, grant):
        assert grant.open
        self.grants.append(grant)

    def _run(self):
        assert self.grants[-1].open, "ran under a grant that has closed"

    def decode(self, latent):
        self._run()
        return memoryview(bytearray(4 * 3 * 16 * 16)).cast("f", (1, 3, 16, 16))

    def encode_buffer(self, ids):
        self._run()
        return memoryview(bytes(24)).cast("f", (2, 3))


@pytest.fixture
def worker(monkeypatch):
    """A worker with a fake runtime. Returns the grants it opened and the backends and
    models it created."""
    grants, backends, models = [], [], []

    @contextmanager
    def managed_grant(weights, **call):
        grant = _Grant(weights, call)
        grants.append(grant)
        try:
            yield grant
        finally:
            grant.open = False

    class Backend:
        def __init__(self, budget_gib, device_ordinal):
            self.device_ordinal = device_ordinal
            self.resized = []
            backends.append(self)

        def resize_budget(self, limit):
            self.resized.append(limit)

        def set_host_reclaimer(self, callback):
            pass

    def model(*args, **kwargs):
        models.append(_Model(*args, **kwargs))
        return models[-1]

    runtime = SimpleNamespace(
        managed_grant=managed_grant,
        cuda_device_capacity=lambda ordinal: 8 * _GIB,
        DinksterBackend=Backend,
        DinksterFluxVae=model,
        DinksterQwen3VlEncoder=model,
        host_weight_bytes_by_model=lambda loaded: [0] * len(loaded),
    )
    pool = native_memory.NativePoolConsumer()

    def imported(name):
        return runtime if name == "dinkster_runtime" else import_module(name)

    for module in (native_memory, flux, minimax):
        monkeypatch.setattr(module, "import_module", imported)
        monkeypatch.setattr(module, "native_pool", pool)
    monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
    monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
    monkeypatch.setattr(LocalAssetRef, "local_path", lambda item: Path(item.name))
    monkeypatch.setattr(minimax, "MIXED_WORKER", False)
    return SimpleNamespace(grants=grants, backends=backends, models=models)


@contextmanager
def _managed_call(planner, invocation):
    """One call as the worker runs it: plan, grant memory, execute, then release."""
    assert isinstance(invocation, InvocationView)
    with ExitStack() as holds, invocation_grants() as granted:
        if planner is not None:
            plan_for_invocation(planner, invocation, holds)
        granted.update({"ram": _GIB, "vram:cuda:0": _GIB})
        yield


def _flux_decode():
    vae = flux.NativeFluxVae(LocalAssetRef("vae", "vae", 1, "vae"))
    samples = {"samples": torch.zeros(1, 16, 2, 2)}
    invocation = SimpleNamespace(
        node_type="decode", inputs={"samples": SimpleNamespace(meta={"shape": [1, 16, 2, 2]})}
    )
    declared = {"kind": "autoencoder_kl.decoder", "path": Path("vae"), "latent": [1, 2, 2]}
    return (
        lambda view: vae.plan_native_decode(view, "video"),
        invocation,
        lambda: vae.decode_native(samples, "video"),
        declared,
    )


def _minimax_encode():
    clip = minimax.NativeClip(LocalAssetRef("qwen", "qwen", 1, "qwen"), None)
    handle = SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: clip)
    invocation = SimpleNamespace(
        node_type="dinkster.conditioning.clip_text_encode", inputs={"clip": handle}
    )
    declared = {"kind": "qwen3_vl.text", "path": Path("qwen")}
    return (
        native_memory.plan_reservations,
        invocation,
        lambda: clip.encode_from_tokens_scheduled([1, 2]),
        declared,
    )


@pytest.mark.parametrize("stage", [_flux_decode, _minimax_encode])
def test_a_native_model_loads_and_runs_only_under_the_grant_of_a_call_that_planned_it(
    worker, stage
):
    planner, invocation, run, declared = stage()

    # A call the worker manages that planned no native weights has no grant. It is
    # refused before a backend is opened, a model is loaded or a grant is asked for.
    with _managed_call(None, invocation), pytest.raises(MemoryError, match="planned no native"):
        run()
    assert not worker.grants and not worker.backends and not worker.models

    # A planned call's grant declares its weights, is given the device with the
    # call's budget, and is what the model loads with.
    with _managed_call(planner, invocation):
        run()
        (first,) = worker.grants
        (backend,) = worker.backends
        (model,) = worker.models
        assert first.weights == [declared]
        assert first.assigned == [(backend, _GIB)]
        assert model.grants[0] is first
    assert not first.open

    # The next call finds the model loaded and binds its own grant before running it.
    with _managed_call(planner, invocation):
        run()
        second = worker.grants[-1]
        assert second is not first and second.assigned == [(backend, _GIB)]
        assert worker.models == [model] and model.grants[-1] is second

    # The loaded model does not let a later unplanned call through.
    with _managed_call(None, invocation), pytest.raises(MemoryError, match="planned no native"):
        run()
    assert len(worker.grants) == 2


def test_an_unplanned_call_gets_nothing_of_the_memory_a_loaded_backend_already_holds(worker):
    """A backend that stays loaded holds device memory the pool counts as reusable. A
    call the worker manages and granted nothing, because it planned nothing, is not
    handed those bytes: it is refused with the backend, its budget and its model as the
    planned call left them."""
    planner, invocation, run, _ = _flux_decode()
    with _managed_call(planner, invocation):
        run()
    (grant,) = worker.grants
    (backend,) = worker.backends
    (model,) = worker.models
    bound = list(model.grants)
    backend._handle = object()
    backend.allocated_vmm_bytes = 64 << 20

    with invocation_grants() as granted:
        assert not granted
        # The pool would open the backend at what it holds for a call that got this far.
        assert native_memory.native_pool.device_budget(0) == 64 << 20
        with pytest.raises(MemoryError, match="planned no native"):
            run()
    assert worker.grants == [grant] and worker.backends == [backend]
    assert backend.resized == [] and grant.assigned == [(backend, _GIB)]
    assert worker.models == [model] and model.grants == bound


def test_a_context_copied_from_a_call_that_ended_gets_no_backend(worker):
    """A thread or task a call started keeps a copy of its context. Once the call has
    ended the copy is refused the backend the call was given, alone and beside a later
    call that is running on it, and that call is not disturbed."""
    planner, invocation, run, _ = _flux_decode()
    with _managed_call(planner, invocation):
        run()
        stale = contextvars.copy_context()
    (grant,) = worker.grants
    (backend,) = worker.backends
    (model,) = worker.models
    bound = list(model.grants)

    def the_stale_copy_asks():
        with pytest.raises(MemoryError, match="planned no native"):
            stale.run(run)
        assert backend.resized == [] and grant.assigned == [(backend, _GIB)]
        assert worker.backends == [backend] and worker.models == [model]

    the_stale_copy_asks()
    assert model.grants == bound
    with _managed_call(planner, invocation):
        run()
        live = worker.grants[-1]
        bound = list(model.grants)
        the_stale_copy_asks()
        assert worker.grants[-1] is live and model.grants == bound
        run()


def test_a_call_that_reserved_native_memory_gets_no_model_that_runs_under_no_grant(worker):
    """A model the runtime holds to no grant is refused to a call from the moment the
    call reserves native memory: before the worker admits it, while it holds its grants,
    once its lease has ended, and in a context copied from it after it is over. A direct
    caller is not refused, before the call or after it."""
    planner, invocation, _, _ = _flux_decode()
    assert isinstance(invocation, InvocationView)
    refusal = pytest.raises(MemoryError, match="does not run under a memory grant")

    def ask():
        native_memory.refuse_unported("A model no grant covers")

    ask()
    with ExitStack() as holds:
        plan_for_invocation(planner, invocation, holds)
        with refusal:
            ask()
        with invocation_grants() as granted:
            granted.update({"ram": _GIB, "vram:cuda:0": _GIB})
            with refusal:
                ask()
        with refusal:
            ask()
        stale = contextvars.copy_context()
    with refusal:
        stale.run(ask)
    ask()


def _stored(nbytes):
    """Conditioning that arrives with the size it was stored at."""
    return SimpleNamespace(meta={"storage_bytes": nbytes})


def _resident(tensor):
    """Conditioning that is still a tensor in the worker and carries no stored size."""
    return SimpleNamespace(meta={}, resolve=lambda: [[tensor, {}]])


_IMAGE = {"shape": [1, 16, 96, 128], "storage_bytes": 786432}


def _sampling(cfg, positive, negative, latent=_IMAGE, streams=()):
    weights = ({"kind": "flux1.diffusion", "path": Path("flux")},)
    plan = native_memory.HostPlan("sampler", weights, streams=streams)
    model = SimpleNamespace(native_host_plan=lambda: plan)
    inputs = {
        "model": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: model),
        "cfg": SimpleNamespace(resolve=lambda: cfg),
        "steps": SimpleNamespace(resolve=lambda: 4),
        "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
        "positive": positive,
        "latent_image": SimpleNamespace(meta=latent),
    }
    if negative is not None:
        inputs["negative"] = negative
    return SimpleNamespace(node_type="dinkster.sampling.k_sampler", inputs=inputs)


_HALF = torch.zeros(1, 2, 3, dtype=torch.float16)


@pytest.mark.parametrize(
    ("cfg", "positive", "negative", "told"),
    [
        (1.0, _stored(20), None, {"cfg": 1.0, "positive": {"storage_bytes": 20}}),
        # At a CFG of one the node hands the sampler no negative, whatever is wired.
        (1.0, _stored(20), _stored(0), {"cfg": 1.0, "positive": {"storage_bytes": 20}}),
        (
            7.0,
            _stored(20),
            _stored(12),
            {"cfg": 7.0, "positive": {"storage_bytes": 20}, "negative": {"storage_bytes": 12}},
        ),
        # A tensor still in the worker has no stored size: the runtime is told its shape.
        (
            7.0,
            _resident(_HALF),
            _stored(12),
            {"cfg": 7.0, "positive": {"shape": [1, 2, 3]}, "negative": {"storage_bytes": 12}},
        ),
        (
            7.0,
            _stored(20),
            _resident(_HALF),
            {"cfg": 7.0, "positive": {"storage_bytes": 20}, "negative": {"shape": [1, 2, 3]}},
        ),
    ],
    ids=["unguided", "unguided_negative_wired", "guided", "resident_positive", "resident_negative"],
)
def test_a_sampling_call_tells_the_runtime_what_each_text_stream_is_and_adds_none_up(
    worker, cfg, positive, negative, told
):
    with _managed_call(native_memory.plan_reservations, _sampling(cfg, positive, negative)):
        (grant,) = worker.grants
        assert grant.call["conditioning"] == told
        # What the sampler's copies come to is the runtime's to work out.
        assert grant.call["extra"] == 0


@pytest.mark.parametrize(
    ("cfg", "positive", "negative"),
    [(1.0, _stored(0), None), (7.0, _stored(20), _stored(0)), (7.0, _stored(True), _stored(12))],
    ids=["positive", "negative", "not_a_size"],
)
def test_a_text_stream_the_sampler_runs_that_cannot_be_described_is_refused_before_admission(
    worker, cfg, positive, negative
):
    with (
        pytest.raises(ValueError, match="Missing native conditioning size"),
        _managed_call(native_memory.plan_reservations, _sampling(cfg, positive, negative)),
    ):
        pass
    assert not worker.grants


_AV = ("video", "audio")
_STREAMS = {"video": [1, 24, 7, 30, 52], "audio": [1, 32, 2, 11]}


@pytest.mark.parametrize(
    ("streams", "latent", "told"),
    [
        ((), _IMAGE, [1, 16, 96, 128]),
        # A latent of several streams is named by the shapes of the streams its model
        # samples, whatever else its metadata carries.
        (_AV, {"stream_shapes": _STREAMS, "storage_bytes": 4}, _STREAMS),
        (_AV, {"stream_shapes": {**_STREAMS, "depth": [1]}, "shape": [9]}, _STREAMS),
    ],
    ids=["image", "streams", "streams_only"],
)
def test_a_sampling_call_names_the_schedule_and_latent_the_runtime_holds_it_to(
    worker, streams, latent, told
):
    call = _sampling(1.0, _stored(20), None, latent, streams)
    with _managed_call(native_memory.plan_reservations, call):
        (grant,) = worker.grants
        assert grant.call["latent"] == told
        assert grant.call["schedule"] == (4, "euler")


@pytest.mark.parametrize(
    ("streams", "latent"),
    [
        ((), {}),
        ((), {"storage_bytes": 4}),
        ((), {"stream_shapes": _STREAMS}),
        (_AV, {"shape": [1, 16, 96, 128]}),
        (_AV, {"stream_shapes": {"video": _STREAMS["video"]}}),
    ],
    ids=["nothing", "a_size", "streams_for_an_image", "an_image_for_streams", "one_stream"],
)
def test_a_sampling_call_whose_latent_has_no_shape_is_refused_before_admission(
    worker, streams, latent
):
    call = _sampling(1.0, _stored(20), None, latent, streams)
    with (
        pytest.raises(ValueError, match="Missing native latent shapes"),
        _managed_call(native_memory.plan_reservations, call),
    ):
        pass
    assert not worker.grants
