"""In a worker that manages memory, native models load and run only under the grant of
a call that planned them."""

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

    def __init__(self, weights):
        self.weights = weights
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
        grant = _Grant(weights)
        grants.append(grant)
        try:
            yield grant
        finally:
            grant.open = False

    class Backend:
        def __init__(self, budget_gib, device_ordinal):
            self.device_ordinal = device_ordinal
            backends.append(self)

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
