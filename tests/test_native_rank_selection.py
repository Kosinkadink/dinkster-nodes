"""A native sample runs on the devices the runtime chooses from what the worker grants."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy
import pytest
import torch
from dinkster_api.v1 import InvocationView, LocalAssetRef
from dinkster_flux import native as flux
from dinkster_memory import resident
from dinkster_memory.reservations import plan_for_invocation
from dinkster_models.device_routing import apply_model_preferences
from dinkster_pack_helpers import native_memory, native_ranks

GIB = 1 << 30
SMALL = "GPU 1's memory grant keeps too little of the model on it"
ONE = "each step needs one prediction"


class _Ranks(NamedTuple):
    ranks: int
    split: str
    reason: str


def _choose(budgets, cfg):
    """The runtime's rule for a model without a sequence split, as far as these calls go."""
    if cfg == 1:
        return _Ranks(1, "single", ONE if len(budgets) > 1 else "")
    if len(budgets) > 1 and budgets[1] < GIB:
        return _Ranks(1, "single", SMALL)
    return _Ranks(min(len(budgets), 2), "guidance" if len(budgets) > 1 else "single", "")


@pytest.fixture
def worker(monkeypatch):
    """A worker with two 48 GiB cards whose grants the test sets."""
    monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
    monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
    pool = native_memory.NativePoolConsumer()
    for module in (native_memory, native_ranks, flux):
        monkeypatch.setattr(module, "native_pool", pool)
    state = SimpleNamespace(
        grants={}, asked=[], opened=[], assigned=[], replicas=[], samples=[], logs=[]
    )
    monkeypatch.setattr(
        native_memory, "granted_bytes", lambda device, default: state.grants.get(device, default)
    )
    monkeypatch.setattr(flux, "report_log", lambda level, text, data: state.logs.append(text))

    class Backend:
        _handle = object()
        allocated_vmm_bytes = 0

        def __init__(self, budget_gib, device_ordinal):
            self.device_ordinal = device_ordinal
            state.opened.append((device_ordinal, round(budget_gib)))

        def set_host_reclaimer(self, reclaim):
            pass

        def pool_residency(self):
            return dict(
                revision=1,
                host_pool=1,
                host_bytes=0,
                device_uuid=f"gpu-{self.device_ordinal}",
                device_pool=2,
                device_bytes=0,
                shared_context_bytes=0,
            )

    class Grant:
        """The call's grant: it records the devices the pool gives it."""

        required = persistent = 0

        def loaded(self, model):
            pass

        def assign(self, backend, limit):
            state.assigned.append((backend.device_ordinal, limit // GIB))

    class Sampler:
        def __init__(self, path, *, backends, grant):
            self.backends = backends
            self.bound = grant

        def bind(self, grant):
            self.bound = grant

        def ensure_backends(self, backends, grant):
            assert grant is self.bound
            state.replicas.append([b.device_ordinal for b in backends])
            self.backends = backends

        def mapped_bytes_by_rank(self):
            return [0] * len(self.backends)

        def sample(self, positive, negative, *, height, width, dispatch, **call):
            assert self.bound is state.grant, "each call binds its own grant before it samples"
            state.samples.append((call["granted_devices"], call["strategy"], negative is not None))
            # The sampler chooses again from the devices it was granted.
            dispatch(_choose([48 * GIB] * call["granted_devices"], call["cfg"]))
            return memoryview(bytearray(4 * 16 * height * width)).cast("f", (1, 16, height, width))

    def sampling_ranks(weights, budgets, steps, cfg, shapes, *, strategy):
        assert [w["kind"] for w in weights] == ["flux1.diffusion"] and steps == 4
        assert [list(shape) for shape in shapes] == [[1, 16, 8, 12]]
        state.asked.append([budget // GIB for budget in budgets])
        return _choose(budgets, cfg)

    @contextmanager
    def managed_grant(weights, **call):
        state.grant = Grant()
        yield state.grant

    runtime = SimpleNamespace(
        cuda_visible_device_count=lambda: 2,
        cuda_device_capacity=lambda ordinal: 48 * GIB,
        DinksterBackend=Backend,
        DinksterFluxSampler=Sampler,
        sampling_ranks=sampling_ranks,
        managed_grant=managed_grant,
        host_weight_bytes_by_model=lambda models: [0] * len(models),
    )
    modules = {"dinkster_runtime": runtime, "numpy": numpy, "torch": torch}
    monkeypatch.setattr(flux, "import_module", modules.__getitem__)
    monkeypatch.setattr(native_memory, "import_module", modules.__getitem__)
    return state


def _sample(worker, model, cfg, grants):
    """Plan, grant and sample as the worker does; return the devices that were reserved."""
    latent = {"samples": torch.zeros(1, 16, 8, 12)}
    prompt = [[torch.zeros(1, 3, 4096), {"pooled_output": torch.zeros(1, 768)}]]
    invocation = SimpleNamespace(
        node_type="dinkster.sampling.k_sampler",
        inputs={
            "model": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: model),
            "cfg": SimpleNamespace(resolve=lambda: cfg),
            "steps": SimpleNamespace(resolve=lambda: 4),
            "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
            "latent_image": SimpleNamespace(meta={"shape": [1, 16, 8, 12]}),
            "positive": SimpleNamespace(meta={"storage_bytes": 20}),
            "negative": SimpleNamespace(meta={"storage_bytes": 20}),
        },
    )
    assert isinstance(invocation, InvocationView)
    for record in (
        worker.asked,
        worker.opened,
        worker.assigned,
        worker.replicas,
        worker.samples,
        worker.logs,
    ):
        record.clear()
    worker.grants.clear()
    with ExitStack() as holds:
        requests = plan_for_invocation(native_memory.plan_reservations, invocation, holds)
        reserved = sorted(r.residency for r in requests if r.residency.startswith("vram:"))
        worker.grants.update({"ram": GIB, **{device: grants[device] for device in reserved}})
        sampled = model.sample_native(
            latent=latent,
            positive=prompt,
            negative=prompt,
            seed=1,
            steps=4,
            cfg=cfg,
            sampler="euler",
        )
    assert tuple(sampled["samples"].shape) == (1, 16, 8, 12)
    return reserved


def test_flux_splits_cfg_across_the_devices_it_is_granted(worker):
    grants = {"vram:cuda:0": 40 * GIB, "vram:cuda:1": 30 * GIB}
    single = flux.NativeFluxModel(LocalAssetRef("flux", "flux", 1, "flux"))
    model = apply_model_preferences(single, max_gpus=2)
    assert model.native_host_plan().devices == 2

    assert _sample(worker, model, 3.5, grants) == ["vram:cuda:0", "vram:cuda:1"]
    # Offered whole to plan the reservation and to explain it, then at the grants.
    assert worker.asked == [[48, 48], [48, 48], [40, 30]]
    assert worker.opened == [(0, 40), (1, 30)] and worker.replicas == [[0, 1]]
    assert worker.assigned == [(0, 40), (1, 30)]
    assert worker.samples == [(2, "auto", True)]
    assert worker.logs == ["Rust Flux: euler, 2 of 2 allowed GPUs, split CFG, CFG 3.5."]

    # One prediction a step reserves one device, and says so.
    assert _sample(worker, model, 1.0, grants) == ["vram:cuda:0"]
    assert worker.samples == [(1, "auto", False)] and not worker.replicas
    assert worker.assigned == [(0, 40)], "the call's grant is given only the device it uses"
    assert worker.logs == [f"Rust Flux: euler, 1 of 2 allowed GPUs, single GPU ({ONE}), CFG 1."]

    # The loaded replica is used again when the next sample splits.
    assert _sample(worker, model, 3.5, grants) == ["vram:cuda:0", "vram:cuda:1"]
    assert worker.samples == [(2, "auto", True)] and not worker.opened
    assert worker.assigned == [(0, 40), (1, 30)]

    assert _sample(worker, single, 3.5, grants) == ["vram:cuda:0"]
    assert worker.samples == [(1, "auto", True)]
    assert worker.logs == ["Rust Flux: euler, 1 of 1 allowed GPUs, single GPU, CFG 3.5."]


def test_a_device_that_is_granted_too_little_is_left_out_and_never_opened(worker):
    model = apply_model_preferences(
        flux.NativeFluxModel(LocalAssetRef("flux", "flux", 1, "flux")), max_gpus=2, strategy="ring"
    )
    # The second card was reserved, and another job took all of it before the grant.
    reserved = _sample(worker, model, 3.5, {"vram:cuda:0": 40 * GIB, "vram:cuda:1": 0})
    assert reserved == ["vram:cuda:0", "vram:cuda:1"]
    assert worker.asked[-1] == [40, 0]
    assert worker.opened == [(0, 40)] and not worker.replicas
    assert worker.assigned == [(0, 40)]
    assert worker.samples == [(1, "ring", True)]
    assert worker.logs == [
        f"Rust Flux: euler, 1 of 2 allowed GPUs, single GPU (requested ring: {SMALL}), CFG 3.5."
    ]
