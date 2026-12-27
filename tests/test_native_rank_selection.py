"""A native sample runs on the devices the runtime chooses from what the worker grants.

Each call is reserved, granted and sampled as a worker that manages memory runs it, with
the engine's own grants (`invocation_grants`). The runtime is a stand-in whose choice
follows `select_ranks` in dinkster-runtime for a model without a sequence split: the
devices granted enough for the whole model run the sample, or, when none is, those
granted as much as the one granted the most, whatever order they are offered in.

A text encoder with Execution Preferences is laid out by the runtime too. The stand-in
follows `select_encoder` for an encoder every device holds: a Qwen language model alone
runs the split it is asked for on every device, and any other encoder runs whole. A
Qwen3 language model that generates is laid out the same way.
"""

import contextvars
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy
import pytest
import torch
from dinkster_api.v1 import InvocationView, LocalAssetRef, comfy_resident_meta
from dinkster_flux import native as flux
from dinkster_llm import qwen3 as llm
from dinkster_memory import resident
from dinkster_memory.reservations import invocation_grants, plan_for_invocation
from dinkster_minimax import native as minimax
from dinkster_models.device_routing import apply_model_preferences
from dinkster_pack_helpers import native_memory, native_ranks, native_stages
from dinkster_qwen import native as qwen
from dinkster_sampling.cfg_guiders import OptionalCFGGuider
from dinkster_sampling.custom_sampling import SamplerCustomAdvanced
from dinkster_sampling.noise import seeded_noise
from dinkster_sampling.sigma_operations import ManualSigmas
from dinkster_sampling.standard_sampling import KSamplerAdvanced, PrepareSampling
from dinkster_wan import native as wan

GIB = 1 << 30
# Bytes of the whole model, as the stand-in selection knows them.
WHOLE = 20 * GIB
ONE = "each step needs one prediction"
NO_SPLIT = "this model has no sequence split"
NO_PIPELINE = "this encoder has no pipeline in the runtime"


def _small(ordinal):
    return f"GPU {ordinal}'s memory grant keeps too little of the model on it"


class _Ranks(NamedTuple):
    ranks: int
    split: str
    reason: str
    devices: tuple[int, ...]


def _choose(budgets, cfg, strategy="auto", ordinals=None):
    """The runtime's choice among devices granted `budgets`, by their places."""
    ordinals = ordinals or list(range(len(budgets)))
    if not any(budgets):
        raise RuntimeError("No offered device was granted memory for the model")
    enough = min(max(budgets), WHOLE)
    roomy = [place for place, granted in enumerate(budgets) if granted >= enough]
    wanted = 1 if cfg == 1 else 2
    devices = tuple(roomy[:wanted])
    small = next((place for place in range(len(budgets)) if place not in roomy), None)
    reasons = [] if strategy == "auto" else [NO_SPLIT]
    if len(devices) < len(budgets):
        if small is not None and (small < devices[-1] or wanted > len(roomy)):
            reasons.append(_small(ordinals[small]))
        else:
            reasons.append(ONE)
    split = "single" if len(devices) == 1 else "guidance"
    return _Ranks(len(devices), split, "; ".join(reasons), devices)


@pytest.fixture
def worker(monkeypatch):
    """A worker with two 48 GiB cards."""
    monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
    monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
    pool = native_memory.NativePoolConsumer()
    for module in (native_memory, native_ranks, native_stages, flux, qwen, minimax, llm):
        monkeypatch.setattr(module, "native_pool", pool)
    # `asked` is the budgets each selection was offered in GiB, `opened` every backend
    # opened and `assigned` every device a call's grant was given, with its GiB,
    # `ranks` the sampler's devices after each replica it added, `samples` the devices,
    # split and negative prompt of each sample, and `logs` each dispatch line and its data.
    # `planned` is what each reservation told the runtime of its call. `laid_out` is what
    # each text encoder layout was asked of the runtime, `encoders` the devices and
    # method each encoder or language model loaded with, and `notes` what they logged.
    state = SimpleNamespace(
        planned=[],
        asked=[],
        opened=[],
        assigned=[],
        ranks=[],
        samples=[],
        logs=[],
        loaded=[],
        laid_out=[],
        encoders=[],
        notes=[],
        backends={},
        grant=None,
        # Whether the pool passes a competing worker's request for every device of
        # these backends on to the call running now, as it does for a device in use.
        in_use=lambda backends: all(
            pool.peer_reclaimer(backend.device_ordinal)(1) == 1 for backend in backends
        ),
    )
    monkeypatch.setattr(
        native_ranks, "report_log", lambda level, text, data: state.notes.append((text, data))
    )
    monkeypatch.setattr(
        flux, "report_log", lambda level, text, data: state.logs.append((text, data))
    )

    class Backend:
        _handle = object()

        def __init__(self, budget_gib, device_ordinal):
            self.device_ordinal = device_ordinal
            self.allocated_vmm_bytes = 0
            state.backends[device_ordinal] = self
            state.opened.append((device_ordinal, round(budget_gib)))

        def set_host_reclaimer(self, reclaim):
            pass

        @staticmethod
        def idle_context_bytes(ordinal):
            return 0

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
            state.loaded.append(model)

        def assign(self, backend, limit):
            state.assigned.append((backend.device_ordinal, limit // GIB))

    class Sampler:
        def __init__(self, path, *, backends, grant):
            self.backends = tuple(backends)

        def ensure_backends(self, backends, grant):
            assert grant is state.grant
            added = tuple(b for b in backends if not any(b is held for held in self.backends))
            self.backends += added
            if added:
                state.ranks.append([b.device_ordinal for b in self.backends])

        def mapped_bytes_by_rank(self):
            return [0] * len(self.backends)

        def sample(self, positive, negative, *, height, width, dispatch, backends, grant, **call):
            assert grant is state.grant, "each call samples under the grant it passes itself"
            assert all(any(b is held for held in self.backends) for b in backends)
            ordinals = [b.device_ordinal for b in backends]
            state.samples.append((ordinals, call["strategy"], negative is not None))
            # The sampler takes the first of the devices it is granted that its split uses.
            taken = _choose([48 * GIB] * len(backends), call["cfg"], call["strategy"])
            dispatch(taken)
            return memoryview(bytearray(4 * 16 * height * width)).cast("f", (1, 16, height, width))

    class Encoder:
        def __init__(self, where, *paths, grant, **layout):
            assert grant is state.grant
            self.backends = where if isinstance(where, tuple) else (where,)
            self.pooled = len(paths) == 2
            state.encoders.append(([b.device_ordinal for b in self.backends], layout))

        def mapped_bytes_by_rank(self):
            return [0] * len(self.backends)

        def encode(self, text, *, grant):
            assert grant is state.grant, "each call encodes under the grant it passes itself"
            assert state.in_use(self.backends), "a call keeps every device of its model in use"
            states = memoryview(bytearray(4 * 3 * 8)).cast("f", (3, 8))
            return (states, memoryview(bytearray(4 * 8)).cast("f")) if self.pooled else states

    class Generator:
        def __init__(self, backends, path, *, grant, mode):
            assert grant is state.grant
            self.backends = backends
            state.encoders.append(([b.device_ordinal for b in backends], {"method": mode}))

        def mapped_bytes_by_rank(self):
            return [0] * len(self.backends)

        def generate(self, prompt_ids, *, grant, **sampling):
            assert grant is state.grant, "each call generates under the grant it passes itself"
            assert state.in_use(self.backends), "a call keeps every device of its model in use"
            return [*prompt_ids, 7], {}

    def text_encoder_ranks(weights, budgets, *, strategy, ordinals):
        # The choice is places among the offered devices, whatever their ordinals.
        kinds = [w["kind"] for w in weights]
        state.laid_out.append((kinds, [budget // GIB for budget in budgets], strategy))
        asked = strategy.rsplit(":", 1)[-1]
        if asked == "auto":
            return _Ranks(1, "single", "", (0,))
        language = (["qwen25_vl.text"], ["qwen3_vl.text"], ["qwen3_llm.generation"])
        if kinds in language and len(budgets) > 1:
            return _Ranks(len(budgets), asked, "", tuple(range(len(budgets))))
        if strategy.startswith("require:"):
            raise RuntimeError(NO_PIPELINE)
        return _Ranks(1, "single", NO_PIPELINE, (0,))

    def sampling_ranks(weights, budgets, steps, cfg, shapes, *, strategy, ordinals):
        assert [w["kind"] for w in weights] == ["flux1.diffusion"] and steps == 4
        assert [list(shape) for shape in shapes] == [[1, 16, 8, 12]]
        state.asked.append([budget // GIB for budget in budgets])
        return _choose(budgets, cfg, strategy, ordinals)

    @contextmanager
    def managed_grant(weights, **call):
        state.planned.append((weights, call))
        state.grant = Grant()
        yield state.grant

    runtime = SimpleNamespace(
        cuda_visible_device_count=lambda: 2,
        cuda_device_capacity=lambda ordinal: 48 * GIB,
        DinksterBackend=Backend,
        DinksterFluxSampler=Sampler,
        DinksterFluxTextEncoder=Encoder,
        DinksterQwenImageTextEncoder=Encoder,
        DinksterLlmEngine=Generator,
        sampling_ranks=sampling_ranks,
        text_encoder_ranks=text_encoder_ranks,
        managed_grant=managed_grant,
        host_weight_bytes_by_model=lambda models: [0] * len(models),
    )
    modules = {
        "dinkster_runtime": runtime,
        "dinkster_runtime.patcher": runtime,
        "numpy": numpy,
        "torch": torch,
    }
    monkeypatch.delenv("DK_BACKEND", raising=False)
    for module in (native_memory, native_stages, flux, qwen, llm):
        monkeypatch.setattr(module, "import_module", modules.__getitem__)
    return state


_PROMPT = [[torch.zeros(1, 3, 4096), {"pooled_output": torch.zeros(1, 768)}]]


def _invocation(model, cfg, node_type="dinkster.sampling.k_sampler"):
    invocation = SimpleNamespace(
        node_type=node_type,
        inputs={
            "model": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: model),
            "cfg": SimpleNamespace(resolve=lambda: cfg),
            "steps": SimpleNamespace(resolve=lambda: 4),
            "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
            "latent_image": SimpleNamespace(meta={"shape": [1, 16, 8, 12]}),
            "positive": SimpleNamespace(meta={}, resolve=lambda: _PROMPT),
            "negative": SimpleNamespace(meta={}, resolve=lambda: _PROMPT),
        },
    )
    assert isinstance(invocation, InvocationView)
    return invocation


def _run(model, cfg):
    """The node's own work: one sample of the model."""
    sampled = model.sample_native(
        latent={"samples": torch.zeros(1, 16, 8, 12)},
        positive=_PROMPT,
        negative=_PROMPT,
        seed=1,
        steps=4,
        cfg=cfg,
        sampler="euler",
    )
    assert tuple(sampled["samples"].shape) == (1, 16, 8, 12)


def _forget(worker):
    """Clears what was recorded, and keeps what is resident."""
    for record in (
        worker.planned,
        worker.asked,
        worker.opened,
        worker.assigned,
        worker.ranks,
        worker.samples,
        worker.logs,
        worker.loaded,
        worker.laid_out,
        worker.encoders,
        worker.notes,
    ):
        record.clear()


def _sample(worker, model, cfg, grants, call=None, planner=native_memory.plan_reservations):
    """One call as the worker runs it: reserved, granted `grants` GiB on each reserved
    device by ordinal, then sampled. Returns the ordinals it reserved. `call` is the
    invocation and the work of another node than K Sampler, and `planner` what its pack
    plans reservations with."""
    invocation, run = call or (_invocation(model, cfg), lambda: _run(model, cfg))
    _forget(worker)
    with ExitStack() as holds:
        requests = plan_for_invocation(planner, invocation, holds)
        reserved = sorted(
            int(request.residency.rsplit(":", 1)[1])
            for request in requests
            if request.residency.startswith("vram:")
        )
        with invocation_grants(lambda device, size: 1) as granted:
            granted["ram"] = GIB
            granted.update({f"vram:cuda:{ordinal}": grants[ordinal] * GIB for ordinal in reserved})
            run()
    return reserved


@pytest.fixture
def model():
    single = flux.NativeFluxModel(LocalAssetRef("flux", "flux", 1, "flux"))
    return apply_model_preferences(single, max_gpus=2)


def test_flux_splits_cfg_across_the_devices_it_is_granted(worker, model):
    grants = {0: 40, 1: 30}
    assert model.native_host_plan().devices == 2

    assert _sample(worker, model, 3.5, grants) == [0, 1]
    # Offered whole to plan the reservation and to explain it, then at the grants.
    assert worker.asked == [[48, 48], [48, 48], [40, 30]]
    assert worker.opened == [(0, 40), (1, 30)] and worker.ranks == [[0, 1]]
    assert worker.assigned == [(0, 40), (1, 30)]
    assert worker.samples == [([0, 1], "auto", True)]
    assert worker.logs[0][0] == "Rust Flux: euler, 2 of 2 allowed GPUs, split CFG, CFG 3.5."
    assert worker.logs[0][1]["deviceOrdinals"] == [0, 1]
    # The call tells its admission what it loaded.
    assert [type(loaded).__name__ for loaded in worker.loaded] == ["Sampler"]

    # One prediction a step reserves one device, and says so.
    assert _sample(worker, model, 1.0, grants) == [0]
    assert worker.samples == [([0], "auto", False)] and not worker.ranks
    assert worker.assigned == [(0, 40)], "the call's grant is given only the device it uses"
    assert worker.logs[0][0] == (
        f"Rust Flux: euler, 1 of 2 allowed GPUs, single GPU ({ONE}), CFG 1."
    )

    # The loaded replica is used again when the next sample splits.
    assert _sample(worker, model, 3.5, grants) == [0, 1]
    assert worker.samples == [([0, 1], "auto", True)] and not worker.opened
    assert worker.assigned == [(0, 40), (1, 30)]

    single = flux.NativeFluxModel(LocalAssetRef("flux", "flux", 1, "flux"))
    assert _sample(worker, single, 3.5, grants) == [0]
    assert worker.samples == [([0], "auto", True)]
    assert worker.logs[0][0] == "Rust Flux: euler, 1 of 1 allowed GPUs, single GPU, CFG 3.5."


@pytest.mark.parametrize("less", [10, 0], ids=["too_small", "nothing"])
@pytest.mark.parametrize("usable", [0, 1], ids=["first_usable", "second_usable"])
def test_the_device_that_holds_the_model_runs_the_sample_whichever_ordinal_it_has(
    worker, model, usable, less
):
    """Both devices are reserved, and another job leaves one of them less than the model
    needs. The sample runs on the other alone, and the one left out is never opened or
    given to the call."""
    other = 1 - usable
    assert _sample(worker, model, 3.5, {usable: 40, other: less}) == [0, 1]
    assert worker.asked[-1] == ([40, less] if usable == 0 else [less, 40])
    assert worker.opened == [(usable, 40)] and worker.assigned == [(usable, 40)]
    assert worker.samples == [([usable], "auto", True)] and not worker.ranks
    text, data = worker.logs[0]
    assert text == f"Rust Flux: euler, 1 of 2 allowed GPUs, single GPU ({_small(other)}), CFG 3.5."
    assert data["deviceOrdinals"] == [usable] and data["actualSplit"] == "single"

    # With both granted whole again, the sampler adds the other device and splits.
    assert _sample(worker, model, 3.5, {0: 40, 1: 40}) == [0, 1]
    assert worker.opened == [(other, 40)] and worker.assigned == [(0, 40), (1, 40)]
    assert worker.ranks == [[usable, other]]
    assert worker.samples == [([0, 1], "auto", True)]
    assert worker.logs[0][1]["deviceOrdinals"] == [0, 1]

    # And it goes back to the one device that holds the model, in either place.
    assert _sample(worker, model, 3.5, {usable: less, other: 40}) == [0, 1]
    assert worker.samples == [([other], "auto", True)]
    assert not worker.opened and worker.assigned == [(other, 40)]


def test_weight_report_uses_the_completed_cut_and_omits_fallback(monkeypatch):
    logs = []
    monkeypatch.setattr(native_ranks, "report_log", lambda level, text, data: logs.append(data))
    engine = SimpleNamespace(weight_ranges=lambda: ((2, 0, 32), (1, 32, 50)))
    native_ranks.report_weight_ranges(engine, "exact:2:require:weights:65,35")
    engine.weight_ranges = lambda: ()
    native_ranks.report_weight_ranges(engine, "weights")
    assert len(logs) == 1
    assert logs[0]["weightRanges"] == [
        {"deviceOrdinal": 2, "firstBlock": 0, "endBlockExclusive": 32},
        {"deviceOrdinal": 1, "firstBlock": 32, "endBlockExclusive": 50},
    ]


def test_a_ring_request_runs_split_cfg_as_its_fallback_and_says_so(worker, model):
    ring = apply_model_preferences(model, strategy="ring")
    assert _sample(worker, ring, 3.5, {0: 40, 1: 40}) == [0, 1]
    assert worker.samples == [([0, 1], "ring", True)]
    text, data = worker.logs[0]
    assert text == (
        "Rust Flux: euler, 2 of 2 allowed GPUs, split CFG "
        f"(fallback for requested ring: {NO_SPLIT}), CFG 3.5."
    )
    assert (data["preferredSplit"], data["actualSplit"]) == ("ring", "guidance")

    assert _sample(worker, ring, 3.5, {0: 40, 1: 0}) == [0, 1]
    assert worker.samples == [([0], "ring", True)]
    assert worker.logs[0][0] == (
        "Rust Flux: euler, 1 of 2 allowed GPUs, single GPU "
        f"(fallback for requested ring: {NO_SPLIT}; {_small(1)}), CFG 3.5."
    )


@pytest.mark.parametrize("cfg", [3.5, 1.0], ids=["guided", "one_prediction"])
def test_a_call_granted_nothing_with_nothing_resident_is_refused(worker, model, cfg):
    with pytest.raises(MemoryError, match="No native memory was granted"):
        _sample(worker, model, cfg, {0: 0, 1: 0})
    assert not (worker.opened or worker.assigned or worker.samples)


def test_no_growth_on_a_device_that_holds_reusable_bytes_runs_within_them(worker, model):
    """A grant of zero is zero growth. A device whose backend holds bytes the call can
    reuse is offered at those bytes, and one that holds nothing is left out."""
    _sample(worker, model, 3.5, {0: 40, 1: 40})
    worker.backends[1].allocated_vmm_bytes = 8 * GIB
    assert _sample(worker, model, 3.5, {0: 0, 1: 0}) == [0, 1]
    assert worker.asked[-1] == [0, 8]
    assert worker.samples == [([1], "auto", True)]
    assert worker.assigned == [(1, 8)] and not worker.opened

    # Held alike on both, they split within what they hold.
    worker.backends[0].allocated_vmm_bytes = 8 * GIB
    assert _sample(worker, model, 3.5, {0: 0, 1: 0}) == [0, 1]
    assert worker.samples == [([0, 1], "auto", True)]
    assert worker.assigned == [(0, 8), (1, 8)]

    for backend in worker.backends.values():
        backend.allocated_vmm_bytes = 0
    with pytest.raises(MemoryError):
        _sample(worker, model, 3.5, {0: 0, 1: 0})
    assert not (worker.assigned or worker.samples)


def test_a_call_that_reserved_devices_and_holds_no_grant_is_not_a_direct_caller(worker, model):
    """A worker reserves a call before it admits it, and keeps its plan after its lease
    ends. In between and afterwards the call is refused, not offered whole devices."""
    with ExitStack() as holds:
        plan_for_invocation(native_memory.plan_reservations, _invocation(model, 3.5), holds)
        _forget(worker)
        for _ in range(2):
            with pytest.raises(MemoryError, match="holds no grant"):
                _run(model, 3.5)
            assert not (worker.asked or worker.opened or worker.assigned or worker.samples)
            # Admitted, it runs. Once the lease has ended it is refused again.
            with invocation_grants() as granted:
                granted.update({"ram": GIB, "vram:cuda:0": 40 * GIB, "vram:cuda:1": 40 * GIB})
                _run(model, 3.5)
                assert worker.samples == [([0, 1], "auto", True)]
                _forget(worker)
                # Suspension clears the grant without closing the worker context.
                granted.clear()
                with pytest.raises(MemoryError, match="holds no grant"):
                    _run(model, 3.5)
                assert not (worker.asked or worker.opened or worker.assigned or worker.samples)


def test_an_engine_that_cannot_report_a_grant_plans_no_managed_call(worker, model, monkeypatch):
    """A worker on an engine build that cannot say whether a call holds a grant is
    refused by name when it plans the call, before the runtime opens a grant or a
    device. A direct caller asks the engine nothing and still runs."""
    monkeypatch.delattr("dinkster_api.v1.has_grant", raising=False)
    with ExitStack() as holds:
        with pytest.raises(RuntimeError, match=r"dinkster_api\.v1\.has_grant.*paired"):
            plan_for_invocation(native_memory.plan_reservations, _invocation(model, 3.5), holds)
    assert worker.grant is None
    assert not (worker.opened or worker.assigned or worker.samples)
    _forget(worker)
    _run(model, 3.5)
    assert worker.opened == [(0, 48), (1, 48)] and not worker.assigned
    assert worker.samples == [([0, 1], "auto", True)]


def test_a_call_with_no_reservation_is_a_direct_caller_offered_the_devices_whole(worker, model):
    _run(model, 3.5)
    assert worker.asked == [[48, 48]] and worker.samples == [([0, 1], "auto", True)]
    assert worker.opened == [(0, 48), (1, 48)] and not worker.assigned


def _single():
    return flux.NativeFluxModel(LocalAssetRef("flux", "flux", 1, "flux"))


# What K Sampler (Advanced) and Prepare Sampling are both asked.
_REQUEST: dict[str, Any] = {
    "noise_seed": 1,
    "steps": 4,
    "sampler_name": "euler",
    "scheduler": "simple",
    "add_noise": "enable",
    "start_at_step": 0,
    "end_at_step": 10_000,
    "return_with_leftover_noise": False,
}


def _prepare(model, **changed):
    request: dict[str, Any] = {"denoise": 1.0, **_REQUEST, **changed}
    return PrepareSampling.execute(model=model, **request)


def _advanced(model, cfg=3.5, **changed):
    """One K Sampler (Advanced) node given the request."""
    return KSamplerAdvanced.execute(
        model=model,
        cfg=cfg,
        positive=_PROMPT,
        negative=_PROMPT,
        latent_image={"samples": torch.zeros(1, 16, 8, 12)},
        **(_REQUEST | changed),
    )


def _editor(model, cfg, negative=_PROMPT, **changed):
    """The call `_invocation` and `_run` make, as the three nodes the editor puts in
    place of K Sampler make it: the invocation of the last of them, which is the one
    the worker reserves for, and its work."""
    prepared = _prepare(model, **changed)
    guider = OptionalCFGGuider.execute(
        model=prepared["prepared_model"], positive=_PROMPT, negative=negative, cfg=cfg
    )["GUIDER"]
    invocation = SimpleNamespace(
        node_type="dinkster.sampling.sampler_custom_advanced",
        inputs={
            # The engine reads a guider's metadata from the value its node returned.
            "guider": SimpleNamespace(meta=comfy_resident_meta(guider), resolve=lambda: guider),
            "latent_image": SimpleNamespace(meta={"shape": [1, 16, 8, 12]}),
        },
    )
    assert isinstance(invocation, InvocationView)

    def run(**rewired):
        wires = {name: prepared[name] for name in ("noise", "sampler", "sigmas")} | rewired
        sampled = SamplerCustomAdvanced.execute(
            guider=guider, latent_image={"samples": torch.zeros(1, 16, 8, 12)}, **wires
        )
        output: Any = sampled["output"]
        assert tuple(output["samples"].shape) == (1, 16, 8, 12)
        assert sampled["denoised_output"] is output

    return invocation, run


def _recorded(worker):
    return [
        list(record)
        for record in (
            worker.planned,
            worker.asked,
            worker.opened,
            worker.assigned,
            worker.samples,
            worker.logs,
        )
    ]


@pytest.mark.parametrize(
    ("cfg", "negative", "sampled_cfg"),
    [(3.5, _PROMPT, 3.5), (1.0, _PROMPT, 1.0), (3.5, None, 1.0)],
    ids=["guided", "cfg_one", "no_negative"],
)
def test_the_nodes_the_editor_puts_in_place_of_k_sampler_reserve_and_sample_as_it_does(
    worker, model, cfg, negative, sampled_cfg
):
    """Prepare Sampling and the guider touch no native memory. Sampler Custom Advanced
    tells the runtime the same weights, schedule, text and latent as K Sampler does,
    reserves the same devices and samples on them under its own grant. Without a
    negative prompt the sample is one prediction a step, whatever CFG is set."""
    grants = {0: 40, 1: 40}
    _sample(worker, model, 3.5, grants)
    reserved = _sample(worker, model, sampled_cfg, grants)
    node = _recorded(worker)
    assert node[0][0][1]["schedule"] == (4, "euler")

    _forget(worker)
    with invocation_grants():
        call = _editor(model, cfg, negative)
    assert not any(_recorded(worker))

    assert _sample(worker, model, sampled_cfg, grants, call) == reserved
    assert _recorded(worker) == node


def test_manual_euler_sigmas_must_cover_the_prepared_steps_from_noise_to_clean():
    model = SimpleNamespace(supports_explicit_euler_sigmas=True, sample_native=lambda **kw: kw)
    prepared = _prepare(model)
    guider = OptionalCFGGuider.execute(model=prepared["prepared_model"], positive=_PROMPT, cfg=1.0)[
        "GUIDER"
    ]

    def run(values):
        return SamplerCustomAdvanced.execute(
            guider=guider,
            noise=prepared["noise"],
            sampler=prepared["sampler"],
            sigmas=ManualSigmas.execute(sigmas=values)["sigmas"],
            latent_image={},
        )["output"]

    output = run("1, 0.875, 0.625, 0.25, 0")
    assert isinstance(output, dict)
    assert output["sigmas"] == (1, 0.875, 0.625, 0.25, 0)
    for invalid in ("1, 0.7, 0", "1, 0.9, 0.6, 0.7, 0", "1, 0.9, 0.6, 0.2, 0.1"):
        with pytest.raises(ValueError, match="sigma|Sigma"):
            run(invalid)


def test_the_nodes_the_editor_puts_in_place_of_k_sampler_are_refused_what_it_is(worker, model):
    """The last of the three nodes is the native call. It runs only when the worker
    planned it and while it holds its grant, and only with the noise, sampler and
    sigmas Prepare Sampling made for it: the runtime would sample none that differ."""
    admitted = {"ram": GIB, "vram:cuda:0": 40 * GIB, "vram:cuda:1": 40 * GIB}
    invocation, run = _editor(model, 3.5)
    with invocation_grants() as granted:
        granted.update(admitted)
        with pytest.raises(MemoryError, match="planned no native"):
            run()
    with ExitStack() as holds:
        plan_for_invocation(native_memory.plan_reservations, invocation, holds)
        _forget(worker)
        with pytest.raises(MemoryError, match="holds no grant"):
            run()
        with invocation_grants() as granted:
            granted.update(admitted)
            rewired = (
                {"sigmas": torch.linspace(1, 0, 5)},
                {"noise": seeded_noise(2, True)},
                {"sampler": _prepare(model, sampler_name="heun")["sampler"]},
            )
            for changed in rewired:
                with pytest.raises(ValueError, match="unchanged"):
                    run(**changed)
            assert not (worker.asked or worker.opened or worker.assigned or worker.samples)
            run()
            assert worker.samples == [([0, 1], "auto", True)]
            stale = contextvars.copy_context()
            _forget(worker)
    # A context copied from the call is refused once the call has ended.
    with pytest.raises(MemoryError, match="planned no native"):
        stale.run(run)
    assert not (worker.asked or worker.opened or worker.assigned or worker.samples)
    # A native model that Prepare Sampling did not prepare carries no request.
    with pytest.raises(ValueError, match="one Prepare Sampling node"):
        OptionalCFGGuider.execute(model=model, positive=_PROMPT, cfg=3.5)


@pytest.mark.parametrize(
    ("changed", "refusal"),
    [
        # The runtime would sample this one as Euler.
        ({"sampler_name": "euler_ancestral"}, "does not support sampler 'euler_ancestral'"),
        ({"steps": 1001}, "1 to 1000 steps"),
        ({"sampler_name": "uni_pc", "steps": 1000}, "at most 999 steps"),
        ({"scheduler": "normal"}, "simple schedule"),
        ({"denoise": 0.5}, "full denoise from noise"),
        ({"add_noise": "disable"}, "full denoise from noise"),
        ({"start_at_step": 1}, "full denoise from noise"),
        ({"end_at_step": 3}, "full denoise from noise"),
    ],
    ids=["sampler", "steps", "uni_pc_steps", "scheduler", "denoise", "noise", "start", "end"],
)
def test_k_sampler_advanced_and_prepare_sampling_refuse_what_no_native_model_samples(
    changed, refusal
):
    """The node and the first of the nodes the editor puts in its place refuse the same
    requests in the same words. Prepare Sampling alone has a denoise."""
    with pytest.raises(ValueError, match=refusal):
        _prepare(_single(), **changed)
    if "denoise" not in changed:
        with pytest.raises(ValueError, match=refusal):
            _advanced(_single(), **changed)


@pytest.mark.parametrize(
    "changed",
    [{}, {"end_at_step": 4}, {"return_with_leftover_noise": True}],
    ids=["defaults", "ends_at_last_step", "leftover_noise_past_the_end"],
)
def test_k_sampler_advanced_samples_a_whole_run_from_noise_in_either_form(worker, model, changed):
    """Settings that amount to the whole schedule from noise are K Sampler's own request.
    The node and its editor form reserve and sample it as K Sampler does."""
    grants = {0: 40, 1: 40}
    _sample(worker, model, 3.5, grants)
    reserved = _sample(worker, model, 3.5, grants)
    node = _recorded(worker)

    invocation = _invocation(model, 3.5, "dinkster.sampling.k_sampler_advanced")
    direct = (invocation, lambda: _advanced(model, **changed))
    for call in (direct, _editor(model, 3.5, **changed)):
        assert _sample(worker, model, 3.5, grants, call) == reserved
        assert _recorded(worker) == node


@pytest.mark.parametrize(
    "changed",
    [{"sampler_name": "uni_pc"}, {"sampler_name": "uni_pc", "steps": 999}, {"end_at_step": 4}],
    ids=["uni_pc", "uni_pc_longest", "ends_at_last_step"],
)
def test_prepare_sampling_carries_a_whole_simple_schedule_to_the_runtime(worker, changed):
    request = {"steps": 4, "sampler_name": "euler"} | changed
    invocation, _ = _editor(_single(), 1.0, **changed)
    with ExitStack() as holds:
        plan_for_invocation(native_memory.plan_reservations, invocation, holds)
    ((_, told),) = worker.planned
    assert told["schedule"] == (request["steps"], request["sampler_name"])


def _encode(clip):
    """CLIP Text Encode with `clip`: the invocation and the node's own work."""
    handle = SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: clip)
    invocation = SimpleNamespace(
        node_type="dinkster.conditioning.clip_text_encode", inputs={"clip": handle}
    )
    assert isinstance(invocation, InvocationView)
    return invocation, lambda: clip.encode_from_tokens_scheduled("a prompt")


@pytest.mark.parametrize("method", ["pp", "tp"])
def test_a_text_encoder_loads_as_the_split_its_preferences_ask_for(worker, method):
    """The call reserves the device of every part and declares the layout it loads. The
    same file without preferences is another encoder, whole on the first device."""
    whole = qwen.NativeQwenImageClip(LocalAssetRef("text", "text", 1, "text"))
    split = whole.with_execution_preferences(max_gpus=2, strategy=method)
    grants = {0: 40, 1: 30}

    assert _sample(worker, None, None, grants, _encode(split)) == [0, 1]
    # Offered whole to plan the reservation, and again to load: both choose alike.
    assert worker.laid_out == [(["qwen25_vl.text"], [48, 48], method)] * 2
    ((weights, told),) = worker.planned
    assert told["ranks"] == 2
    assert [w.get("tp_ranks") for w in weights] == [2 if method == "tp" else None]
    assert worker.assigned == [(0, 40), (1, 30)]
    assert worker.encoders == [([0, 1], {"method": method})]
    words = {"pp": "pipeline", "tp": "tensor parallel"}[method]
    text, data = worker.notes[0]
    assert text == f"Text encoder: text runs {words} on GPU 0 and GPU 1."
    assert (data["deviceOrdinals"], data["actualSplit"]) == ([0, 1], method)

    # Encoding again loads nothing.
    _sample(worker, None, None, grants, _encode(split))
    assert not worker.encoders and not worker.opened

    # Without preferences the runtime is not asked, and the encoder says nothing.
    assert _sample(worker, None, None, grants, _encode(whole)) == [0]
    assert worker.encoders == [([0], {})] and worker.assigned == [(0, 40)]
    assert not worker.laid_out and not worker.notes
    assert "tp_ranks" not in worker.planned[0][0][0]


def test_a_language_model_generates_as_the_split_its_preferences_ask_for(worker):
    """The call that generates reserves the device of every part, loads the model on
    them under its grant as the layout it declared, and tells the grant what it loaded."""
    whole = llm.NativeQwen3Decoder(LocalAssetRef("qwen3", "qwen3", 1, "qwen3"))
    pipeline = whole.with_execution_preferences(max_gpus=2, strategy="pp")

    def generate(decoder):
        text = SimpleNamespace(engine=decoder)
        handle = SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: text)
        invocation = SimpleNamespace(
            node_type="dinkster.llm.text_generate", inputs={"clip": handle}
        )
        assert isinstance(invocation, InvocationView)
        return invocation, lambda: decoder.generate([1], max_new_tokens=1)

    grants = {0: 40, 1: 30}
    plan = llm.plan_reservations
    assert _sample(worker, None, None, grants, generate(pipeline), plan) == [0, 1]
    ((weights, told),) = worker.planned
    assert told["ranks"] == 2
    assert weights == [{"kind": "qwen3_llm.generation", "path": Path("qwen3")}]
    assert worker.assigned == [(0, 40), (1, 30)]
    assert worker.encoders == [([0, 1], {"method": "pp"})]
    assert [type(loaded).__name__ for loaded in worker.loaded] == ["Generator"]
    text, data = worker.notes[0]
    assert text == "Text model: qwen3 runs pipeline on GPU 0 and GPU 1."
    assert (data["deviceOrdinals"], data["actualSplit"]) == ([0, 1], "pp")

    # Without preferences the same file is another model, whole on the first device.
    assert _sample(worker, None, None, grants, generate(whole), plan) == [0]
    assert worker.encoders == [([0], {"method": "single"})] and worker.assigned == [(0, 40)]
    assert not worker.laid_out and not worker.notes


def test_a_chosen_gpu_holds_the_whole_encoder_under_the_calls_grant(worker):
    """An encoder given one GPU is offered that device alone. The call reserves it, the
    grant is given it and no other, and the encoder loads whole there. Later calls find
    it there, and the same file on another device is another encoder."""
    plain = qwen.NativeQwenImageClip(LocalAssetRef("text", "text", 1, "text"))
    chosen = plain.with_execution_preferences(max_gpus=None, strategy="auto", device=1)
    grants = {0: 40, 1: 30}

    assert _sample(worker, None, None, grants, _encode(chosen)) == [1]
    assert worker.laid_out == [(["qwen25_vl.text"], [48], "auto")] * 2
    assert worker.planned[0][1]["ranks"] == 1
    assert worker.opened == [(1, 30)] and worker.assigned == [(1, 30)]
    assert worker.encoders == [([1], {})]
    assert worker.notes[0][0] == "Text encoder: text runs whole on GPU 1."

    # The next call is granted the device again and loads nothing.
    assert _sample(worker, None, None, {0: 40, 1: 20}, _encode(chosen)) == [1]
    assert worker.assigned == [(1, 20)] and not worker.encoders and not worker.opened

    # The encoder no node touched is whole on the first device, and choosing that
    # device finds it there.
    assert _sample(worker, None, None, grants, _encode(plain)) == [0]
    assert worker.encoders == [([0], {})] and worker.assigned == [(0, 40)]
    first = plain.with_execution_preferences(max_gpus=None, strategy="auto", device=0)
    assert _sample(worker, None, None, grants, _encode(first)) == [0]
    assert not worker.encoders and worker.assigned == [(0, 40)]
    assert worker.notes[0][0] == "Text encoder: text runs whole on GPU 0."


def test_a_chosen_gpu_is_the_only_device_a_split_is_offered(worker):
    plain = qwen.NativeQwenImageClip(LocalAssetRef("text", "text", 1, "text"))
    preferred = plain.with_execution_preferences(max_gpus=2, strategy="pp", device=1)
    assert preferred.native_host_plan().encoder == ((1,), "single", NO_PIPELINE)
    required = plain.with_execution_preferences(max_gpus=2, strategy="require:pp", device=1)
    with pytest.raises(RuntimeError, match=NO_PIPELINE):
        required.native_host_plan()
    # A later request without a device is offered the first devices again.
    again = preferred.with_execution_preferences(max_gpus=2, strategy="pp")
    assert again.native_host_plan().encoder[:2] == ((0, 1), "pp")

    for missing in (2, -1):
        with pytest.raises(ValueError, match="this worker sees 2 CUDA"):
            plain.with_execution_preferences(max_gpus=None, strategy="auto", device=missing)
    assert not (worker.planned or worker.opened or worker.encoders)


@pytest.mark.parametrize(
    "handle",
    [
        lambda asset: flux.NativeFluxClip(asset("clip"), asset("t5")),
        lambda asset: qwen.NativeQwenImageClip(asset("text")),
        lambda asset: minimax.NativeClip(asset("qwen"), None),
        lambda asset: wan.NativeWanClip(asset("umt5")),
        lambda asset: llm.NativeQwen3Decoder(asset("qwen3")),
    ],
    ids=["flux", "qwen_image", "minimax", "wan", "qwen3_generation"],
)
def test_every_native_text_model_takes_a_chosen_gpu(worker, handle):
    model = handle(lambda name: LocalAssetRef(name, name, 1, name))
    chosen = model.with_execution_preferences(max_gpus=None, strategy="auto", device=1)
    assert chosen.native_host_plan().encoder[:2] == ((1,), "single")
    assert chosen.native_host_plan().key != model.native_host_plan().key


def test_an_encoder_without_the_split_runs_whole_and_says_why_or_refuses(worker):
    clip_l, t5 = (LocalAssetRef(name, name, 1, name) for name in ("clip", "t5"))
    clip = flux.NativeFluxClip(clip_l, t5)
    preferred = clip.with_execution_preferences(max_gpus=2, strategy="pp")
    assert _sample(worker, None, None, {0: 40, 1: 40}, _encode(preferred)) == [0]
    assert worker.laid_out[0] == (["clip.text", "t5.text"], [48, 48], "pp")
    assert worker.encoders == [([0], {})]
    text, data = worker.notes[0]
    assert text == (
        f"Text encoders: clip, t5 runs whole on GPU 0 (fallback for requested pp: {NO_PIPELINE})."
    )
    assert (data["preferredSplit"], data["actualSplit"]) == ("pp", "single")

    # A required split is refused before anything is reserved or opened.
    required = clip.with_execution_preferences(max_gpus=2, strategy="require:pp")
    with pytest.raises(RuntimeError, match=NO_PIPELINE):
        _sample(worker, None, None, {0: 40, 1: 40}, _encode(required))
    assert not (worker.planned or worker.opened or worker.encoders)


def test_a_minimax_prompt_with_pictures_keeps_its_encoder_whole(worker):
    """The encoder reads pictures with its vision tower, which has no split: the
    preferred split of its text prompts falls back, and a required one is refused."""
    clip = minimax.NativeClip(LocalAssetRef("qwen", "qwen", 1, "qwen"), None)
    preferred = clip.with_execution_preferences(max_gpus=2, strategy="pp")
    text, pictures = preferred.native_host_plan(), preferred.native_host_plan(vision=True)
    assert text.encoder[:2] == ((0, 1), "pp")
    assert pictures.encoder == ((0,), "single", NO_PIPELINE)
    assert [w["kind"] for w in pictures.weights] == ["qwen3_vl.text", "qwen3_vl.vision"]
    # The whole encoder is the one a clip without preferences loads.
    assert pictures.key == clip.native_host_plan().key != text.key

    required = clip.with_execution_preferences(max_gpus=2, strategy="require:pp")
    with pytest.raises(RuntimeError, match=NO_PIPELINE):
        required.native_host_plan(vision=True)
