"""A native sample runs on the devices chosen for its own call, at that call's grants.

The worker reserves devices for a call, admits it and grants each device some bytes.
The sample then chooses again from what it was granted. These tests hold that second
choice to the call: every device it opens is one the call reserved, opened at the bytes
the call was granted on it; a device the choice leaves out is never opened, whichever
ordinal it has; and a call with no grants to read, because none were admitted yet or
because it has ended, is refused instead of being offered whole devices.

Grants are the engine's own (`invocation_grants`): inside a managed call an unrequested
device is granted nothing, and only a caller outside any managed call gets its default.
The runtime is a stand-in whose selection follows `select_ranks` in dinkster-runtime for
a model with no sequence split: the devices chosen are those granted the whole model, or,
when none is, as much as the one granted the most, whatever order they are offered in; a
device granted nothing is never chosen; and it names them by their places in the offer.
It holds a backend to one kind of caller, as the runtime does (`open_managed_grant` and
`claim_ungranted` in dinkster-hal): a backend given to a grant loads nothing without one,
a backend that loaded without a grant is given to no grant, a model loaded without a grant
takes none, and nothing loads or starts without a grant while a managed call is open.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy
import pytest
import torch
from dinkster_api.v1 import InvocationView, LocalAssetRef, comfy_resident_meta
from dinkster_flux import native as flux
from dinkster_memory import resident
from dinkster_memory.reservations import granted_bytes, invocation_grants, plan_for_invocation
from dinkster_models.device_routing import apply_model_preferences
from dinkster_pack_helpers import native_memory, native_ranks, native_stages
from dinkster_qwen import native as qwen
from dinkster_sampling.cfg_guiders import OptionalCFGGuider
from dinkster_sampling.custom_sampling import SamplerCustomAdvanced
from dinkster_sampling.standard_sampling import PrepareSampling
from dinkster_wan import native as wan

GIB = 1 << 30
CAPACITY = 48 * GIB
# Bytes of the whole model, as the stand-in selection knows them.
WHOLE = 20 * GIB


class _Family(NamedTuple):
    """One family a worker samples natively, as a control needs to know it."""

    # The pack's module of native handles, and the handle of its diffusion model.
    module: Any
    model: Callable[[LocalAssetRef], Any]
    # The runtime class the pack loads its sampler with.
    sampler: str
    # One plain prompt, as the planner reads it to describe a call's text.
    prompt: Callable[[], list[list[Any]]]
    # The latent of one sample, which the runtime returns in the same shape, and the
    # shape the pack's node returns it in.
    latent: tuple[int, ...]
    returned: tuple[int, ...]
    # Whether the runtime loads the family for a caller with no grant. Qwen-Image loads
    # under a grant alone and refuses such a caller by name.
    loads_without_a_grant: bool = True


FAMILIES = {
    "flux": _Family(
        flux,
        flux.NativeFluxModel,
        "DinksterFluxSampler",
        lambda: [[torch.zeros(1, 3, 4096), {"pooled_output": torch.zeros(1, 768)}]],
        (1, 16, 8, 12),
        (1, 16, 8, 12),
    ),
    "wan": _Family(
        wan,
        wan.NativeWanModel,
        "DinksterWanSampler",
        lambda: [[torch.zeros(1, 3, 4096), {}]],
        (1, 48, 2, 8, 12),
        (1, 48, 2, 8, 12),
    ),
    "qwen_image": _Family(
        qwen,
        qwen.NativeQwenImageModel,
        "DinksterQwenImageSampler",
        lambda: [[torch.zeros(1, 3, 3584), {}]],
        (1, 16, 8, 12),
        # A frame axis of one, as the standard sampler leaves a Qwen-Image latent.
        (1, 16, 1, 8, 12),
        loads_without_a_grant=False,
    ),
}
# The family the running test samples: every control below runs once for each.
FAMILY = FAMILIES["flux"]


@pytest.fixture(autouse=True, params=sorted(FAMILIES))
def _each_family(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(request.module, "FAMILY", FAMILIES[request.param])


# The nodes a call samples through: K Sampler, or the three the editor puts in its
# place, of which the last, Sampler Custom Advanced, is the one a worker reserves for and
# the one that samples. Every control below runs once for each.
ROUTES = ("k_sampler", "editor_nodes")
ROUTE = ROUTES[0]


@pytest.fixture(autouse=True, params=ROUTES)
def _each_route(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(request.module, "ROUTE", request.param)


def _editor_nodes(model: object, cfg: float, prompt: object) -> tuple[Any, Any]:
    """What Prepare Sampling returns for the request every control makes, and the guider
    its guider node makes of it. Neither node touches native memory."""
    prepared = PrepareSampling.execute(
        model=model,
        noise_seed=1,
        steps=4,
        sampler_name="euler",
        scheduler="simple",
        denoise=1.0,
        add_noise="enable",
        start_at_step=0,
        end_at_step=10_000,
        return_with_leftover_noise=False,
    )
    guider = OptionalCFGGuider.execute(
        model=prepared["prepared_model"], positive=prompt, negative=prompt, cfg=cfg
    )["GUIDER"]
    return prepared, guider


# What the door raises when it refuses. A stand-in that lacks an attribute raises
# something else, and must not count as a refusal.
REFUSAL = (MemoryError, RuntimeError)


class _Ranks(NamedTuple):
    ranks: int
    split: str
    reason: str
    # Places among the offered devices, in rank order.
    devices: tuple[int, ...]


def _select(budgets: list[int], cfg: float) -> _Ranks:
    most = max(budgets)
    if most == 0:
        raise RuntimeError("No offered device was granted memory for the model")
    enough = min(most, WHOLE)
    roomy = [place for place, granted in enumerate(budgets) if granted >= enough]
    devices = tuple(roomy[: 1 if cfg == 1 else 2])
    reason = "" if len(devices) == len(budgets) else "fewer devices than offered"
    return _Ranks(len(devices), "single" if len(devices) == 1 else "guidance", reason, devices)


class _Backend:
    """A native backend that remembers every budget it was given."""

    _handle = object()

    def __init__(self, world: _World, budget_gib: float, device_ordinal: int) -> None:
        self.device_ordinal = device_ordinal
        self.allocated_vmm_bytes = 0
        # "managed" from its first grant, "ungranted" from its first load without one.
        self.claim: str | None = None
        self._world = world
        self.limit = round(budget_gib * GIB)
        world.opened.append((device_ordinal, self.limit))
        world.budgets.append((device_ordinal, self.limit))

    def resize_budget(self, limit: int) -> None:
        self.limit = limit
        self._world.budgets.append((self.device_ordinal, limit))

    def set_host_reclaimer(self, reclaimer: object) -> None:
        pass

    def pool_residency(self) -> dict[str, int | str]:
        return {
            "revision": 1,
            "host_pool": 1,
            "host_bytes": 0,
            "device_uuid": f"gpu-{self.device_ordinal}",
            "device_pool": 2,
            "device_bytes": 0,
            "shared_context_bytes": 0,
        }

    @staticmethod
    def idle_context_bytes(ordinal: int) -> int:
        return 0


class _Grant:
    """The runtime's grant for one call, open until the call's holds are released. As in
    the runtime, a grant that has closed assigns no device, and it keeps the schedule its
    call declared, the sampler's steps and name, to hold the call's sample to."""

    required = persistent = GIB

    def __init__(self, schedule: object = None) -> None:
        self.open = True
        self.schedule = schedule

    def loaded(self, model: object) -> None:
        pass

    def assign(self, backend: _Backend, nbytes: int) -> int:
        if not self.open:
            raise RuntimeError("The call's grant has closed")
        if backend.claim == "ungranted":
            raise RuntimeError(
                f"GPU {backend.device_ordinal}: a backend that loaded a model without a grant "
                "is given to no grant"
            )
        backend.claim = "managed"
        backend.resize_budget(nbytes)
        return nbytes


class _World:
    """A worker with two 48 GiB devices and a stand-in runtime.

    `opened` is every backend opened, with the budget it was opened at. `budgets` is
    every budget a backend was given, at opening or later. `asked` is the budgets each
    rank selection was offered, and `sampled` the device ordinals each sample ran on.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.opened: list[tuple[int, int]] = []
        self.budgets: list[tuple[int, int]] = []
        self.asked: list[list[int]] = []
        self.shapes: list[list[list[int]]] = []
        self.sampled: list[list[int]] = []
        self.backends: dict[int, _Backend] = {}
        # Every backend opened, where `backends` keeps the last opened on each device.
        self.every: list[_Backend] = []
        # Managed calls open in the process: each holds its grant from plan to release.
        self.calls_open = 0
        world = self

        def without_a_grant(backends: tuple[_Backend, ...]) -> None:
            """A load or a call that carries no grant claims its backends, or is refused."""
            if world.calls_open:
                raise RuntimeError(
                    "This process is under managed execution while a managed call is open: "
                    "this call carries no grant"
                )
            for backend in backends:
                if backend.claim == "managed":
                    raise RuntimeError(
                        f"GPU {backend.device_ordinal} is under managed execution: "
                        "the load carries no grant"
                    )
                backend.claim = "ungranted"

        def open_backend(budget_gib: float, device_ordinal: int) -> _Backend:
            backend = _Backend(world, budget_gib, device_ordinal)
            world.backends[device_ordinal] = backend
            world.every.append(backend)
            return backend

        class Sampler:
            """Loads and runs without a grant for a caller outside managed calls. Loaded
            under one, it runs each call only under the open grant that call passes, as
            the runtime does: a load binds none, and a grant passed for one call starts
            no later one."""

            def __init__(
                self, path: object, *, backends: tuple[_Backend, ...], grant: _Grant | None = None
            ) -> None:
                self.backends = backends
                self.managed = grant is not None
                if grant is None:
                    if not FAMILY.loads_without_a_grant:
                        raise RuntimeError(
                            f"{FAMILY.sampler} loads only under a managed grant. Pass the "
                            "grant of the call that declared its checkpoint."
                        )
                    without_a_grant(backends)

            def ensure_backends(
                self, backends: tuple[_Backend, ...], grant: _Grant | None = None
            ) -> None:
                if not self.managed:
                    without_a_grant(backends)
                self.backends = backends

            def mapped_bytes_by_rank(self) -> list[int]:
                return [0] * len(self.backends)

            def sample(
                self,
                positive: object,
                negative: object,
                *,
                height: int,
                width: int,
                dispatch: Callable[[_Ranks], None],
                grant: _Grant | None = None,
                **call: Any,
            ) -> memoryview[float]:
                ran = call["backends"]
                shape = FAMILY.latent
                assert (height, width) == shape[-2:]
                if not self.managed:
                    if grant is not None:
                        raise RuntimeError("A model loaded without a grant takes no grant")
                    without_a_grant(ran)
                elif grant is None:
                    raise RuntimeError(
                        "This model runs under managed execution: no grant was bound to it "
                        "for a call on this thread"
                    )
                elif not grant.open:
                    raise RuntimeError("The grant bound to this model has closed")
                elif grant.schedule != (call["steps"], call["sampler"]):
                    raise RuntimeError(
                        f"The call declared the schedule {grant.schedule} and samples "
                        f"{(call['steps'], call['sampler'])}"
                    )
                world.sampled.append([backend.device_ordinal for backend in ran])
                dispatch(_select([backend.limit for backend in ran], call["cfg"]))
                return memoryview(bytearray(4 * numpy.prod(shape).item())).cast("f", shape)

        def sampling_ranks(
            weights: object,
            budgets: list[int],
            steps: int,
            cfg: float,
            shapes: list[list[int]],
            *,
            ordinals: list[int] | None = None,
            **sampling: object,
        ) -> _Ranks:
            world.asked.append(list(budgets))
            world.shapes.append([list(shape) for shape in shapes])
            return _select(list(budgets), cfg)

        @contextmanager
        def admit_host(weights: object, **call: Any) -> Any:
            yield SimpleNamespace(required=GIB, persistent=GIB, loaded=lambda model: None)

        @contextmanager
        def managed_grant(weights: object, **call: Any) -> Any:
            grant = _Grant(call["schedule"])
            world.calls_open += 1
            try:
                yield grant
            finally:
                grant.open = False
                world.calls_open -= 1

        runtime = SimpleNamespace(
            cuda_visible_device_count=lambda: 2,
            cuda_device_capacity=lambda ordinal: CAPACITY,
            DinksterBackend=open_backend,
            sampling_ranks=sampling_ranks,
            admit_host=admit_host,
            managed_grant=managed_grant,
            host_weight_bytes_by_model=lambda models: [0] * len(models),
        )
        # Only the sampler of the family under test exists: a pack that loaded another
        # family's would fail on the name.
        setattr(runtime, FAMILY.sampler, Sampler)
        native = FAMILY.module
        modules = {"dinkster_runtime": runtime, "numpy": numpy, "torch": torch}
        monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
        monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
        pool = native_memory.NativePoolConsumer()
        for module in (native_memory, native_ranks, native_stages, native):
            monkeypatch.setattr(module, "native_pool", pool)
        for module in (native_memory, native_stages, native):
            monkeypatch.setattr(module, "import_module", modules.__getitem__)
        monkeypatch.setattr(native, "report_log", lambda level, text, data: None)
        self.model = apply_model_preferences(
            FAMILY.model(LocalAssetRef("model", "model", 1, "model")), max_gpus=2
        )

    def forget(self) -> None:
        """Clears what was recorded, and keeps what is resident."""
        for record in (self.opened, self.budgets, self.asked, self.shapes, self.sampled):
            record.clear()

    def invocation(
        self, cfg: float, *, model: object = None, latent: dict[str, object] | None = None
    ) -> InvocationView:
        """A sampling call of this world's model with its family's latent, or of `model`
        with a latent of metadata `latent`."""
        model = model or self.model
        prompt = FAMILY.prompt()
        latent_image = SimpleNamespace(meta=latent or {"shape": list(FAMILY.latent)})
        if ROUTE == "editor_nodes":
            _, guider = _editor_nodes(model, cfg, prompt)
            invocation = SimpleNamespace(
                node_type="dinkster.sampling.sampler_custom_advanced",
                inputs={
                    # The engine reads a guider's metadata from the value its node returned.
                    "guider": SimpleNamespace(
                        meta=comfy_resident_meta(guider), resolve=lambda: guider
                    ),
                    "latent_image": latent_image,
                },
            )
            assert isinstance(invocation, InvocationView)
            return invocation
        invocation = SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: model),
                "cfg": SimpleNamespace(resolve=lambda: cfg),
                "steps": SimpleNamespace(resolve=lambda: 4),
                "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
                "latent_image": latent_image,
                "positive": SimpleNamespace(meta={}, resolve=lambda: prompt),
                "negative": SimpleNamespace(meta={}, resolve=lambda: prompt),
            },
        )
        assert isinstance(invocation, InvocationView)
        return invocation

    def run(self, cfg: float) -> None:
        """The node's own work: one sample of the model."""
        prompt = FAMILY.prompt()
        if ROUTE == "editor_nodes":
            prepared, guider = _editor_nodes(self.model, cfg, prompt)
            output: Any = SamplerCustomAdvanced.execute(
                guider=guider,
                latent_image={"samples": torch.zeros(*FAMILY.latent)},
                **{name: prepared[name] for name in ("noise", "sampler", "sigmas")},
            )["output"]
            assert tuple(output["samples"].shape) == FAMILY.returned
            return
        sampled = self.model.sample_native(
            latent={"samples": torch.zeros(*FAMILY.latent)},
            positive=prompt,
            negative=prompt,
            seed=1,
            steps=4,
            cfg=cfg,
            sampler="euler",
        )
        assert tuple(sampled["samples"].shape) == FAMILY.returned

    def sample(self, cfg: float, grants: Mapping[int, int]) -> list[int]:
        """One call as the worker runs it: reserved, granted `grants` bytes on each
        reserved device by ordinal, then sampled. Returns the ordinals it reserved."""
        self.forget()
        with ExitStack() as holds:
            requests = plan_for_invocation(
                native_memory.plan_reservations, self.invocation(cfg), holds
            )
            reserved = sorted(
                int(request.residency.rsplit(":", 1)[1])
                for request in requests
                if request.residency.startswith("vram:")
            )
            with invocation_grants() as granted:
                granted["ram"] = GIB
                granted.update({f"vram:cuda:{ordinal}": grants[ordinal] for ordinal in reserved})
                self.run(cfg)
        return reserved


def _bound_to_the_call(world: _World, reserved: list[int], grants: Mapping[int, int]) -> None:
    """Every device the sample ran on was reserved and had its budget set, by this call,
    to what the call was granted on it; no other device was opened or resized."""
    assert len(world.sampled) == 1
    ran = world.sampled[0]
    assert ran and set(ran) <= set(reserved)
    assert {ordinal for ordinal, _ in world.budgets} == set(ran), (
        f"ran on {ran}, budgets set: {world.budgets}"
    )
    for ordinal, budget in world.budgets:
        assert budget == grants[ordinal], (
            f"GPU {ordinal} was given {budget}, and the call was granted {grants[ordinal]}"
        )


@pytest.mark.parametrize(
    ("grants", "ran"),
    [
        ({0: 40 * GIB, 1: 40 * GIB}, [0, 1]),
        # Both hold the model: each runs at its own grant, whichever is larger.
        ({0: 40 * GIB, 1: 30 * GIB}, [0, 1]),
        ({0: 30 * GIB, 1: 40 * GIB}, [0, 1]),
        # The second is granted less than the first and less than the model.
        ({0: 40 * GIB, 1: 10 * GIB}, [0]),
    ],
    ids=["equal", "larger_first", "larger_second", "second_too_small"],
)
def test_a_sample_runs_each_chosen_device_at_the_bytes_its_call_was_granted_there(
    monkeypatch: pytest.MonkeyPatch, grants: dict[int, int], ran: list[int]
) -> None:
    world = _World(monkeypatch)
    reserved = world.sample(3.5, grants)
    assert reserved == [0, 1]
    # Offered whole to reserve, then at the grants after admission.
    assert world.asked[-1] == [grants[0], grants[1]]
    assert world.sampled == [ran]
    assert world.opened == [(ordinal, grants[ordinal]) for ordinal in ran]
    _bound_to_the_call(world, reserved, grants)

    # The next call finds the backends resident and binds its own grants to them.
    again = {ordinal: grant - GIB for ordinal, grant in grants.items()}
    assert world.sample(3.5, again) == [0, 1]
    assert world.sampled == [ran] and not world.opened
    _bound_to_the_call(world, reserved, again)


@pytest.mark.parametrize(
    ("grants", "ran"),
    [
        # Each device is granted at least the model's bytes: both run a copy.
        ({0: 40 * GIB, 1: 20 * GIB}, [0, 1]),
        ({0: 20 * GIB, 1: 40 * GIB}, [0, 1]),
        # One is granted twice the model's bytes and the other half of them.
        ({0: 40 * GIB, 1: 10 * GIB}, [0]),
        ({0: 10 * GIB, 1: 40 * GIB}, [1]),
    ],
    ids=[
        "second_just_holds_the_model",
        "first_just_holds_the_model",
        "first_alone_holds_the_model",
        "second_alone_holds_the_model",
    ],
)
def test_a_guided_sample_runs_a_copy_of_the_model_only_on_a_device_granted_all_of_it(
    monkeypatch: pytest.MonkeyPatch, grants: dict[int, int], ran: list[int]
) -> None:
    """Guidance on two devices runs a whole copy of the model on each. A reserved device
    granted less than the model runs none: the sample runs on the device that holds the
    model, whichever ordinal it has, and the other is never opened."""
    world = _World(monkeypatch)
    reserved = world.sample(3.5, grants)
    assert reserved == [0, 1]
    assert world.sampled == [ran], (
        f"a model of {WHOLE // GIB} GiB ran on GPUs {world.sampled[0]} granted "
        f"{[grants[ordinal] // GIB for ordinal in world.sampled[0]]} GiB"
    )
    assert world.opened == [(ordinal, grants[ordinal]) for ordinal in ran], (
        "a device too small for the model was opened"
    )
    _bound_to_the_call(world, reserved, grants)


@pytest.mark.parametrize("usable", [0, 1], ids=["first_usable", "second_usable"])
@pytest.mark.parametrize("cfg", [3.5, 1.0], ids=["guided", "one_prediction"])
def test_one_usable_device_of_two_runs_the_sample_and_the_other_is_never_opened(
    monkeypatch: pytest.MonkeyPatch, usable: int, cfg: float
) -> None:
    """Two devices are reserved and another job takes all of one before the grant. The
    sample runs on the device that was granted memory, whichever ordinal it has."""
    world = _World(monkeypatch)
    grants = {usable: 40 * GIB, 1 - usable: 0}
    reserved: list[int] = []
    try:
        reserved = world.sample(cfg, grants)
    except REFUSAL as refused:
        if cfg != 1.0 or usable == 0:
            pytest.fail(f"refused with GPU {usable} granted 40 GiB: {refused}")
        # One prediction a step reserves the first device alone. When that one is granted
        # nothing there is no usable device, and the refusal is right.
        assert world.opened == [] and world.sampled == []
        return
    if usable not in reserved:
        pytest.fail(f"sampled with GPU {usable} not reserved: {reserved}")
    assert world.sampled == [[usable]]
    assert world.opened == [(usable, 40 * GIB)], "the rejected device was opened"
    _bound_to_the_call(world, reserved, grants)


@pytest.mark.parametrize("cfg", [3.5, 1.0], ids=["guided", "one_prediction"])
def test_a_call_granted_nothing_anywhere_with_nothing_resident_is_refused(
    monkeypatch: pytest.MonkeyPatch, cfg: float
) -> None:
    world = _World(monkeypatch)
    with pytest.raises(REFUSAL):
        world.sample(cfg, {0: 0, 1: 0})
    assert world.opened == [] and world.budgets == [] and world.sampled == []


def test_no_growth_on_a_device_that_holds_the_model_runs_within_what_it_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grant of zero is zero growth. On a device whose backend already holds bytes the
    call can reuse, the sample runs within those bytes. On a device that holds nothing
    it is a refusal of that device. The two are told apart for each device."""
    world = _World(monkeypatch)
    world.sample(3.5, {0: 40 * GIB, 1: 40 * GIB})
    held = 8 * GIB
    world.backends[0].allocated_vmm_bytes = held

    reserved = world.sample(3.5, {0: 0, 1: 0})
    assert reserved == [0, 1]
    assert world.asked[-1] == [held, 0]
    assert world.sampled == [[0]] and not world.opened
    # The first runs within what it holds; the second is not given a budget at all.
    assert world.budgets == [(0, held)]

    # With nothing held on either, the same grants are a refusal, and nothing is resized.
    world.backends[0].allocated_vmm_bytes = 0
    with pytest.raises(REFUSAL):
        world.sample(3.5, {0: 0, 1: 0})
    assert world.budgets == [] and world.sampled == []


@pytest.mark.parametrize(
    "opened_before_planning", [False, True], ids=["no_grants_opened", "grants_opened_and_empty"]
)
def test_a_call_that_holds_no_lease_is_refused_where_a_grant_of_no_growth_runs(
    monkeypatch: pytest.MonkeyPatch, opened_before_planning: bool
) -> None:
    """Ruled 2026-12-24 on #2374: grants that are open and empty are no lease, and a call
    that holds none is refused before a selection is asked for, a backend opened or
    resized, or a sample run, while it waits on another node and after its lease is
    released as much as before it is admitted. A live grant that lists its devices with
    no growth is a lease, and so is one whose host bytes are zero as well, since the host
    demand of a call can be zero: with the same bytes held on the first device, that call
    runs within them.

    Workers show a call that holds no lease in two ways. The in-process worker plans a
    call before it opens the call's grants. Every worker opens the grants empty and names
    each reserved device in them on admission, and empties them again when the lease is
    released: when it ends, and in the governed and host workers while the call waits on
    another node, after which it is admitted anew. Emptied grants read as zero on every
    device, as no growth does."""
    world = _World(monkeypatch)
    world.sample(3.5, {0: 40 * GIB, 1: 40 * GIB})
    held = 8 * GIB
    world.backends[0].allocated_vmm_bytes = held

    def refused_before_anything(when: str) -> None:
        world.forget()
        assert not granted_bytes("ram", default=None)
        assert not granted_bytes("vram:cuda:0", default=None)
        try:
            world.run(3.5)
        except REFUSAL:
            pass
        assert world.sampled == [], (
            f"a call that holds no lease sampled {when} on {world.sampled}, offered {world.asked}"
        )
        assert world.asked == [], f"a selection was asked for {when}: {world.asked}"
        assert world.opened == [] and world.budgets == []

    def runs_within_what_is_held(granted: dict[str, int], host: int) -> None:
        granted.update({"ram": host, "vram:cuda:0": 0, "vram:cuda:1": 0})
        world.forget()
        try:
            world.run(3.5)
        except REFUSAL as refused:
            pytest.fail(f"a call granted no growth and {host} host bytes was refused: {refused}")
        assert world.asked[-1] == [held, 0]
        assert world.sampled == [[0]] and not world.opened

    with ExitStack() as holds:
        granted = holds.enter_context(invocation_grants()) if opened_before_planning else None
        plan_for_invocation(native_memory.plan_reservations, world.invocation(3.5), holds)
        refused_before_anything("before it was admitted")

        if granted is None:
            granted = holds.enter_context(invocation_grants())
        runs_within_what_is_held(granted, GIB)
        runs_within_what_is_held(granted, 0)

        # The lease is released while the call waits on another node, and taken again.
        granted.clear()
        refused_before_anything("while it waited")
        runs_within_what_is_held(granted, 0)

        granted.clear()
        refused_before_anything("after its lease was released")


def _a_direct_caller_samples(world: _World, when: str) -> bool:
    """One sample by a caller outside any managed call, and whether it ran. Where the
    runtime loads the family for such a caller it runs, offered its devices whole. A
    family that loads under a grant alone is refused by the runtime, which says so, with
    nothing sampled and no backend claimed for a caller without a grant."""
    try:
        world.run(3.5)
    except REFUSAL as refused:
        if FAMILY.loads_without_a_grant:
            pytest.fail(f"a direct caller {when} was refused: {refused}")
        assert f"{FAMILY.sampler} loads only under a managed grant" in str(refused), refused
        assert world.sampled == []
        assert all(backend.claim != "ungranted" for backend in world.every)
        return False
    assert FAMILY.loads_without_a_grant, f"a direct caller {when} loaded with no grant"
    assert world.asked[-1] == [CAPACITY, CAPACITY] and world.sampled == [[0, 1]]
    return True


@pytest.mark.parametrize(
    "opened_before_planning", [False, True], ids=["planned_first", "grants_open_first"]
)
def test_an_engine_that_cannot_say_whether_a_call_holds_a_grant_runs_no_managed_call(
    monkeypatch: pytest.MonkeyPatch, opened_before_planning: bool
) -> None:
    """Only the engine can tell a call that reserved its devices and was not admitted
    from one that was (`dinkster_api.v1.has_grant`), and nothing stands in for it. On an
    engine build without that report a worker's call is refused by name when it is
    planned: the runtime opens no grant for it, no backend is opened or resized and
    nothing is sampled, whether the worker plans before it opens the call's grants or
    after it has admitted them. Work the node goes on to inside those grants is refused
    as well, before a selection is asked for. A direct caller, who plans nothing and asks
    the engine nothing, runs on whole devices, where the runtime loads the family for one.

    With the report the same call runs, so what is refused is the engine and not the
    call."""
    world = _World(monkeypatch)
    assert world.sample(3.5, {0: 40 * GIB, 1: 40 * GIB}) == [0, 1]
    assert world.sampled == [[0, 1]]

    monkeypatch.delattr("dinkster_api.v1.has_grant", raising=False)
    world.forget()
    with ExitStack() as holds:
        if opened_before_planning:
            granted = holds.enter_context(invocation_grants())
            granted.update({"ram": GIB, "vram:cuda:0": 40 * GIB, "vram:cuda:1": 40 * GIB})
        try:
            plan_for_invocation(native_memory.plan_reservations, world.invocation(3.5), holds)
        except RuntimeError as refused:
            assert "dinkster_api.v1.has_grant" in str(refused), refused
        else:
            pytest.fail("a managed call was planned on an engine that reports no grant")
        assert world.calls_open == 0, "the runtime opened a grant for a call that was refused"
        # A plan asks which devices would serve the call, which takes nothing.
        asked = list(world.asked)
        if opened_before_planning:
            # The node's own work, should a worker go on to it inside the open grants.
            with pytest.raises(REFUSAL):
                world.run(3.5)
        assert world.asked == asked, f"a refused call asked for a selection: {world.asked}"
        assert world.opened == [] and world.budgets == [] and world.sampled == []

    assert world.calls_open == 0
    assert granted_bytes("ram", default=None) is None
    _a_direct_caller_samples(world, "on an engine that reports no grant")


@pytest.mark.parametrize("first", ["direct", "managed"])
def test_a_direct_caller_between_managed_calls_samples_on_backends_no_grant_was_given(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """Ruled 2026-12-24 on #2374: a caller outside any managed call may use a fresh
    backend no grant was given while no grant is open, and nothing latches the process to
    managed execution for good. Direct and managed samples alternate here, five in a row
    starting with either. Each direct one is offered its devices whole and runs; each
    managed one runs at its own grants; neither is handed a backend the runtime holds to
    the other, and once each kind has run, a change of caller opens no further backend.
    What is not a direct caller stays refused throughout: a call reserved and not granted
    yet, and a context copied from a managed call that has ended.

    A family the runtime loads under a grant alone has no direct sample to alternate
    with: each direct turn is refused by name and leaves the managed calls' backends as
    they were, and the managed turns run as before."""
    world = _World(monkeypatch)
    grants = {0: 40 * GIB, 1: 40 * GIB}
    stale: list[contextvars.Context] = []

    def direct(when: str) -> None:
        world.forget()
        assert granted_bytes("ram", default=None) is None
        managed_budgets = [
            (backend, backend.limit) for backend in world.every if backend.claim == "managed"
        ]
        _a_direct_caller_samples(world, when)
        resized = [
            (backend.device_ordinal, budget, backend.limit)
            for backend, budget in managed_budgets
            if backend.limit != budget
        ]
        assert not resized, f"a direct caller {when} resized a managed call's backend: {resized}"

    def managed(when: str) -> None:
        with ExitStack() as holds:
            plan_for_invocation(native_memory.plan_reservations, world.invocation(3.5), holds)
            world.forget()
            # Reserved and not granted yet: not a direct caller.
            with pytest.raises(REFUSAL):
                world.run(3.5)
            assert CAPACITY not in [budget for offer in world.asked for budget in offer]
            assert world.sampled == [] and world.opened == []
            with invocation_grants() as granted:
                granted["ram"] = GIB
                granted.update(
                    {f"vram:cuda:{ordinal}": nbytes for ordinal, nbytes in grants.items()}
                )
                try:
                    world.run(3.5)
                except REFUSAL as refused:
                    pytest.fail(f"a managed call {when} was refused: {refused}")
                stale.append(contextvars.copy_context())
        _bound_to_the_call(world, [0, 1], grants)

    def a_stale_context_is_refused() -> None:
        world.forget()
        with pytest.raises(REFUSAL):
            stale[-1].run(world.run, 3.5)
        assert world.sampled == [] and world.opened == [] and world.budgets == []

    both_kinds = 0
    for turn in range(5):
        when = f"as sample {turn + 1} of five, {first} first"
        if (turn % 2 == 0) == (first == "direct"):
            direct(when)
        else:
            managed(when)
        if stale:
            a_stale_context_is_refused()
        if turn == 1:
            # One backend of each kind on each of the two devices, where the family has
            # both kinds of caller.
            both_kinds = len(world.every)
            if FAMILY.loads_without_a_grant:
                assert both_kinds == 4, [
                    (backend.device_ordinal, backend.claim) for backend in world.every
                ]
    assert len(world.every) == both_kinds, (
        f"a change of caller opened a backend: "
        f"{[(backend.device_ordinal, backend.claim) for backend in world.every]}"
    )


def test_a_sample_stays_on_the_devices_its_call_reserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One prediction a step reserves one device of the two the model may use. The
    second, though free, is not the call's: it is not offered, opened or sampled on."""
    world = _World(monkeypatch)
    reserved = world.sample(1.0, {0: 40 * GIB, 1: 40 * GIB})
    assert reserved == [0]
    assert world.asked[-1] == [40 * GIB]
    assert world.opened == [(0, 40 * GIB)] and world.sampled == [[0]]


def test_a_planned_call_with_no_grants_admitted_is_not_offered_whole_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers reserve a call before they admit it, and keep its plan after its lease
    ends. In between and afterwards the call has a plan and no grants. That is not a
    direct caller: it must not be handed the devices at their capacity."""
    world = _World(monkeypatch)
    with ExitStack() as holds:
        requests = plan_for_invocation(
            native_memory.plan_reservations, world.invocation(3.5), holds
        )
        assert [request.residency for request in requests][1:] == ["vram:cuda:0", "vram:cuda:1"]
        assert granted_bytes("vram:cuda:0", default=None) is None
        world.forget()
        with pytest.raises(REFUSAL):
            world.run(3.5)
        assert CAPACITY not in world.asked[-1:], "the selection was offered whole devices"
        assert world.opened == [] and world.sampled == []

        # Admitted, it runs; once the lease has ended it is refused again.
        with invocation_grants() as granted:
            granted.update({"ram": GIB, "vram:cuda:0": 40 * GIB, "vram:cuda:1": 40 * GIB})
            world.run(3.5)
            assert world.sampled == [[0, 1]]
        world.forget()
        with pytest.raises(REFUSAL):
            world.run(3.5)
        assert world.budgets == [] and world.sampled == []


def test_a_context_copied_from_a_call_that_ended_cannot_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thread or task started by a call keeps a copy of its context. When the call
    ends the copy sees the call's grants emptied, and must lose its devices with them:
    it is not sized by what the ended call was granted, nor by what the devices hold."""
    world = _World(monkeypatch)
    stale: list[contextvars.Context] = []
    original = world.run

    def run_and_keep_the_context(cfg: float) -> None:
        original(cfg)
        stale.append(contextvars.copy_context())

    monkeypatch.setattr(world, "run", run_and_keep_the_context)
    world.sample(3.5, {0: 40 * GIB, 1: 40 * GIB})
    for backend in world.backends.values():
        backend.allocated_vmm_bytes = 8 * GIB
    world.forget()
    assert stale[0].run(lambda: granted_bytes("vram:cuda:0", default=None)) == 0
    with pytest.raises(REFUSAL):
        stale[0].run(original, 3.5)
    assert world.budgets == [] and world.sampled == []


def test_the_reservation_reads_the_latent_shapes_in_the_order_the_plan_names_its_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`HostPlan.streams` and `offered_ranks` are how a reservation offers the model's
    devices whole and tells the runtime the sample's size, for a latent with one stream
    and for one with several."""
    world = _World(monkeypatch)
    weights = ({"kind": "minimax_h3.diffusion", "path": Path("h3.safetensors")},)
    video, audio = [1, 24, 5, 30, 52], [1, 32, 2, 80]

    flux_plan = world.model.native_host_plan()

    def planned(streams: tuple[str, ...], meta: dict[str, object]) -> None:
        plan = native_memory.HostPlan(
            "sampler", weights, devices=2, streams=streams, text=flux_plan.text
        )
        # A native model by what the sampling nodes ask of one: it plans its own
        # reservation and has a sample of its own, which a reservation never calls.
        model = SimpleNamespace(
            _dinkster_reservation_plan="native",
            native_host_plan=lambda: plan,
            sample_native=lambda **_: None,
        )
        invocation = world.invocation(3.5, model=model, latent=meta)
        with ExitStack() as holds:
            plan_for_invocation(native_memory.plan_reservations, invocation, holds)

    # The latent's own order of streams does not matter; the plan's does.
    planned(("video", "audio"), {"stream_shapes": {"audio": audio, "video": video}})
    assert world.asked == [[CAPACITY, CAPACITY]] and world.shapes == [[video, audio]]
    world.forget()
    planned((), {"shape": [1, 16, 8, 12], "stream_shapes": {"audio": audio}})
    assert world.shapes == [[[1, 16, 8, 12]]]
    for streams, meta in [
        (("video", "audio"), {"stream_shapes": {"video": video}}),
        (("video", "audio"), {"shape": video}),
        ((), {"stream_shapes": {"video": video}}),
    ]:
        with pytest.raises(ValueError, match="Missing native latent shapes"):
            planned(streams, meta)

    # Offered with budgets by ordinal, the runtime is asked with those budgets in the
    # order of the ordinals, and the places it answers with are read back as ordinals.
    plan = native_memory.HostPlan("sampler", weights, devices=2)
    world.forget()
    chosen = native_memory.offered_ranks(plan, 4, 3.5, [video], {3: 40 * GIB, 1: 30 * GIB})
    assert world.asked == [[30 * GIB, 40 * GIB]] and chosen.devices == (1, 3)
    chosen = native_memory.offered_ranks(plan, 4, 3.5, [video], {1: 10 * GIB, 3: 40 * GIB})
    assert chosen.devices == (3,)
