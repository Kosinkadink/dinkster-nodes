"""Worker-local accounting for native storage, without owning model lifetimes.

A node names the native weights a call runs. The runtime reads what they need on the
host from their checkpoints and decides which host copies to keep; no byte count for
host memory is worked out here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import version
from typing import Any, NamedTuple, Protocol, cast

from dinkster_api import v1 as engine_api
from dinkster_api.v1 import (
    FullReleaseResult,
    InvocationView,
    PressureSignal,
    ReservationRequest,
    Shedder,
    default_pool,
    device_reclaimer,
    granted_bytes,
    hold_for_invocation,
    obtain_resident,
)

# Native weights a call runs, as the runtime names them: each item has a "kind" such
# as "minimax_h3.diffusion", its checkpoint "path" and what that kind needs to know of
# the call. The runtime reads every size from the checkpoints.
type Weights = Sequence[Mapping[str, object]]


class OfferedRanks(NamedTuple):
    """The devices a sample or a text encoder runs on, by ordinal in the order of its
    ranks or parts, its split, and why the requested split or some offered devices are
    not used."""

    devices: tuple[int, ...]
    split: str
    reason: str

    @property
    def ranks(self) -> int:
        return len(self.devices)


@dataclass(frozen=True)
class TextStream:
    """One conditioning input of a native sampling call, as its sampler is handed it."""

    # What the runtime is told of the stream: the exact "shape" of its text, the "dtype"
    # its caller holds the text in, and what else the family's sampler copies with it.
    # The runtime works out its own copies from these.
    facts: Mapping[str, object]
    # Bytes of the copies Python makes of the stream before the runtime reads it. They
    # are the caller's own data and are counted apart from the runtime's copies.
    python_bytes: int = 0


@dataclass(frozen=True)
class HostPlan:
    """What a native model handle runs, for nodes that only know it as CLIP or MODEL."""

    key: str
    weights: Weights
    devices: int = 1
    # A checkpoint shared by handles that differ only in private adapter factors.
    checkpoint: str | None = None
    # Options the runtime uses to choose how many of the devices sample.
    sampling: Mapping[str, object] | None = None
    # Roles of the sampled latent's streams in the model's order, for a latent with
    # several. The runtime reads the sample's size from their shapes.
    streams: tuple[str, ...] = ()
    # A Python object the call loads beside the weights unless it is already resident,
    # by its resident key and its bytes. The runtime holds no weights for it.
    companion: tuple[str, int] | None = None
    # Describes one conditioning input of a sampling call from the value itself.
    text: Callable[[object], TextStream] | None = None
    # How a text encoder is laid out: the method it loads with as the split, and its
    # devices. The sampler's devices are chosen for each sample instead.
    encoder: OfferedRanks = OfferedRanks((0,), "single", "")


class HostPlanned(Protocol):
    def native_host_plan(self) -> HostPlan: ...


class SamplingCall(HostPlanned, Protocol):
    """One native sampling call, held by the guider Sampler Custom Advanced runs: what
    K Sampler reads from its own inputs."""

    @property
    def steps(self) -> int: ...

    @property
    def sampler(self) -> str: ...

    @property
    def cfg(self) -> float: ...

    @property
    def positive(self) -> object: ...

    @property
    def negative(self) -> object: ...


class ManagedGrant(Protocol):
    """The runtime's grant for one call: its host admission, the weights it declared and
    the devices it is given. The runtime loads and runs a model under it only while it
    is open, and only on those devices."""

    required: int
    persistent: int

    def loaded(self, model: object) -> None: ...

    def assign(self, backend: Any, nbytes: int) -> int: ...


# Devices in runner order: a count names the first of them, a sequence their ordinals.
type Devices = int | Sequence[int]


def _ordinals(devices: Devices) -> tuple[int, ...]:
    return tuple(range(devices)) if isinstance(devices, int) else tuple(devices)


@dataclass
class _NativePlan:
    # Ordinals of the devices reserved for the call.
    devices: tuple[int, ...]
    initial: dict[int, int]
    backends: dict[int, NativeBackend]
    grant: ManagedGrant
    # False once the call the plan was made for has ended.
    live: bool = True


_layout: ContextVar[_NativePlan | None] = ContextVar("native_layout", default=None)


@contextmanager
def _device_plan(plan: _NativePlan) -> Generator[None, None, None]:
    token = _layout.set(plan)
    try:
        yield
    finally:
        plan.live = False
        _layout.reset(token)


def _plan() -> _NativePlan | None:
    """The native plan of the call running in this context.

    A thread or task a call started keeps a copy of its context, and with it the plan,
    after the call has ended. The plan's grant is closed by then and its backends are
    other calls' to budget, so a plan that has ended is no plan.
    """
    plan = _layout.get()
    return plan if plan is not None and plan.live else None


def _grant_report() -> Callable[[], bool]:
    """The engine's report of whether the call running here holds a grant.

    Only a call the worker manages asks for it. An engine build without the report
    cannot tell a call that reserved devices and was not admitted from an admitted one,
    and nothing here stands in for it: such an install is refused by name, first when a
    call is planned, before anything is admitted, opened or sampled.
    """
    report = getattr(engine_api, "has_grant", None)
    if report is None:
        raise RuntimeError(
            f"The installed Dinkster engine (dinkster-api {version('dinkster-api')}) "
            "does not report whether a call holds a memory grant "
            "(dinkster_api.v1.has_grant), so a worker that manages memory cannot plan "
            "or run native models with it. Install the engine build these packs are "
            "paired with"
        )
    return cast("Callable[[], bool]", report)


def _call_plan() -> _NativePlan | None:
    """The plan of the call a worker that manages memory is running, or None for a
    direct caller.

    A managed call has both a plan and grants. One without the other is refused before
    a backend is opened or resized: a call that planned no native weights must not run
    on device memory the pool happens to hold, and a call that reserved devices and was
    not admitted yet, or whose lease has ended, must not be handed them whole as a
    direct caller is.
    """
    plan = _layout.get()
    if plan is None and granted_bytes("ram", default=None) is None:
        return None
    if plan is None or not plan.live:
        raise MemoryError(
            "This worker manages memory and the call planned no native weights, "
            "so no native model can be loaded or run for it"
        )
    if not _grant_report()():
        raise MemoryError(
            "This call reserved native memory and holds no grant for it, "
            "so no native model can be loaded or run for it"
        )
    return plan


def reserved_devices() -> tuple[int, ...] | None:
    """Ordinals of the devices reserved for this call, or None for a direct caller."""
    plan = _call_plan()
    return plan.devices if plan is not None else None


def refuse_unported(what: str) -> None:
    """Refuse a native model that runs under no grant in a call the worker manages.

    Such a model opens a backend of its own, and the runtime holds none of its loads or
    runs to a grant, so a managed call would run it on memory nothing planned. A call is
    the worker's from the moment it reserves native memory, before the worker admits it,
    and a context copied from it stays the worker's once the call has ended. A direct
    caller is not refused.
    """
    if granted_bytes("ram", default=None) is not None or _layout.get() is not None:
        raise MemoryError(
            f"{what} does not run under a memory grant, so a call the worker manages "
            "cannot load or run it"
        )


def _whole_device(runtime: Any, ordinal: int) -> int | None:
    """The bytes a direct caller may map on device ``ordinal``: all of a CUDA device, or
    None on a worker that sees no CUDA device, where the runtime computes in host memory
    and there is no device to measure."""
    try:
        return cast("int", runtime.cuda_device_capacity(ordinal))
    except (OSError, RuntimeError):
        if runtime.cuda_visible_device_count():
            raise
        return None


class NativeBackend(Protocol):
    device_ordinal: int

    @property
    def allocated_vmm_bytes(self) -> int: ...

    @staticmethod
    def idle_context_bytes(ordinal: int) -> int: ...

    @staticmethod
    def last_process_vram_bytes(ordinal: int) -> int | None: ...

    def pool_residency(self) -> dict[str, int | str]: ...

    def reclaim_vram(self, nbytes: int) -> int: ...

    def release_host_ram(self, nbytes: int) -> int: ...


@dataclass(frozen=True)
class _Pool:
    revision: int
    nbytes: int
    device: str
    backend: NativeBackend | None


class NativePoolConsumer:
    """Count physical pools once, even when several backends share them.

    Native reclaim trims only idle storage. Referenced models remain
    under default_pool's invalidation and pin gates, including zero-cost ones.
    """

    def __init__(self) -> None:
        self._backends: list[weakref.ReferenceType[NativeBackend]] = []
        self._contexts: dict[int, tuple[str, type[NativeBackend]]] = {}
        self._shared: weakref.WeakValueDictionary[int, NativeBackend] = (
            weakref.WeakValueDictionary()
        )
        self._models: weakref.WeakValueDictionary[tuple[str, str | None], object] = (
            weakref.WeakValueDictionary()
        )
        self._lock = threading.Lock()
        self._reclaim_lock = threading.Lock()
        self._active: Counter[str] = Counter()
        self._mapped: weakref.WeakKeyDictionary[Any, dict[str, int]] = weakref.WeakKeyDictionary()
        self._peers: dict[str, Callable[[str, int], int]] = {}

    def peer_reclaimer(self, ordinal: int) -> Callable[[int], int]:
        # Rust can call from a rank thread without the invocation's context.
        # Keep the callback stable across leases, never the lease itself.
        device = f"vram:cuda:{ordinal}"

        def reclaim(size: int) -> int:
            # Native code can call back while an idle trim holds _reclaim_lock.
            with self._lock:
                peer = self._peers.get(device)
            return peer(device, size) if peer else 0

        return reclaim

    @contextmanager
    def use_devices(self, using: Devices) -> Generator[None, None, None]:
        # A node can refill its entire budget between kernels. A competing
        # worker cannot take those pages until this node stops using its grant.
        devices = tuple(f"vram:cuda:{i}" for i in _ordinals(using))
        with self._reclaim_lock, self._lock:
            self._active.update(devices)
            peer = device_reclaimer()
            for device in devices:
                if peer and self._active[device] == 1:
                    self._peers[device] = peer
                else:
                    self._peers.pop(device, None)
        try:
            yield
        finally:
            with self._reclaim_lock:
                with self._lock:
                    for device in devices:
                        self._peers.pop(device, None)
                    self._active.subtract(devices)
                self._refresh_mappings()

    def _refresh_mappings(self) -> None:
        # Rust lends mutable ranks to the sampler. Read mappings only between
        # invocations; the panel can read the last snapshot while ranks are busy.
        if any(self._active.values()) or not self._mapped:
            return
        models = list(self._mapped)
        host = import_module("dinkster_runtime").host_weight_bytes_by_model(models)
        for model, ram in zip(models, host, strict=True):
            sizes = self._mapped[model]
            sizes["ram"] = ram
            try:
                if hasattr(model, "mapped_bytes_by_rank"):
                    values = zip(model.backends, model.mapped_bytes_by_rank(), strict=True)
                else:
                    values = [(model.backend, model.mapped_vmm_bytes)]
                sizes.update({f"vram:cuda:{be.device_ordinal}": size for be, size in values})
            except RuntimeError:
                # A failed counter read must not replace a sampling error or
                # leave a stale manual unload target in Model Control.
                sizes.clear()
                logging.getLogger(__name__).warning(
                    "Cannot read native model mappings", exc_info=True
                )

    def label_model(self, model: Any, name: str) -> None:
        with self._reclaim_lock:
            sizes = self._mapped.setdefault(model, {})

        def park(device: str) -> int:
            if not self._reclaim_lock.acquire(blocking=False):
                return 0
            try:
                if any(self._active.values()) or not sizes.get(device):
                    return 0
                before = self.footprint(device)
                if hasattr(model, "park_rank"):
                    rank = next(
                        i
                        for i, be in enumerate(model.backends)
                        if device == f"vram:cuda:{be.device_ordinal}"
                    )
                    reported = model.park_rank(rank)
                else:
                    reported = model.park_to_host()
                self._refresh_mappings()
                return min(reported, max(0, before - self.footprint(device)))
            finally:
                self._reclaim_lock.release()

        default_pool().label(model, name, pooled=sizes, park=park)

    def track(self, backend: NativeBackend, *, shared: bool = False) -> None:
        with self._lock:
            if shared:
                self._shared[backend.device_ordinal] = backend
            if any(reference() is backend for reference in self._backends):
                return
            self._backends.append(weakref.ref(backend))
        if getattr(backend, "_handle", None) is not None:
            uuid = str(backend.pool_residency()["device_uuid"])
            if uuid != "cpu":
                # The static reader survives model eviction without retaining the backend.
                with self._lock:
                    self._contexts[backend.device_ordinal] = (uuid, type(backend))

    def track_model(self, key: str, model: object, *, checkpoint: str | None = None) -> None:
        with self._lock:
            self._models[key, checkpoint] = model

    def obtain_model(
        self,
        key: str,
        load: Callable[[], Any],
        grant: ManagedGrant | None,
        *,
        checkpoint: str | None = None,
    ) -> Any:
        # The runtime keeps a handle to one kind of caller for its entire lifetime: one
        # loaded under a grant runs each call under the grant that call passes, and one
        # loaded without takes none. Only the checkpoint backing can be shared across
        # that boundary.
        if grant is None:
            key = f"direct:{key}"
        model = obtain_resident(key, load, ram_bytes=lambda _: 0)
        self.track_model(key, model, checkpoint=checkpoint)
        return model

    def model_loaded(self, model: object) -> None:
        """Tell this call's admission what ``model`` holds on the host now.

        The runtime then stops keeping room for bytes the call has already allocated,
        and can give that room to host copies that save a later read.
        """
        plan = _plan()
        if plan is not None:
            plan.grant.loaded(model)

    def _pin_weights(self, key: str, checkpoint: str | None = None) -> object | None:
        pool = default_pool()
        if pool.pin_for_invocation(key):
            with self._lock:
                return self._models.get((key, checkpoint))
        return None

    def _pin_sibling(self, key: str, checkpoint: str) -> object | None:
        # A sibling sampler shares checkpoint owners, never its private LoRA factors.
        # Pin the resident as well as its weights so Rust keeps the packed entry alive.
        with self._lock:
            siblings = [k for k, source in self._models if source == checkpoint and k != key]
        for sibling in siblings:
            model = self._pin_weights(sibling, checkpoint)
            if model is not None:
                return model
        return None

    def _reusable(self, ordinal: int) -> int:
        with self._lock:
            backend = self._shared.get(ordinal)
            context = self._contexts.get(ordinal)
            if any(
                (b := ref()) is not None
                and b.device_ordinal == ordinal
                and b is not backend
                and getattr(b, "_handle", None) is not None
                for ref in self._backends
            ):
                return 0
        if backend is not None and getattr(backend, "_handle", None) is not None:
            return backend.allocated_vmm_bytes
        return context[1].idle_context_bytes(ordinal) if context else 0

    def device_budget(self, ordinal: int) -> int | None:
        """The bytes this call may map on device ``ordinal``, or None for a direct
        caller. A device the call can map nothing on is refused."""
        limit = self.device_limit(ordinal)
        if limit == 0:
            raise MemoryError(f"No native memory available on vram:cuda:{ordinal}")
        return limit

    def device_limit(self, ordinal: int) -> int | None:
        """``device_budget`` for a caller that chooses among its devices: zero for a
        device that was granted no growth and holds nothing the call can reuse."""
        device = f"vram:cuda:{ordinal}"
        grant = granted_bytes(device, default=None)
        if grant is None:
            return None
        # Admission can trim idle pages. Snapshot after admission, before any
        # stage spends the grant, so later stages cannot count those bytes again.
        plan = _plan()
        if plan is None:
            held = self._reusable(ordinal)
        else:
            if ordinal not in plan.devices:
                raise MemoryError(f"Device outside the native allocation plan: {device}")
            if ordinal not in plan.initial:
                plan.initial[ordinal] = self._reusable(ordinal)
            held = plan.initial[ordinal]
        return min(held + grant, import_module("dinkster_runtime").cuda_device_capacity(ordinal))

    def backends(self, devices: Devices) -> tuple[tuple[Any, ...], ManagedGrant | None]:
        """Open ``devices`` in the order given and apply this invocation's grants to
        them, even when the model is already resident.

        Also returns the call's grant when the worker manages the call, and None for a
        direct caller. A managed call loads and binds every model with the grant, and
        its backends are given to the grant with their budgets, so the runtime refuses
        loads that carry no grant on them. Managed backends read weights from their
        checkpoint a block at a time, and the runtime keeps a host copy of a block while
        the host has memory for it.

        A managed call needs both its plan and its grants (``_call_plan``): without
        either it is refused here, before a backend is opened or resized.
        """
        runtime = import_module("dinkster_runtime")
        plan = _call_plan()
        grant = plan.grant if plan is not None else None

        def acquire(ordinal: int) -> Any:
            # Text and frame encoders in a reference node spend one grant.
            if plan is not None and ordinal in plan.backends:
                return plan.backends[ordinal]
            limit = self.device_budget(ordinal)

            def create() -> Any:
                budget = _whole_device(runtime, ordinal) if limit is None else limit
                # A backend given no budget keeps the runtime's default.
                sized = {} if budget is None else {"budget_gib": budget / (1 << 30)}
                backend = runtime.DinksterBackend(**sized, device_ordinal=ordinal)
                backend.set_host_reclaimer(self.peer_reclaimer(ordinal))
                return backend

            backend = obtain_resident(
                json.dumps(["native_backend", os.getenv("DK_BACKEND"), ordinal, grant is not None]),
                create,
                ram_bytes=lambda _: 0,
            )
            if limit is not None:
                if grant is None:
                    backend.resize_budget(limit)
                else:
                    grant.assign(backend, limit)
                if plan is not None:
                    plan.backends[ordinal] = backend
            self.track(backend, shared=grant is not None)
            return backend

        return tuple(acquire(ordinal) for ordinal in _ordinals(devices)), grant

    def requests(
        self,
        key: str,
        weights: Weights,
        *,
        devices: Devices = 1,
        extra_ram: int = 0,
        schedule: tuple[int, str] | None = None,
        checkpoint: str | None = None,
        vision_key: str | None = None,
        conditioning: Mapping[str, object] | None = None,
        latent: object = None,
    ) -> tuple[ReservationRequest, ...]:
        """Reserve what running ``weights`` on ``devices`` requires.

        The runtime works out the host bytes from the checkpoints and from the copies
        the host already has. ``extra_ram`` is the caller's own data that the call
        copies to the host, and ``schedule`` the sampler's steps and name.
        ``conditioning`` describes what a sampling call is given, stream by stream. The
        runtime works out the copies its sampler makes of them, so their bytes are no
        part of ``extra_ram``. ``latent`` is the shape of the latent a sampling call
        starts from, or of each of its streams by role. The runtime refuses the call a
        sample of another schedule or from another latent.

        An engine that cannot report a call's grant is refused here (``_grant_report``),
        before the runtime opens a grant for the call.
        """
        _grant_report()
        model = self._pin_weights(key, checkpoint)
        # Only this handle's ranks hold its adapter factors.
        factors = () if model is None else (model,)
        if model is None and checkpoint is not None:
            model = self._pin_sibling(key, checkpoint)
        encoder = self._pin_weights(vision_key) if vision_key is not None else None
        runtime = import_module("dinkster_runtime")
        ordinals = _ordinals(devices)
        # The grant is the call's host admission and names the weights it may load.
        grant: ManagedGrant = hold_for_invocation(
            runtime.managed_grant(
                [dict(item) for item in weights],
                models=tuple(m for m in (model, encoder) if m is not None),
                factors=factors,
                ranks=len(ordinals),
                extra=extra_ram,
                schedule=schedule,
                vision=encoder is not None,
                conditioning=conditioning,
                latent=latent,
            )
        )
        hold_for_invocation(_device_plan(_NativePlan(ordinals, {}, {}, grant)))
        working_set = grant.persistent
        # The call must be able to allocate this much. Host copies beyond it belong to
        # the runtime, which keeps them while the host has memory and sheds them here.
        requests = [ReservationRequest("ram", grant.required)]
        capacity = runtime.cuda_device_capacity
        for ordinal in ordinals:
            device = f"vram:cuda:{ordinal}"
            held = self._reusable(ordinal)
            total = capacity(ordinal)
            # All current pages can disappear before admission. The governor
            # already subtracts live footprints from the available capacity.
            requests.append(
                ReservationRequest(
                    device,
                    total,
                    minimum_bytes=0,
                    reusable_bytes=held,
                    current_footprint=self.footprint,
                    device_capacity=total,
                    working_set=working_set,
                    reusable_pools=(self,),
                )
            )
        return tuple(requests)

    def _pools(self) -> dict[tuple[str, int], _Pool]:
        # Keep the newest revision independently for each physical pool. The
        # host pool is shared across device ordinals; device pools use UUIDs,
        # while their reported residency classes stay worker-local.
        pools: dict[tuple[str, int], _Pool] = {}
        with self._lock:
            self._backends = [reference for reference in self._backends if reference() is not None]
            references = tuple(self._backends)
            contexts = dict(self._contexts)
        for reference in references:
            backend = reference()
            if backend is None or getattr(backend, "_handle", None) is None:
                continue
            snapshot = backend.pool_residency()
            revision = int(snapshot["revision"])
            physical = str(snapshot["device_uuid"])
            if physical != "cpu":
                contexts.pop(backend.device_ordinal, None)
            # Independent budgets share the physical pool and primary context.
            device_bytes = int(snapshot["device_bytes"]) + int(snapshot["shared_context_bytes"])
            for key, device, nbytes in (
                (("ram", int(snapshot["host_pool"])), "ram", int(snapshot["host_bytes"])),
                (
                    (physical, int(snapshot["device_pool"])),
                    "ram" if physical == "cpu" else f"vram:cuda:{backend.device_ordinal}",
                    device_bytes,
                ),
            ):
                if key not in pools or revision > pools[key].revision:
                    pools[key] = _Pool(revision, nbytes, device, backend)
        for ordinal, (uuid, driver) in contexts.items():
            if retained := driver.idle_context_bytes(ordinal):
                pools[uuid, 0] = _Pool(0, retained, f"vram:cuda:{ordinal}", None)
        return pools

    def unmeasured_process_devices(self) -> tuple[str, ...]:
        # CUDA can retain modules after the last backend closes, even with no known pages.
        with self._lock:
            contexts = dict(self._contexts)
        return tuple(
            f"vram:cuda:{ordinal}"
            for ordinal, (_, driver) in contexts.items()
            if driver.last_process_vram_bytes(ordinal) is None
        )

    def footprint_devices(self) -> tuple[str, ...]:
        return tuple(sorted({pool.device for pool in self._pools().values()}))

    def device_uuids(self) -> dict[str, str]:
        """Physical identities for mapping worker-local CUDA lanes on the host."""
        return {
            pool.device: uuid for (uuid, _), pool in self._pools().items() if pool.device != "ram"
        }

    def footprint(self, device: str) -> int:
        return sum(pool.nbytes for pool in self._pools().values() if pool.device == device)

    async def full_release(self) -> FullReleaseResult:
        return await asyncio.to_thread(self._full_release)

    def _full_release(self) -> FullReleaseResult:
        with self._reclaim_lock:
            if any(self._active.values()):
                return FullReleaseResult("busy")
            # The resident pool owns live models. Only trim idle native pages;
            # CUDA can retain its context after all model storage is gone.
            for (physical, _), pool in self._pools().items():
                if pool.backend is not None and pool.nbytes:
                    self._trim(pool.backend, physical, pool.nbytes)
            self._refresh_mappings()
            return FullReleaseResult("complete")

    @staticmethod
    def _trim(backend: NativeBackend, physical: str, size: int) -> int:
        if physical == "ram":
            return backend.release_host_ram(size)
        return backend.reclaim_vram(size)

    async def shed(self, pressure: PressureSignal) -> int:
        # Item-targeted requests belong to the resident pool's reference gates.
        if pressure.items is not None or pressure.bytes_needed <= 0:
            return 0
        return await asyncio.to_thread(self._shed, pressure)

    def _shed(self, pressure: PressureSignal) -> int:
        # Serialize reclaim in the executor, never on the event loop or under
        # the backend registry lock. Cancellation must not unlock an active call.
        with self._reclaim_lock:
            if self._active[pressure.device]:
                return 0
            pools = self._pools()
            initial = sum(pool.nbytes for pool in pools.values() if pool.device == pressure.device)
            credited = 0
            for (physical, _), pool in pools.items():
                if pool.device != pressure.device or pool.nbytes == 0 or pool.backend is None:
                    continue
                before = self.footprint(pressure.device)
                remaining = pressure.bytes_needed - credited
                reported = self._trim(pool.backend, physical, remaining)
                # Concurrent allocation can reduce the observed drop; unrelated
                # release can increase it. Neither may inflate our reclaim credit.
                after = self.footprint(pressure.device)
                credited += min(max(0, reported), max(0, before - after))
                if credited >= pressure.bytes_needed:
                    break
            self._refresh_mappings()
            return min(credited, max(0, initial - self.footprint(pressure.device)))


native_pool = NativePoolConsumer()


def native_runtime() -> Any:
    """The runtime module, imported on first use so that packs load without it."""
    return import_module("dinkster_runtime")


def offered_ranks(
    plan: HostPlan,
    steps: int,
    cfg: float,
    shapes: Sequence[Sequence[int]],
    budgets: Mapping[int, int] | None = None,
) -> OfferedRanks:
    """The runtime's choice of devices and split for a sample of ``plan``.

    ``budgets`` are the bytes each offered device may map, by ordinal. Without them
    each of the model's devices is offered whole, as before any is reserved. The same
    devices are chosen whatever order they are offered in.
    """
    runtime = native_runtime()
    if budgets is None:
        budgets = {
            ordinal: runtime.cuda_device_capacity(ordinal) for ordinal in range(plan.devices)
        }
    ordinals = sorted(budgets)
    chosen = runtime.sampling_ranks(
        [dict(item) for item in plan.weights],
        [budgets[ordinal] for ordinal in ordinals],
        steps,
        cfg,
        shapes,
        ordinals=ordinals,
        **(plan.sampling or {}),
    )
    # Places among the offered devices, in rank order.
    places: Sequence[int] = chosen.devices
    return OfferedRanks(tuple(ordinals[place] for place in places), chosen.split, chosen.reason)


def plan_reservations(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    name = {
        "dinkster.conditioning.clip_text_encode": "clip",
        "dinkster.sampling.k_sampler": "model",
        "dinkster.sampling.k_sampler_advanced": "model",
        # The last of the nodes the editor puts in place of K Sampler.
        "dinkster.sampling.sampler_custom_advanced": "guider",
    }.get(invocation.node_type)
    if name is None or name not in invocation.inputs:
        return ()
    if invocation.inputs[name].meta.get("reservationPlan") is None:
        return ()
    handle = invocation.inputs[name].resolve()
    plan = cast(HostPlanned, handle).native_host_plan()
    if name == "clip":
        extra = 0
        if plan.companion is not None and not default_pool().pin_for_invocation(plan.companion[0]):
            extra = plan.companion[1]
        return native_pool.requests(
            plan.key, plan.weights, devices=plan.encoder.devices, extra_ram=extra
        )
    if name == "guider":
        # The guider holds the call its node and Prepare Sampling were given.
        call = cast(SamplingCall, handle)
        cfg, steps, sampler = call.cfg, call.steps, call.sampler

        def text(role: str) -> object:
            return getattr(call, role)
    else:
        cfg = invocation.inputs["cfg"].resolve() if "negative" in invocation.inputs else 1.0
        steps = invocation.inputs["steps"].resolve()
        sampler = invocation.inputs["sampler_name"].resolve()

        def text(role: str) -> object:
            return invocation.inputs[role].resolve()

    if not isinstance(cfg, (float, int)) or type(steps) is not int or not isinstance(sampler, str):
        raise ValueError("Invalid native sampling plan")
    # The call samples from this latent and no other: the runtime holds it to the shape
    # of each of the model's streams by role, or of the one tensor of a latent that has
    # no streams.
    meta = invocation.inputs["latent_image"].meta
    latent: object = meta.get("shape")
    shapes: list[object] = [latent]
    if plan.streams:
        found = meta.get("stream_shapes")
        streams: Mapping[str, object] = (
            cast("Mapping[str, object]", found) if isinstance(found, Mapping) else {}
        )
        by_role = {role: streams.get(role) for role in plan.streams}
        latent, shapes = by_role, list(by_role.values())
    if not all(isinstance(shape, list) for shape in shapes):
        raise ValueError("Missing native latent shapes")
    devices: tuple[int, ...] = (0,)
    if plan.devices > 1:
        devices = offered_ranks(plan, steps, cfg, cast("list[list[int]]", shapes)).devices
    if plan.text is None:
        raise ValueError("Missing native conditioning description")
    # Each stream the sampler runs is described once, from the value itself. At CFG one
    # the sampler receives no negative stream, whatever is wired.
    roles = ("positive",) if cfg == 1 else ("positive", "negative")
    streams = {role: plan.text(text(role)) for role in roles}
    return native_pool.requests(
        plan.key,
        plan.weights,
        devices=devices,
        extra_ram=sum(stream.python_bytes for stream in streams.values()),
        schedule=(steps, sampler),
        checkpoint=plan.checkpoint,
        conditioning={
            "cfg": float(cfg),
            **{role: dict(stream.facts) for role, stream in streams.items()},
        },
        latent=latent,
    )


def consumers() -> Mapping[str, Shedder]:
    return {"native-pools": native_pool}
