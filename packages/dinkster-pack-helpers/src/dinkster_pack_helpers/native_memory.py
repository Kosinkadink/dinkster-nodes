"""Worker-local accounting for native storage, without owning model lifetimes."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol, cast

from dinkster_api.v1 import (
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

from .conditioning import single_text_conditioning


@dataclass(frozen=True)
class _NativePlan:
    devices: int
    persistent: int
    fixed: int
    projection: int
    scratch: int
    initial: dict[int, int]


_layout: ContextVar[_NativePlan | None] = ContextVar("native_layout", default=None)


@contextmanager
def _staging_plan(plan: _NativePlan) -> Generator[None, None, None]:
    token = _layout.set(plan)
    try:
        yield
    finally:
        _layout.reset(token)


def planned_device_count() -> int | None:
    """Number of devices in runner order reserved for this call, or None for direct calls."""
    plan = _layout.get()
    return plan.devices if plan is not None else None


def staging_budget() -> tuple[int | None, int | None]:
    grant = granted_bytes("ram", default=None)
    if grant is None:
        return None, None
    layout = _layout.get()
    if layout is None:
        raise MemoryError("Missing native host allocation plan")
    if grant >= layout.persistent + layout.projection:
        return grant - layout.persistent, None
    return layout.projection, grant - layout.fixed - layout.projection - layout.scratch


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


class _LegacyPool:
    """Physical accounting only for workers pinned to pre-registry runtimes."""

    def __init__(self) -> None:
        self._backends: list[weakref.ReferenceType[NativeBackend]] = []
        self._contexts: dict[int, tuple[str, type[NativeBackend]]] = {}
        self._shared: weakref.WeakValueDictionary[int, NativeBackend] = (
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
    def use_devices(
        self, ordinals: Sequence[int], peer: Callable[[str, int], int] | None
    ) -> Generator[None, None, None]:
        # A node can refill its entire budget between kernels. A competing
        # worker cannot take those pages until this node stops using its grant.
        devices = tuple(f"vram:cuda:{i}" for i in ordinals)
        with self._reclaim_lock, self._lock:
            self._active.update(devices)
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

    def model_label(self, model: Any) -> tuple[dict[str, int], Callable[[str], int]]:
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

        return sizes, park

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

    def reusable_bytes(self, ordinal: int) -> int:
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

    def trim(self, device: str, size: int) -> int:
        # Serialize reclaim in the executor, never on the event loop or under
        # the backend registry lock. Cancellation must not unlock an active call.
        with self._reclaim_lock:
            if self._active[device]:
                return 0
            pools = self._pools()
            initial = sum(pool.nbytes for pool in pools.values() if pool.device == device)
            credited = 0
            for (physical, _), pool in pools.items():
                if pool.device != device or pool.nbytes == 0 or pool.backend is None:
                    continue
                before = self.footprint(device)
                remaining = size - credited
                if physical == "ram":
                    reported = pool.backend.release_host_ram(remaining)
                else:
                    reported = pool.backend.reclaim_vram(remaining)
                # Concurrent allocation can reduce the observed drop; unrelated
                # release can increase it. Neither may inflate our reclaim credit.
                after = self.footprint(device)
                credited += min(max(0, reported), max(0, before - after))
                if credited >= size:
                    break
            self._refresh_mappings()
            return min(credited, max(0, initial - self.footprint(device)))


class NativePoolConsumer:
    """Count physical pools once, even when several backends share them.

    Native reclaim trims only idle storage. Referenced models remain
    under default_pool's invalidation and pin gates, including zero-cost ones.
    """

    def __init__(self) -> None:
        self._models: weakref.WeakValueDictionary[tuple[str, str | None], object] = (
            weakref.WeakValueDictionary()
        )
        self._lock = threading.Lock()
        self._registry: _LegacyPool | None = None

    @property
    def _pool(self) -> _LegacyPool:
        # Catalog imports must work without native dependencies. Bind once,
        # even when two packs first use the worker on different rank threads.
        with self._lock:
            if self._registry is None:
                try:
                    runtime = import_module("dinkster_runtime")
                except ModuleNotFoundError as exc:
                    if exc.name != "dinkster_runtime":
                        raise
                    runtime = None
                factory: Callable[[], _LegacyPool] = getattr(runtime, "native_pool", _LegacyPool)
                self._registry = factory()
            return self._registry

    def peer_reclaimer(self, ordinal: int) -> Callable[[int], int]:
        return self._pool.peer_reclaimer(ordinal)

    @contextmanager
    def use_devices(self, count: int) -> Generator[None, None, None]:
        with self._pool.use_devices(range(count), device_reclaimer()):
            yield

    def label_model(self, model: Any, name: str) -> None:
        sizes, park = self._pool.model_label(model)
        default_pool().label(model, name, pooled=sizes, park=park)

    def track(self, backend: NativeBackend, *, shared: bool = False) -> None:
        self._pool.track(backend, shared=shared)

    def unmeasured_process_devices(self) -> tuple[str, ...]:
        return self._pool.unmeasured_process_devices()

    def footprint_devices(self) -> tuple[str, ...]:
        return self._pool.footprint_devices()

    def device_uuids(self) -> dict[str, str]:
        return self._pool.device_uuids()

    def footprint(self, device: str) -> int:
        return self._pool.footprint(device)

    def track_model(self, key: str, model: object, *, checkpoint: str | None = None) -> None:
        with self._lock:
            self._models[key, checkpoint] = model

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

    def device_budget(self, ordinal: int) -> int | None:
        device = f"vram:cuda:{ordinal}"
        grant = granted_bytes(device, default=None)
        if grant is None:
            return None
        # Admission can trim idle pages. Snapshot after admission, before any
        # stage spends the grant, so later stages cannot count those bytes again.
        plan = _layout.get()
        if plan is None:
            held = self._pool.reusable_bytes(ordinal)
        else:
            if not 0 <= ordinal < plan.devices:
                raise MemoryError(f"Device outside the native allocation plan: {device}")
            if ordinal not in plan.initial:
                plan.initial[ordinal] = self._pool.reusable_bytes(ordinal)
            held = plan.initial[ordinal]
        limit = min(held + grant, import_module("dinkster_runtime").cuda_device_capacity(ordinal))
        if not limit:
            raise MemoryError(f"No native memory available on {device}")
        return limit

    def backends(self, count: int) -> tuple[tuple[Any, ...], bool]:
        """Apply this invocation's grants even when the model is already resident."""
        runtime = import_module("dinkster_runtime")
        staging, cache = staging_budget()

        def acquire(ordinal: int) -> Any:
            limit = self.device_budget(ordinal)

            def create() -> Any:
                budget = runtime.cuda_device_capacity(ordinal) if limit is None else limit
                backend = runtime.DinksterBackend(
                    budget_gib=budget / (1 << 30), device_ordinal=ordinal
                )
                backend.set_host_reclaimer(self.peer_reclaimer(ordinal))
                return backend

            backend = obtain_resident(
                json.dumps(["native_backend", os.getenv("DK_BACKEND"), ordinal]),
                create,
                ram_bytes=lambda _: 0,
            )
            if limit is not None:
                backend.resize_budget(limit)
                # Every rank stages blocks, but only the primary fills a partial cache.
                backend.set_host_staging(staging, 0 if ordinal and cache is not None else cache)
            self.track(backend, shared=True)
            return backend

        return tuple(acquire(i) for i in range(count)), cache is not None

    def requests(
        self,
        key: str,
        size: int,
        devices: int,
        extra_ram: int,
        schedule: tuple[int, str] | None,
        largest: int,
        blocks: int,
        scratch: int,
        repeated: bool,
        *,
        vision_key: str | None = None,
        checkpoint: str | None = None,
        factor_bytes: int = 0,
    ) -> tuple[ReservationRequest, ...]:
        model = self._pin_weights(key, checkpoint)
        working_set = size
        if model is not None and factor_bytes:
            sampler = import_module("dinkster_runtime").DinksterDiffusionSampler
            size -= min(factor_bytes, hold_for_invocation(sampler.hold_factors(model, devices)))
        elif model is None and checkpoint is not None:
            model = self._pin_sibling(key, checkpoint)
        encoder = self._pin_weights(vision_key) if vision_key is not None else None
        reclaimable = 0
        # Only this invocation's weights can refill RAM. Idle arenas on a
        # grant-managed backend park without restoring missing host copies.
        fixed = size - blocks
        temporary = 0
        rows = 0
        if schedule is not None:
            sampler = import_module("dinkster_runtime").DinksterDiffusionSampler
            ram, temporary, rows = hold_for_invocation(
                sampler.hold_schedule(model, *schedule, size, extra_ram)
            )
            fixed += rows
        else:
            fixed += extra_ram
            held = 0
            if encoder is not None or model is not None:
                runtime = import_module("dinkster_runtime")
                models = tuple(m for m in (model, encoder) if m is not None)
                weights = hold_for_invocation(ExitStack())
                held = weights.enter_context(
                    runtime.hold_host_weights(models, vision=True)
                    if encoder is not None
                    else runtime.hold_host_weights(models)
                )
                # A partial cache must be able to yield space for missing blocks.
                # Keep its eviction preference, but never credit unpinned bytes.
                if repeated and size - held > fixed + devices * scratch:
                    weights.close()
                    reclaimable, held = held, 0
            ram = max(0, size - held) + extra_ram
        projection = largest if temporary else 0
        persistent = ram - temporary
        # Ranks share retained blocks but each can stage a different missing block.
        required = min(persistent, fixed + devices * scratch) + projection
        plan = _NativePlan(devices, persistent, fixed, projection, devices * scratch, {})
        hold_for_invocation(_staging_plan(plan))
        # Prefer repeated denoising passes over retaining an idle encoder.
        # A single text pass can stream without displacing the denoiser.
        reusable = max(0, working_set + rows - persistent) + reclaimable if repeated else None
        requests = [ReservationRequest("ram", ram, minimum_bytes=required, reusable_bytes=reusable)]
        capacity = import_module("dinkster_runtime").cuda_device_capacity
        for ordinal in range(devices):
            device = f"vram:cuda:{ordinal}"
            held = self._pool.reusable_bytes(ordinal)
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

    async def shed(self, pressure: PressureSignal) -> int:
        # Item-targeted requests belong to the resident pool's reference gates.
        if pressure.items is not None or pressure.bytes_needed <= 0:
            return 0
        return await asyncio.to_thread(self._pool.trim, pressure.device, pressure.bytes_needed)


native_pool = NativePoolConsumer()


def plan_reservations(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    name = {
        "dinkster.conditioning.clip_text_encode": "clip",
        "dinkster.sampling.k_sampler": "model",
        "dinkster.sampling.k_sampler_advanced": "model",
    }.get(invocation.node_type)
    if name is None or name not in invocation.inputs:
        return ()
    plan = invocation.inputs[name].meta.get("reservationPlan")
    if plan is None:
        return ()
    if not isinstance(plan, (list, tuple)) or len(cast(Sequence[object], plan)) not in (8, 11):
        raise ValueError("Invalid native memory plan")
    key, size, devices, extra, detail, largest, blocks, scratch, *factors = cast(
        Sequence[object], plan
    )
    per_rank, control_bytes, checkpoint = factors if factors else (0, 0, None)
    if (
        not isinstance(key, str)
        or (checkpoint is not None and not isinstance(checkpoint, str))
        or type(per_rank) is not int
        or per_rank < 0
        or type(control_bytes) is not int
        or control_bytes < 0
        or (name == "clip" and factors)
        or type(size) is not int
        or size <= 0
        or type(devices) is not int
        or devices < 1
        or (name == "clip" and devices != 1)
        or type(extra) is not int
        or extra < 0
        or type(largest) is not int
        or not 0 <= largest <= extra
        or type(blocks) is not int
        or type(scratch) is not int
        or not 0 < scratch <= blocks <= size
        or (name == "model" and bool(extra) != bool(largest))
    ):
        raise ValueError("Invalid native memory plan")
    schedule = None
    if name == "clip":
        if not isinstance(detail, str):
            raise ValueError("Missing native tokenizer key")
        if default_pool().pin_for_invocation(detail):
            extra = 0
    else:
        cfg = invocation.inputs["cfg"].resolve() if "negative" in invocation.inputs else 1.0
        steps = invocation.inputs["steps"].resolve()
        if (
            not isinstance(cfg, (float, int))
            or type(steps) is not int
            or not isinstance(detail, dict)
        ):
            raise ValueError("Invalid native sampling plan")
        if devices > 1:
            shapes = invocation.inputs["latent_image"].meta.get("stream_shapes")
            if not isinstance(shapes, Mapping) or not shapes:
                raise ValueError("Missing native latent stream shapes")
            runtime = import_module("dinkster_runtime")
            # Older model packs supply only the window specification.
            options = cast(dict[str, object], detail)
            if "windows" not in options:
                options = {"windows": options}
            devices = runtime.DinksterDiffusionSampler.sampling_ranks(
                devices, steps, cfg, **options, **shapes
            )
        size += devices * (per_rank + control_bytes)
        if extra:
            sampler = invocation.inputs["sampler_name"].resolve()
            if not isinstance(sampler, str):
                raise ValueError("Invalid native sampling schedule")
            schedule = (steps, sampler)
        # The native sampler copies each active text stream into the host pool.
        for stream in ("positive",) if cfg == 1 else ("positive", "negative"):
            source = invocation.inputs[stream]
            nbytes = source.meta.get("storage_bytes")
            if nbytes is None:
                # Resident Torch conditioning has no serialized size. The sampler
                # imports its text as float32 regardless of the encoder dtype.
                text, _ = single_text_conditioning(source.resolve())
                nbytes = text.numel() * 4
            if type(nbytes) is not int or nbytes <= 0:
                raise ValueError("Missing native conditioning size")
            size += nbytes
    return native_pool.requests(
        key,
        size,
        devices,
        extra,
        schedule,
        largest,
        blocks,
        scratch,
        name == "model",
        checkpoint=checkpoint,
        factor_bytes=devices * per_rank,
    )


def consumers() -> Mapping[str, Shedder]:
    return {"native-pools": native_pool}
