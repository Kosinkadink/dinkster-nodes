"""Worker-local accounting for native storage, without owning model lifetimes."""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, cast

from dinkster_api.v1 import (
    InvocationView,
    PressureSignal,
    ReservationRequest,
    Shedder,
    default_pool,
    granted_bytes,
    hold_for_invocation,
)

DEVICE_BUDGET_GIB = 24
_PREFERRED = DEVICE_BUDGET_GIB << 30
# Lowest grant verified for full and windowed MiniMax 720p sampling.
_MINIMUM = 12 << 30


class NativeBackend(Protocol):
    device_ordinal: int

    def pool_residency(self) -> dict[str, int | str]: ...

    def reclaim_vram(self, nbytes: int) -> int: ...

    def release_host_ram(self, nbytes: int) -> int: ...


@dataclass(frozen=True)
class _Pool:
    revision: int
    nbytes: int
    device: str
    backend: NativeBackend


class NativePoolConsumer:
    """Count physical pools once, even when several backends share them.

    Native reclaim trims only idle storage. Referenced models remain
    under default_pool's invalidation and pin gates, including zero-cost ones.
    """

    def __init__(self) -> None:
        self._backends: list[weakref.ReferenceType[NativeBackend]] = []
        self._shared: weakref.WeakValueDictionary[int, NativeBackend] = (
            weakref.WeakValueDictionary()
        )
        self._models: weakref.WeakValueDictionary[str, object] = weakref.WeakValueDictionary()
        self._lock = threading.Lock()
        self._reclaim_lock = threading.Lock()

    def track(self, backend: NativeBackend, *, shared: bool = False) -> None:
        with self._lock:
            if shared:
                self._shared[backend.device_ordinal] = backend
            if not any(reference() is backend for reference in self._backends):
                self._backends.append(weakref.ref(backend))

    def track_model(self, key: str, model: object) -> None:
        with self._lock:
            self._models[key] = model

    def device_budget(self, ordinal: int) -> int | None:
        device = f"vram:cuda:{ordinal}"
        grant = granted_bytes(device, default=None)
        if grant is None:
            return None
        # Admission can trim idle pages after the planner took its snapshot.
        with self._lock:
            backend = self._shared.get(ordinal)
            if any(
                (b := ref()) is not None and b.device_ordinal == ordinal and b is not backend
                for ref in self._backends
            ):
                backend = None
        held = int(backend.pool_residency()["device_bytes"]) if backend else 0
        limit = min(_PREFERRED, held + grant)
        if limit < _MINIMUM:
            raise MemoryError(f"Insufficient native memory after admission on {device}")
        return limit

    def requests(
        self, key: str, size: int, devices: int, extra_ram: int, schedule: tuple[int, str] | None
    ) -> tuple[ReservationRequest, ...]:
        pinned = default_pool().pin_for_invocation(key)
        with self._lock:
            shared = dict(self._shared)
            model = self._models.get(key) if pinned else None
            others = {
                b.device_ordinal
                for ref in self._backends
                if (b := ref()) is not None and shared.get(b.device_ordinal) is not b
            }
        # Only this invocation's weights can refill RAM. Idle arenas on a
        # grant-managed backend park without restoring missing host copies.
        if schedule is not None:
            sampler = import_module("dinkster_runtime").DinksterDiffusionSampler
            ram = hold_for_invocation(sampler.hold_schedule(model, *schedule, size, extra_ram))
        elif model is not None:
            runtime = import_module("dinkster_runtime")
            held = hold_for_invocation(runtime.hold_host_weights((model,)))
            ram = max(0, size - held) + extra_ram
        else:
            ram = size + extra_ram
        requests = [ReservationRequest("ram", ram)]
        for ordinal in range(devices):
            device = f"vram:cuda:{ordinal}"
            held = self.footprint(device) if ordinal in shared and ordinal not in others else 0
            requests.append(
                ReservationRequest(
                    device, max(0, _PREFERRED - held), minimum_bytes=max(0, _MINIMUM - held)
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
        for reference in references:
            backend = reference()
            if backend is None or getattr(backend, "_handle", None) is None:
                continue
            snapshot = backend.pool_residency()
            revision = int(snapshot["revision"])
            physical = str(snapshot["device_uuid"])
            for key, device, nbytes in (
                (("ram", int(snapshot["host_pool"])), "ram", int(snapshot["host_bytes"])),
                (
                    (physical, int(snapshot["device_pool"])),
                    "ram" if physical == "cpu" else f"vram:cuda:{backend.device_ordinal}",
                    int(snapshot["device_bytes"]),
                ),
            ):
                if key not in pools or revision > pools[key].revision:
                    pools[key] = _Pool(revision, nbytes, device, backend)
        return pools

    def footprint_devices(self) -> tuple[str, ...]:
        return tuple(sorted({pool.device for pool in self._pools().values()}))

    def device_uuids(self) -> dict[str, str]:
        """Physical identities for mapping worker-local CUDA lanes on the host."""
        return {
            pool.device: uuid for (uuid, _), pool in self._pools().items() if pool.device != "ram"
        }

    def footprint(self, device: str) -> int:
        return sum(pool.nbytes for pool in self._pools().values() if pool.device == device)

    async def shed(self, pressure: PressureSignal) -> int:
        # Item-targeted requests belong to the resident pool's reference gates.
        if pressure.items is not None or pressure.bytes_needed <= 0:
            return 0
        return await asyncio.to_thread(self._shed, pressure)

    def _shed(self, pressure: PressureSignal) -> int:
        # Serialize reclaim in the executor, never on the event loop or under
        # the backend registry lock. Cancellation must not unlock an active call.
        with self._reclaim_lock:
            pools = self._pools()
            initial = sum(pool.nbytes for pool in pools.values() if pool.device == pressure.device)
            credited = 0
            for (physical, _), pool in pools.items():
                if pool.device != pressure.device or pool.nbytes == 0:
                    continue
                before = self.footprint(pressure.device)
                remaining = pressure.bytes_needed - credited
                if physical == "ram":
                    reported = pool.backend.release_host_ram(remaining)
                else:
                    reported = pool.backend.reclaim_vram(remaining)
                # Concurrent allocation can reduce the observed drop; unrelated
                # release can increase it. Neither may inflate our reclaim credit.
                after = self.footprint(pressure.device)
                credited += min(max(0, reported), max(0, before - after))
                if credited >= pressure.bytes_needed:
                    break
            return min(credited, max(0, initial - self.footprint(pressure.device)))


native_pool = NativePoolConsumer()


def sampling_devices(devices: int, *, windowed: bool, cfg: float) -> int:
    # Auto splits windows or guidance. A full clip without guidance runs on rank zero.
    return 1 if not windowed and cfg == 1 else devices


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
    if not isinstance(plan, (list, tuple)) or len(cast(Sequence[object], plan)) != 5:
        raise ValueError("Invalid native memory plan")
    key, size, devices, extra, detail = cast(Sequence[object], plan)
    if (
        not isinstance(key, str)
        or type(size) is not int
        or size <= 0
        or type(devices) is not int
        or devices not in (1, 2)
        or type(extra) is not int
        or extra < 0
    ):
        raise ValueError("Invalid native memory plan")
    if name == "clip":
        if not isinstance(detail, str):
            raise ValueError("Missing native tokenizer key")
        if default_pool().pin_for_invocation(detail):
            extra = 0
    else:
        cfg = invocation.inputs["cfg"].resolve()
        if not isinstance(cfg, (float, int)) or not isinstance(detail, bool):
            raise ValueError("Invalid native sampling plan")
        devices = sampling_devices(devices, windowed=detail, cfg=cfg)
        # The native sampler copies each active text stream into the host pool.
        for stream in ("positive",) if cfg == 1 else ("positive", "negative"):
            nbytes = invocation.inputs[stream].meta.get("storage_bytes")
            if type(nbytes) is not int or nbytes <= 0:
                raise ValueError("Missing native conditioning size")
            size += nbytes
    schedule = None
    if name == "model" and extra:
        steps = invocation.inputs["steps"].resolve()
        sampler = invocation.inputs["sampler_name"].resolve()
        if type(steps) is not int or not isinstance(sampler, str):
            raise ValueError("Invalid native sampling schedule")
        schedule = (steps, sampler)
    return native_pool.requests(key, size, devices, extra, schedule)


def consumers() -> Mapping[str, Shedder]:
    return {"native-pools": native_pool}
