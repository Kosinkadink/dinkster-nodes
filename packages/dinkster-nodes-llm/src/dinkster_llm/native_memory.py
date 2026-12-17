"""Worker-local accounting for native storage, without owning model lifetimes."""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from dinkster_api.v1 import PressureSignal, Shedder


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
    """Count physical pools once, even when several decoder backends share them.

    Native reclaim trims only idle storage. Referenced decoder objects remain
    under default_pool's invalidation and pin gates, including zero-cost ones.
    """

    def __init__(self) -> None:
        self._backends: list[weakref.ReferenceType[NativeBackend]] = []
        self._lock = threading.Lock()
        self._reclaim_lock = threading.Lock()

    def track(self, backend: NativeBackend) -> None:
        with self._lock:
            if not any(reference() is backend for reference in self._backends):
                self._backends.append(weakref.ref(backend))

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
            uuid = str(snapshot["device_uuid"])
            for key, device, nbytes in (
                (("ram", int(snapshot["host_pool"])), "ram", int(snapshot["host_bytes"])),
                (
                    (uuid, int(snapshot["device_pool"])),
                    "ram" if uuid == "cpu" else f"vram:cuda:{backend.device_ordinal}",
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
            for (kind, _), pool in pools.items():
                if pool.device != pressure.device or pool.nbytes == 0:
                    continue
                before = self.footprint(pressure.device)
                remaining = pressure.bytes_needed - credited
                if kind == "ram":
                    reported = pool.backend.release_host_ram(remaining)
                else:
                    # CPU workspace uses the device allocator too.
                    reported = pool.backend.reclaim_vram(remaining)
                # Concurrent allocation can reduce the observed drop; unrelated
                # release can increase it. Neither may inflate our reclaim credit.
                after = self.footprint(pressure.device)
                credited += min(max(0, reported), max(0, before - after))
                if credited >= pressure.bytes_needed:
                    break
            return min(credited, max(0, initial - self.footprint(pressure.device)))


native_pool = NativePoolConsumer()


def consumers() -> Mapping[str, Shedder]:
    return {"native-pools": native_pool}
