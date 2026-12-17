"""Worker-local accounting for native storage, without owning model lifetimes."""

from __future__ import annotations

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
        self._lock = threading.RLock()

    def track(self, backend: NativeBackend) -> None:
        with self._lock:
            if not any(reference() is backend for reference in self._backends):
                self._backends.append(weakref.ref(backend))

    def _pools(self) -> dict[tuple[str, int], _Pool]:
        # Keep the newest revision independently for each physical pool. The
        # host pool is shared across device ordinals; device pools use UUIDs,
        # while their reported residency classes stay worker-local.
        pools: dict[tuple[str, int], _Pool] = {}
        live: list[weakref.ReferenceType[NativeBackend]] = []
        for reference in self._backends:
            backend = reference()
            if backend is None or getattr(backend, "_handle", None) is None:
                continue
            live.append(reference)
            snapshot = backend.pool_residency()
            revision = int(snapshot["revision"])
            for key, device, nbytes in (
                (("ram", int(snapshot["host_pool"])), "ram", int(snapshot["host_bytes"])),
                (
                    (str(snapshot["device_uuid"]), int(snapshot["device_pool"])),
                    f"vram:cuda:{backend.device_ordinal}",
                    int(snapshot["device_bytes"]),
                ),
            ):
                if key not in pools or revision > pools[key].revision:
                    pools[key] = _Pool(revision, nbytes, device, backend)
        self._backends = live
        return pools

    def footprint_devices(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted({pool.device for pool in self._pools().values()}))

    def device_uuids(self) -> dict[str, str]:
        """Physical identities for mapping worker-local CUDA lanes on the host."""
        with self._lock:
            return {pool.device: uuid for (uuid, _), pool in self._pools().items() if uuid != "ram"}

    def footprint(self, device: str) -> int:
        with self._lock:
            return sum(pool.nbytes for pool in self._pools().values() if pool.device == device)

    async def shed(self, pressure: PressureSignal) -> int:
        # Item-targeted requests belong to the resident pool's reference gates.
        if pressure.items is not None or pressure.bytes_needed <= 0:
            return 0
        with self._lock:
            pools = self._pools()
            before = sum(pool.nbytes for pool in pools.values() if pool.device == pressure.device)
            remaining = pressure.bytes_needed
            for pool in pools.values():
                if pool.device != pressure.device or pool.nbytes == 0:
                    continue
                if pressure.device == "ram":
                    pool.backend.release_host_ram(remaining)
                else:
                    pool.backend.reclaim_vram(remaining)
                # Native return values describe allocator actions, not necessarily
                # the net change under concurrent allocation. Observe the pools.
                after = self.footprint(pressure.device)
                remaining = pressure.bytes_needed - max(0, before - after)
                if remaining <= 0:
                    break
            return max(0, before - self.footprint(pressure.device))


native_pool = NativePoolConsumer()


def consumers() -> Mapping[str, Shedder]:
    return {"native-pools": native_pool}
