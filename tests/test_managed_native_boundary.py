"""Every native allocation a pack makes is planned first, whichever file asks for it.

The runtime owns memory decisions. A pack names the weights a call runs, the worker
grants the call its devices and host bytes, and only then does the pack open a backend
and build an engine on it. These tests hold the Python side of that boundary:

- a census of every pack source file, so a file added later is covered without being
  listed anywhere;
- the behaviour of the shared pool's door, ``native_pool.backends``, for calls that
  were planned, never planned, or whose plan has ended.

``_managed_backends`` and ``_plan`` are the only places that name the managed entry.
They change when that entry is renamed; the assertions do not.
"""

from __future__ import annotations

import ast
import contextvars
import re
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from dinkster_api.v1 import InvocationView
from dinkster_memory import resident
from dinkster_memory.reservations import plan_for_invocation
from dinkster_pack_helpers import native_memory

PACKAGES = Path(__file__).resolve().parents[1] / "packages"

# The one module that may open a native backend.
SHARED_POOL_MODULE = "dinkster-pack-helpers/src/dinkster_pack_helpers/native_memory.py"

# Packs that run managed today. The census must find their engine modules conforming,
# or it is not reading what it claims to.
MANAGED_ENGINE_MODULES = (
    "dinkster-nodes-minimax/src/dinkster_minimax/native.py",
    "dinkster-nodes-flux/src/dinkster_flux/native.py",
)

_ENGINE_CLASS = re.compile(r"^Dinkster[A-Z]\w*$")
_BACKEND_CLASS = "DinksterBackend"


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


class _Module:
    """What one source file does with the native runtime."""

    def __init__(self, path: Path, root: Path) -> None:
        self.path = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text("utf-8"), filename=str(path))
        # A class named only to reach a static helper, as in
        # ``runtime.DinksterDiffusionSampler.sampling_ranks(...)``, builds nothing.
        static = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.backends_opened: list[int] = []
        self.engines_built: list[tuple[int, str]] = []
        self.asks_shared_pool = False
        for node in ast.walk(tree):
            name = _name(node)
            if isinstance(node, ast.Call):
                called = node.func
                if _name(called) == _BACKEND_CLASS:
                    self.backends_opened.append(node.lineno)
                if (
                    isinstance(called, ast.Attribute)
                    and called.attr == "backends"
                    and _name(called.value) == "native_pool"
                ):
                    self.asks_shared_pool = True
            if (
                isinstance(node, ast.Attribute | ast.Name)
                and name is not None
                and name != _BACKEND_CLASS
                and _ENGINE_CLASS.match(name)
                and id(node) not in static
            ):
                self.engines_built.append((node.lineno, name))


def _census(root: Path) -> list[_Module]:
    return [_Module(path, root) for path in sorted(root.glob("*/src/**/*.py"))]


def _backends_opened_outside_the_shared_pool(modules: list[_Module]) -> list[str]:
    return [
        f"{module.path}:{line}: opens a native backend itself"
        for module in modules
        if module.path != SHARED_POOL_MODULE
        for line in module.backends_opened
    ]


def _engines_built_without_the_shared_pool(modules: list[_Module]) -> list[str]:
    return [
        f"{module.path}:{line}: builds {engine} in a module that never asks native_pool.backends"
        for module in modules
        if module.path != SHARED_POOL_MODULE and not module.asks_shared_pool
        for line, engine in module.engines_built
    ]


def test_the_census_reads_the_packs_that_run_managed_today() -> None:
    modules = {module.path: module for module in _census(PACKAGES)}
    assert len(modules) > 100
    for path in MANAGED_ENGINE_MODULES:
        module = modules[path]
        assert module.engines_built, path
        assert module.asks_shared_pool, path
        assert not module.backends_opened, path
    assert modules[SHARED_POOL_MODULE].backends_opened


def test_only_the_shared_pool_opens_a_native_backend() -> None:
    findings = _backends_opened_outside_the_shared_pool(_census(PACKAGES))
    assert not findings, "\n".join(findings)


def test_every_module_that_builds_a_native_engine_asks_the_shared_pool_for_its_backends() -> None:
    findings = _engines_built_without_the_shared_pool(_census(PACKAGES))
    assert not findings, "\n".join(findings)


def test_a_new_pack_file_is_judged_like_any_other(tmp_path: Path) -> None:
    def write(path: str, source: str) -> None:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, "utf-8")

    write(
        "dinkster-nodes-new/src/dinkster_new/planned.py",
        "from dinkster_pack_helpers.native_memory import native_pool\n"
        "def load(runtime, path):\n"
        "    (backend,), _ = native_pool.backends(1)\n"
        "    ranks = runtime.DinksterNewSampler.sampling_ranks(1)\n"
        "    return runtime.DinksterNewSampler(backend, path)\n",
    )
    write(
        "dinkster-nodes-new/src/dinkster_new/direct.py",
        "def load(runtime, path):\n"
        "    factory = runtime.DinksterNewSampler\n"
        "    return factory(runtime.DinksterBackend(), path)\n",
    )
    write(
        "dinkster-nodes-new/src/dinkster_new/helper.py",
        "def ranks(runtime):\n    return runtime.DinksterNewSampler.sampling_ranks(1)\n",
    )
    modules = _census(tmp_path)
    assert _backends_opened_outside_the_shared_pool(modules) == [
        "dinkster-nodes-new/src/dinkster_new/direct.py:3: opens a native backend itself"
    ]
    assert _engines_built_without_the_shared_pool(modules) == [
        "dinkster-nodes-new/src/dinkster_new/direct.py:2: builds DinksterNewSampler"
        " in a module that never asks native_pool.backends"
    ]


CAPACITY = 16 << 30
GRANT = 6 << 30


class _Backend:
    """A native backend that remembers the budget it was given."""

    _handle = object()
    allocated_vmm_bytes = 0

    def __init__(self, budget_gib: float, device_ordinal: int) -> None:
        self.device_ordinal = device_ordinal
        self.limit = round(budget_gib * (1 << 30))

    def resize_budget(self, limit: int) -> None:
        self.limit = limit

    def set_host_reclaimer(self, reclaimer: object) -> None:
        pass

    def pool_residency(self) -> dict[str, int | str]:
        return {"device_uuid": f"device-{self.device_ordinal}"}

    @staticmethod
    def idle_context_bytes(ordinal: int) -> int:
        return 0


class _World:
    """A worker with a stand-in runtime: what was admitted, opened and granted."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.admitted: list[dict[str, Any]] = []
        self.opened: list[_Backend] = []
        self.grants: dict[str, int] = {}
        self.pool = native_memory.NativePoolConsumer()
        residents: dict[str, object] = {}

        @contextmanager
        def admit_host(weights: object, **call: Any) -> Iterator[SimpleNamespace]:
            self.admitted.append({"weights": weights, **call})
            yield SimpleNamespace(required=50, persistent=300, loaded=lambda model: None)

        def open_backend(budget_gib: float, device_ordinal: int) -> _Backend:
            backend = _Backend(budget_gib, device_ordinal)
            self.opened.append(backend)
            return backend

        runtime = SimpleNamespace(
            admit_host=admit_host,
            cuda_device_capacity=lambda ordinal: CAPACITY,
            DinksterBackend=open_backend,
            DinksterDiffusionSampler=SimpleNamespace(
                sampling_ranks=lambda devices, steps, cfg, **options: devices
            ),
        )

        def obtain_resident(key: str, load: Any, *, ram_bytes: object) -> object:
            if key not in residents:
                residents[key] = load()
            return residents[key]

        pins = resident.ResidentPool()
        monkeypatch.setattr(native_memory, "import_module", lambda name: runtime)
        monkeypatch.setattr(native_memory, "native_pool", self.pool)
        monkeypatch.setattr(native_memory, "default_pool", lambda: pins)
        monkeypatch.setattr(native_memory, "obtain_resident", obtain_resident)
        monkeypatch.setattr(
            native_memory,
            "granted_bytes",
            lambda device, default=0: self.grants.get(device, default),
        )

    def grant(self, requests: tuple[Any, ...]) -> None:
        """The worker grants what the call asked for, and nothing to a call that asked
        for nothing."""
        self.grants = {
            request.residency: GRANT if request.residency.startswith("vram:") else request.nbytes
            for request in requests
        }

    def end_grant(self) -> None:
        self.grants = {}


def _native_model() -> SimpleNamespace:
    weights = ({"kind": "minimax_h3.diffusion", "path": Path("h3.safetensors")},)
    return SimpleNamespace(
        _dinkster_reservation_plan="native",
        native_host_plan=lambda: native_memory.HostPlan("sampler", weights),
    )


def _sampling(node_type: str, *, plan_metadata: bool = True) -> InvocationView:
    model = _native_model()
    meta = {"reservationPlan": model._dinkster_reservation_plan} if plan_metadata else {}
    invocation = SimpleNamespace(
        node_type=node_type,
        inputs={
            "model": SimpleNamespace(meta=meta, resolve=lambda: model),
            "cfg": SimpleNamespace(resolve=lambda: 1.0),
            "steps": SimpleNamespace(resolve=lambda: 4),
            "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
            "latent_image": SimpleNamespace(meta={"stream_shapes": {"video": [], "audio": []}}),
            "positive": SimpleNamespace(meta={"storage_bytes": 20}),
        },
    )
    assert isinstance(invocation, InvocationView)
    return invocation


def _plan(invocation: InvocationView, holds: ExitStack) -> tuple[Any, ...]:
    """Plans a call the way the worker does before it runs the node."""
    return plan_for_invocation(native_memory.plan_reservations, invocation, holds)


def _managed_backends(world: _World, count: int) -> tuple[tuple[_Backend, ...], bool]:
    """Asks the shared pool for the backends of the running call."""
    return world.pool.backends(count)


# What the door raises when it refuses. A stand-in that lacks an attribute raises
# something else, and must not count as a refusal.
REFUSAL = (MemoryError, RuntimeError)


def test_a_planned_call_opens_backends_within_its_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(monkeypatch)
    with ExitStack() as holds:
        requests = _plan(_sampling("dinkster.sampling.k_sampler"), holds)
        assert [request.residency for request in requests] == ["ram", "vram:cuda:0"]
        assert len(world.admitted) == 1
        world.grant(requests)
        (backend,), managed = _managed_backends(world, 1)
        assert managed
        assert backend.limit == GRANT
        assert world.opened == [backend]
        # The same call asks again for its encoder: one backend, one grant.
        assert _managed_backends(world, 1) == ((backend,), True)
        assert world.opened == [backend]


def test_a_backend_is_refused_to_a_call_that_was_never_planned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    with pytest.raises(REFUSAL):
        _managed_backends(world, 1)
    assert world.opened == [], "a backend was opened at full device capacity with no plan"


@pytest.mark.parametrize(
    ("node_type", "plan_metadata"),
    [
        # A node the common planner does not list, carrying a native model.
        ("dinkster.newpack.new_sampler", True),
        # A listed node whose native model arrives without its plan metadata.
        ("dinkster.sampling.k_sampler", False),
    ],
)
def test_a_native_model_the_planner_passes_over_cannot_open_a_backend(
    monkeypatch: pytest.MonkeyPatch, node_type: str, plan_metadata: bool
) -> None:
    world = _World(monkeypatch)
    with ExitStack() as holds:
        requests = _plan(_sampling(node_type, plan_metadata=plan_metadata), holds)
        world.grant(requests)
        if requests:
            # The planner planned it after all: then it runs within its grant.
            (backend,), managed = _managed_backends(world, 1)
            assert managed and backend.limit == GRANT
            assert len(world.admitted) == 1
        else:
            with pytest.raises(REFUSAL):
                _managed_backends(world, 1)
            assert world.opened == [], "an unplanned native model got a full-capacity backend"


def test_a_backend_is_refused_once_the_grant_it_was_sized_by_has_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    with ExitStack() as holds:
        requests = _plan(_sampling("dinkster.sampling.k_sampler"), holds)
        world.grant(requests)
        (backend,), _ = _managed_backends(world, 1)
        assert backend.limit == GRANT
    world.end_grant()
    with pytest.raises(REFUSAL):
        _managed_backends(world, 1)
    assert backend.limit == GRANT, "the ended call's backend was resized with no grant"
    assert world.opened == [backend]


@pytest.mark.parametrize("planned_before", [True, False])
def test_a_backend_is_refused_to_a_caller_with_no_plan_while_another_calls_grant_is_live(
    monkeypatch: pytest.MonkeyPatch, planned_before: bool
) -> None:
    """That some call holds a grant on the device says nothing of who is asking."""
    world = _World(monkeypatch)
    other = contextvars.copy_context()

    def run_to_its_end() -> None:
        with ExitStack() as holds:
            world.grant(_plan(_sampling("dinkster.sampling.k_sampler"), holds))
            _managed_backends(world, 1)

    if planned_before:
        # The other caller's own call was planned, ran and ended.
        other.run(run_to_its_end)
        world.end_grant()
    with ExitStack() as holds:
        requests = _plan(_sampling("dinkster.sampling.k_sampler"), holds)
        world.grant(requests)
        (backend,), managed = _managed_backends(world, 1)
        assert managed and backend.limit == GRANT
        backend.limit = GRANT - 1
        # The other caller asks while this call's grant is live.
        with pytest.raises(REFUSAL):
            other.run(_managed_backends, world, 1)
        assert backend.limit == GRANT - 1, "the live call's backend was resized for another caller"
        # The live call is not disturbed.
        assert _managed_backends(world, 1) == ((backend,), True)
    assert world.opened == [backend]


def test_the_runtime_is_not_handed_a_byte_count_worked_out_in_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    with ExitStack() as holds:
        _plan(_sampling("dinkster.sampling.k_sampler"), holds)
    (call,) = world.admitted
    assert call["weights"] == [{"kind": "minimax_h3.diffusion", "path": Path("h3.safetensors")}]
    assert call["schedule"] == (4, "euler")
    assert not call.get("extra"), (
        f"the planner added {call['extra']} bytes of its own to the runtime's admission"
    )
