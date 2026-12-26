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
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from dinkster_api.v1 import InvocationView, LocalAssetRef
from dinkster_memory import resident
from dinkster_memory.reservations import granted_bytes, invocation_grants, plan_for_invocation
from dinkster_pack_helpers import native_memory, native_ranks

PACKAGES = Path(__file__).resolve().parents[1] / "packages"

# The one module that may open a native backend.
SHARED_POOL_MODULE = "dinkster-pack-helpers/src/dinkster_pack_helpers/native_memory.py"

# Packs that run managed today. The census must find their engine modules conforming,
# or it is not reading what it claims to.
MANAGED_ENGINE_MODULES = (
    "dinkster-nodes-minimax/src/dinkster_minimax/native.py",
    "dinkster-nodes-flux/src/dinkster_flux/native.py",
    "dinkster-nodes-qwen/src/dinkster_qwen/native.py",
    "dinkster-nodes-wan/src/dinkster_wan/native.py",
    "dinkster-pack-helpers/src/dinkster_pack_helpers/native_stages.py",
)

# Modules that load a native model outside managed execution and are not ported to it.
# They are not asked to go through the shared pool. They are held to something else: a
# call the worker manages must not get a backend from them (see the loaders below).
UNPORTED_ENGINE_MODULES = ("dinkster-nodes-llm/src/dinkster_llm/qwen3.py",)

_ENGINE_CLASS = re.compile(r"^Dinkster[A-Z]\w*$")
_BACKEND_CLASS = "DinksterBackend"


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _asks_pool(node: ast.AST) -> bool:
    """Whether `node` is a call of ``native_pool.backends``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "backends"
        and _name(node.func.value) == "native_pool"
    )


class _Module:
    """What one source file does with the native runtime."""

    def __init__(self, path: Path, root: Path) -> None:
        self.path = path.relative_to(root).as_posix()
        # The name the file is imported by: the part of its path below ``src``.
        below_src = self.path.split("/src/", 1)[1].removesuffix(".py").removesuffix("/__init__")
        self.dotted = below_src.replace("/", ".")
        tree = ast.parse(path.read_text("utf-8"), filename=str(path))
        # A class named only to reach a static helper, as in
        # ``runtime.DinksterDiffusionSampler.sampling_ranks(...)``, builds nothing.
        static = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.backends_opened: list[int] = []
        self.engines_built: list[tuple[int, str]] = []
        self.asks_shared_pool = False
        # Functions of this module that ask the shared pool for backends themselves,
        # the names this module imports from other modules, and the plain names it calls.
        self.functions_that_ask = {
            function.name
            for function in tree.body
            if isinstance(function, ast.FunctionDef) and any(map(_asks_pool, ast.walk(function)))
        }
        self.imported: dict[str, tuple[str, str]] = {}
        self.called: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for alias in node.names:
                    self.imported[alias.asname or alias.name] = (node.module, alias.name)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.called.add(node.func.id)
        for node in ast.walk(tree):
            name = _name(node)
            if isinstance(node, ast.Call):
                called = node.func
                if _name(called) == _BACKEND_CLASS:
                    self.backends_opened.append(node.lineno)
                if _asks_pool(node):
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
    """Every source file under `root`. A module asks the shared pool when it calls
    ``native_pool.backends`` or calls a function it imports from a module under `root`
    that calls it: a function of the same name from anywhere else does not count, and
    neither does an import that is never called."""
    modules = [_Module(path, root) for path in sorted(root.glob("*/src/**/*.py"))]
    asking = {module.dotted: module.functions_that_ask for module in modules}
    for module in modules:
        module.asks_shared_pool = module.asks_shared_pool or any(
            local in module.called and name in asking.get(source, ())
            for local, (source, name) in module.imported.items()
        )
    return modules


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


def _outside_the_shared_pool() -> dict[str, list[str]]:
    """Findings of both source rules, by the module they are in."""
    modules = _census(PACKAGES)
    by_module: dict[str, list[str]] = {}
    for finding in [
        *_backends_opened_outside_the_shared_pool(modules),
        *_engines_built_without_the_shared_pool(modules),
    ]:
        by_module.setdefault(finding.split(":", 1)[0], []).append(finding)
    return by_module


def test_only_the_shared_pool_and_modules_named_unported_open_a_native_backend() -> None:
    findings = {
        module: found
        for module, found in _outside_the_shared_pool().items()
        if module not in UNPORTED_ENGINE_MODULES
    }
    assert not findings, "\n".join(line for found in findings.values() for line in found)


def test_a_module_is_named_unported_only_while_it_loads_outside_the_shared_pool() -> None:
    assert sorted(_outside_the_shared_pool()) == sorted(UNPORTED_ENGINE_MODULES)
    # Each has a loader below that a managed call is refused through.
    assert sorted(UNPORTED_LOADERS) == sorted(UNPORTED_ENGINE_MODULES)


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
    # A helper every pack shares, which asks the pool for the backend it hands a load,
    # and a function of the same name in a pack of its own, which asks no one.
    write(
        "dinkster-pack-helpers/src/dinkster_pack_helpers/native_stages.py",
        "from .native_memory import native_pool\n"
        "def resident(key, load):\n"
        "    backends, grant = native_pool.backends(1)\n"
        "    return load(backends[0], grant)\n",
    )
    write(
        "dinkster-nodes-new/src/dinkster_new/own_stages.py",
        "def resident(key, load):\n    return load(None, None)\n",
    )
    through = "    return {0}('k', lambda backend, grant: runtime.DinksterNewSampler(backend))\n"
    write(
        "dinkster-nodes-new/src/dinkster_new/through_helper.py",
        "from dinkster_pack_helpers.native_stages import resident as _resident\n"
        "def load(runtime):\n" + through.format("_resident"),
    )
    write(
        "dinkster-nodes-new/src/dinkster_new/through_lookalike.py",
        "from dinkster_new.own_stages import resident\n"
        "def load(runtime):\n" + through.format("resident"),
    )
    write(
        "dinkster-nodes-new/src/dinkster_new/helper_never_called.py",
        "from dinkster_pack_helpers.native_stages import resident\n"
        "def load(runtime, backend):\n"
        "    return runtime.DinksterNewSampler(backend)\n",
    )
    modules = _census(tmp_path)
    assert _backends_opened_outside_the_shared_pool(modules) == [
        "dinkster-nodes-new/src/dinkster_new/direct.py:3: opens a native backend itself"
    ]
    never_asks = " in a module that never asks native_pool.backends"
    assert _engines_built_without_the_shared_pool(modules) == [
        "dinkster-nodes-new/src/dinkster_new/direct.py:2: builds DinksterNewSampler" + never_asks,
        "dinkster-nodes-new/src/dinkster_new/helper_never_called.py:3: builds DinksterNewSampler"
        + never_asks,
        "dinkster-nodes-new/src/dinkster_new/through_lookalike.py:3: builds DinksterNewSampler"
        + never_asks,
    ]


CAPACITY = 16 << 30
GRANT = 6 << 30
HELD = 1 << 30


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
    """A worker with a stand-in runtime: what was admitted and which backends opened.

    Grants are the engine's own. Nothing here answers `granted_bytes`: a test runs a call
    inside `invocation_grants`, as the worker does, or outside it, as a direct caller.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.admitted: list[dict[str, Any]] = []
        self.opened: list[_Backend] = []
        self.pool = native_memory.NativePoolConsumer()
        residents: dict[str, object] = {}

        def assign(backend: _Backend, nbytes: int) -> int:
            backend.resize_budget(nbytes)
            return nbytes

        @contextmanager
        def managed_grant(weights: object, **call: Any) -> Iterator[SimpleNamespace]:
            self.admitted.append({"weights": weights, **call})
            yield SimpleNamespace(
                required=50, persistent=300, loaded=lambda model: None, assign=assign
            )

        def open_backend(budget_gib: float, device_ordinal: int) -> _Backend:
            backend = _Backend(budget_gib, device_ordinal)
            self.opened.append(backend)
            return backend

        runtime = SimpleNamespace(
            managed_grant=managed_grant,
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
        self.runtime = runtime
        self.obtain_resident = obtain_resident
        monkeypatch.setattr(native_memory, "import_module", lambda name: runtime)
        monkeypatch.setattr(native_memory, "native_pool", self.pool)
        monkeypatch.setattr(native_ranks, "native_pool", self.pool)
        monkeypatch.setattr(native_memory, "default_pool", lambda: pins)
        monkeypatch.setattr(native_memory, "obtain_resident", obtain_resident)


class _Text:
    """Text conditioning of one prompt: a value to each token, held in half or in single
    precision."""

    def __init__(self, values: int, held: str) -> None:
        self.shape = (1, values, 1)
        self.held = held

    def numel(self) -> int:
        return self.shape[1]


def _described(value: object) -> native_memory.TextStream:
    """What the stand-in family states of one prompt, as a family's plan does: the shape
    and element type of its text for the runtime, and the bytes of the float32 copy
    Python makes of a text it holds in another type."""
    if not isinstance(value, list):
        raise ValueError("Expected one text conditioning")
    ((text, _),) = value
    copied = 0 if text.held == "F32" else 4 * text.numel()
    return native_memory.TextStream({"shape": list(text.shape), "dtype": text.held}, copied)


def _native_model(text: Any = _described) -> SimpleNamespace:
    weights = ({"kind": "minimax_h3.diffusion", "path": Path("h3.safetensors")},)
    return SimpleNamespace(
        _dinkster_reservation_plan="native",
        native_host_plan=lambda: native_memory.HostPlan("sampler", weights, text=text),
    )


def _prompt(values: int, held: str = "F32") -> SimpleNamespace:
    """A conditioning input as the planner sees it: the value is read to be described."""
    return SimpleNamespace(meta={}, resolve=lambda: [[_Text(values, held), {}]])


def _told(values: int, held: str = "F32") -> dict[str, object]:
    """What the runtime is told of `_prompt(values, held)`."""
    return {"shape": [1, values, 1], "dtype": held}


def _unread() -> SimpleNamespace:
    """A conditioning input the planner must not read: the sampler is not handed it."""

    def resolve() -> object:
        raise AssertionError("the planner read a stream the sampler does not run")

    return SimpleNamespace(meta={"storage_bytes": 12}, resolve=resolve)


SAMPLER = "dinkster.sampling.k_sampler"


def _sampling(
    node_type: str = SAMPLER,
    *,
    plan_metadata: bool = True,
    positive: SimpleNamespace | None = None,
    negative: SimpleNamespace | None = None,
    cfg: float = 1.0,
    text: Any = _described,
) -> InvocationView:
    model = _native_model(text)
    meta = {"reservationPlan": model._dinkster_reservation_plan} if plan_metadata else {}
    inputs = {
        "model": SimpleNamespace(meta=meta, resolve=lambda: model),
        "cfg": SimpleNamespace(resolve=lambda: cfg),
        "steps": SimpleNamespace(resolve=lambda: 4),
        "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
        # A latent with one tensor, whose shape the planner names to the runtime.
        "latent_image": SimpleNamespace(
            meta={"shape": [1, 16, 8, 12], "stream_shapes": {"video": [], "audio": []}}
        ),
        "positive": _prompt(20) if positive is None else positive,
    }
    if negative is not None:
        inputs["negative"] = negative
    invocation = SimpleNamespace(node_type=node_type, inputs=inputs)
    assert isinstance(invocation, InvocationView)
    return invocation


@contextmanager
def _invocation(invocation: InvocationView) -> Iterator[tuple[Any, ...]]:
    """One call as the worker runs it: its grants live for its length, it is planned the
    way the worker plans it, and what it asked for is granted before the node runs. A
    call that asked for nothing is granted nothing."""
    with invocation_grants() as grants, ExitStack() as holds:
        requests = plan_for_invocation(native_memory.plan_reservations, invocation, holds)
        grants.update(
            {
                request.residency: GRANT
                if request.residency.startswith("vram:")
                else request.nbytes
                for request in requests
            }
        )
        yield requests


def _managed_backends(world: _World, count: int) -> tuple[tuple[_Backend, ...], bool]:
    """Asks the shared pool for the backends of the running call, and whether the worker
    manages the call."""
    backends, grant = world.pool.backends(count)
    return backends, grant is not None


def _streams(call: dict[str, Any]) -> list[dict[str, Any]]:
    """The text streams the admission was told of, positive first."""
    told = call.get("conditioning") or {}
    return [told[name] for name in ("positive", "negative") if name in told]


def _python_copies(call: dict[str, Any]) -> int:
    """Host bytes of the caller's own data the admission was asked to count: the copies
    Python makes of the streams before the runtime reads them."""
    return int(call.get("extra", 0))


# What the door raises when it refuses. A stand-in that lacks an attribute raises
# something else, and must not count as a refusal.
REFUSAL = (MemoryError, RuntimeError)


def test_a_planned_call_opens_backends_within_its_grant_fresh_and_resident(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch)
    with _invocation(_sampling()) as requests:
        assert [request.residency for request in requests] == ["ram", "vram:cuda:0"]
        assert len(world.admitted) == 1
        (backend,), managed = _managed_backends(world, 1)
        assert managed and backend.limit == GRANT
        assert world.opened == [backend]
        # The same call asks again for its encoder: one backend, one grant.
        assert _managed_backends(world, 1) == ((backend,), True)

    # The next call finds the backend resident and is sized by its own grant, not by
    # what the last call left.
    backend.limit = 1
    with _invocation(_sampling()):
        (again,), managed = _managed_backends(world, 1)
        assert again is backend and managed and backend.limit == GRANT
    assert world.opened == [backend]
    assert len(world.admitted) == 2


def test_a_direct_caller_outside_any_managed_call_chooses_its_own_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside `invocation_grants` there is no worker managing memory: the caller is on
    its own device and takes what it likes. Managed calls are held to more than this."""
    world = _World(monkeypatch)
    assert granted_bytes("ram", default=None) is None
    (backend,), managed = _managed_backends(world, 1)
    assert not managed
    assert backend.limit == CAPACITY
    assert world.opened == [backend]


@pytest.mark.parametrize("resident_backend", [False, True], ids=["fresh", "resident"])
@pytest.mark.parametrize(
    ("node_type", "plan_metadata"),
    [
        # A node the common planner does not list, carrying a native model.
        ("dinkster.newpack.new_sampler", True),
        # A listed node whose native model arrives without its plan metadata.
        (SAMPLER, False),
    ],
)
def test_a_managed_call_that_planned_nothing_gets_no_backend(
    monkeypatch: pytest.MonkeyPatch, node_type: str, plan_metadata: bool, resident_backend: bool
) -> None:
    world = _World(monkeypatch)
    opened: list[_Backend] = []
    if resident_backend:
        # An earlier call was planned, ran and ended, and its backend stays resident.
        with _invocation(_sampling()):
            opened = list(_managed_backends(world, 1)[0])
        # Its model is still on the device: memory the pool holds, granted to no one now.
        for backend in opened:
            backend.allocated_vmm_bytes = HELD
    with _invocation(_sampling(node_type, plan_metadata=plan_metadata)) as requests:
        # The worker manages this call, and granted it nothing on the device.
        assert granted_bytes("vram:cuda:0", default=None) == 0
        if requests:
            # The planner planned it after all: then it runs within its grant.
            (backend,), managed = _managed_backends(world, 1)
            assert managed and backend.limit == GRANT
            return
        with pytest.raises(REFUSAL):
            _managed_backends(world, 1)
    assert world.opened == opened, "a backend was opened for a call that planned nothing"
    for backend in opened:
        assert backend.limit == GRANT, (
            "the resident backend was resized for a call that planned nothing"
        )


def test_a_thread_a_planned_call_started_runs_within_the_calls_grant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copy of a live call's context is the call: a thread the call started gets the
    call's backend, within its grant, and opens no other."""
    world = _World(monkeypatch)
    with _invocation(_sampling()):
        (backend,), managed = _managed_backends(world, 1)
        copied = contextvars.copy_context()
        with ThreadPoolExecutor(max_workers=1) as threads:
            again, still_managed = threads.submit(copied.run, _managed_backends, world, 1).result()
        assert managed and still_managed
        assert again == (backend,) and backend.limit == GRANT
    assert world.opened == [backend]


@pytest.mark.parametrize("another_call_live", [False, True], ids=["alone", "beside_a_live_call"])
def test_a_context_copied_from_a_call_that_ended_gets_no_backend(
    monkeypatch: pytest.MonkeyPatch, another_call_live: bool
) -> None:
    """A thread or task started by a call keeps a copy of its context. When the call
    ends the copy sees the call's grants emptied, and must lose the backend with them."""
    world = _World(monkeypatch)
    with _invocation(_sampling()):
        (backend,), _ = _managed_backends(world, 1)
        stale = contextvars.copy_context()
    assert stale.run(lambda: granted_bytes("vram:cuda:0", default=None)) == 0

    def the_stale_copy_asks() -> None:
        left = backend.limit
        with pytest.raises(REFUSAL):
            stale.run(_managed_backends, world, 1)
        assert backend.limit == left, "the backend was resized for a call that ended"

    if another_call_live:
        with _invocation(_sampling()):
            (live,), managed = _managed_backends(world, 1)
            assert live is backend and managed and live.limit == GRANT
            the_stale_copy_asks()
            # The live call is not disturbed.
            assert _managed_backends(world, 1) == ((backend,), True)
    else:
        the_stale_copy_asks()
    assert world.opened == [backend]


@pytest.mark.parametrize(
    ("cfg", "negative", "streams"),
    [
        # Without guidance the sampler runs the positive stream only, and a negative
        # that is wired is not read.
        (1.0, None, [_told(20)]),
        (1.0, _unread(), [_told(20)]),
        # With guidance it runs both.
        (7.0, _prompt(12), [_told(20), _told(12)]),
        (7.0, _prompt(12, "F16"), [_told(20), _told(12, "F16")]),
    ],
    ids=["positive_only", "negative_unused", "both", "both_of_two_types"],
)
def test_each_text_stream_the_sampler_copies_reaches_the_runtime_with_its_own_size(
    monkeypatch: pytest.MonkeyPatch,
    cfg: float,
    negative: SimpleNamespace | None,
    streams: list[dict[str, object]],
) -> None:
    """What the native copies of a stream take, after dtype conversion and for each pass
    guidance adds, is for the runtime to work out, and it can only do that for streams it
    is told of one by one: each as its family describes the value itself, unchanged."""
    world = _World(monkeypatch)
    with _invocation(_sampling(cfg=cfg, negative=negative)):
        pass
    (call,) = world.admitted
    assert _streams(call) == streams, (
        f"the admission was told {call.get('extra')} bytes of text and no stream"
    )
    assert call["conditioning"]["cfg"] == cfg


@pytest.mark.parametrize(
    ("positive", "negative", "cfg", "copied"),
    [
        # A text held as float32 is read where it is: Python copies nothing.
        (_prompt(20), None, 1.0, 0),
        (_prompt(20), _prompt(12), 7.0, 0),
        # A text held in another type is copied to float32, four bytes for each value.
        (_prompt(6, "F16"), None, 1.0, 24),
        (_prompt(6, "F16"), _prompt(12), 7.0, 24),
        (_prompt(20), _prompt(5, "F16"), 7.0, 20),
        (_prompt(6, "F16"), _prompt(5, "F16"), 7.0, 44),
        # A stream the sampler does not run is not copied and not counted.
        (_prompt(6, "F16"), _unread(), 1.0, 24),
    ],
    ids=[
        "single",
        "single_both",
        "half",
        "half_and_single",
        "single_and_half",
        "half_both",
        "unused",
    ],
)
def test_text_conditioning_is_counted_once_and_never_dropped(
    monkeypatch: pytest.MonkeyPatch,
    positive: SimpleNamespace,
    negative: SimpleNamespace | None,
    cfg: float,
    copied: int,
) -> None:
    """The copies Python makes of the text are the caller's own data: the admission is
    asked to count them for the streams the sampler runs, once each. The runtime's own
    copies are no part of that sum, and every stream it runs is still described to it."""
    world = _World(monkeypatch)
    with _invocation(_sampling(positive=positive, negative=negative, cfg=cfg)):
        pass
    (call,) = world.admitted
    assert call["weights"] == [{"kind": "minimax_h3.diffusion", "path": Path("h3.safetensors")}]
    assert call["schedule"] == (4, "euler")
    assert _python_copies(call) == copied
    assert len(_streams(call)) == (1 if cfg == 1 else 2)


@pytest.mark.parametrize(
    ("text", "positive", "refusal"),
    [
        # The family's plan states no description of its text.
        (None, _prompt(20), "Missing native conditioning description"),
        # The value is no text the family can describe.
        (_described, SimpleNamespace(meta={"storage_bytes": 20}, resolve=lambda: None), "Expected"),
    ],
    ids=["no_description", "not_conditioning"],
)
def test_conditioning_the_runtime_cannot_be_told_of_is_refused(
    monkeypatch: pytest.MonkeyPatch, text: Any, positive: SimpleNamespace, refusal: str
) -> None:
    """A size the input was stored at is no description: a stream nothing describes
    stops the call before anything is admitted."""
    world = _World(monkeypatch)
    with (
        pytest.raises(ValueError, match=refusal),
        _invocation(_sampling(positive=positive, text=text)),
    ):
        pass
    assert world.admitted == []


class _Qwen3:
    """`LoadQwen3` on a stand-in runtime. `handle()` runs the node and returns the function
    it hands its encoder to load the native engine with; the engine loads when the encoder
    first runs, in whichever call that is, and stays resident for later calls. `opened` is
    every backend the loader opened."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.opened: list[object] = []
        self._qwen3 = import_module("dinkster_llm.qwen3")
        self._handed: dict[str, Any] = {}
        residents: dict[str, object] = {}

        def open_backend() -> object:
            backend = object()
            self.opened.append(backend)
            return backend

        def obtain_resident(key: str, load: Any, *, ram_bytes: object) -> object:
            if key not in residents:
                residents[key] = load()
            return residents[key]

        runtime = {
            "dinkster_runtime.patcher": SimpleNamespace(
                DinksterBackend=open_backend,
                DinksterLlmEngine=lambda backend, path: SimpleNamespace(backend=backend),
            ),
            "dinkster_runtime.qwen3": SimpleNamespace(
                Qwen3TextEncoder=lambda **parts: self._handed.update(parts)
            ),
        }
        monkeypatch.setattr(self._qwen3, "import_module", runtime.__getitem__)
        monkeypatch.setattr(self._qwen3, "obtain_resident", obtain_resident)
        monkeypatch.setattr(self._qwen3, "native_pool", SimpleNamespace(track=lambda backend: None))
        monkeypatch.setattr(self._qwen3, "_load_keys", lambda *parts: ("encoder", "decoder"))
        monkeypatch.setattr(self._qwen3, "_device", lambda: "cuda:0")

    def handle(self) -> Any:
        asset = SimpleNamespace(local_path=lambda: "qwen3.safetensors", size=1)
        self._qwen3.LoadQwen3.execute(weights=asset, config=asset, tokenizer=asset)
        return self._handed["get_engine"]


UNPORTED_LOADERS = {"dinkster-nodes-llm/src/dinkster_llm/qwen3.py": _Qwen3}

# What a call the worker manages was granted: nothing at all, or host and device memory.
MANAGED_GRANTS = pytest.mark.parametrize(
    "granted",
    [{}, {"ram": 1 << 30, "vram:cuda:0": GRANT}],
    ids=["granted_nothing", "granted_memory"],
)


@MANAGED_GRANTS
@pytest.mark.parametrize("module", sorted(UNPORTED_LOADERS))
def test_an_unported_loader_gets_no_backend_in_a_call_the_worker_manages(
    monkeypatch: pytest.MonkeyPatch, module: str, granted: dict[str, int]
) -> None:
    """An unported model is kept out of managed execution, not ported by this rule: in a
    call the worker manages it is refused before it opens a backend, whatever the call
    was granted."""
    loader = UNPORTED_LOADERS[module](monkeypatch)
    with invocation_grants() as grants:
        grants.update(granted)
        with pytest.raises(REFUSAL):
            loader.handle()()
    assert loader.opened == [], "an unported loader opened a backend in a managed call"
    # The process is not closed to it: a caller outside any managed call is served.
    engine = loader.handle()()
    assert loader.opened == [engine.backend]


@MANAGED_GRANTS
@pytest.mark.parametrize("module", sorted(UNPORTED_LOADERS))
def test_an_unported_handle_made_outside_a_managed_call_loads_nothing_inside_one(
    monkeypatch: pytest.MonkeyPatch, module: str, granted: dict[str, int]
) -> None:
    """The node ran for a direct caller and its engine has yet to load. The handle then
    reaches a call the worker manages, which is where the load would happen."""
    loader = UNPORTED_LOADERS[module](monkeypatch)
    load_engine = loader.handle()
    with invocation_grants() as grants:
        grants.update(granted)
        with pytest.raises(REFUSAL):
            load_engine()
    assert loader.opened == []


@MANAGED_GRANTS
@pytest.mark.parametrize("module", sorted(UNPORTED_LOADERS))
def test_an_unported_engine_already_loaded_does_not_run_in_a_call_the_worker_manages(
    monkeypatch: pytest.MonkeyPatch, module: str, granted: dict[str, int]
) -> None:
    """A direct caller loaded the engine and it stays resident. A call the worker manages
    is refused the resident engine too: nothing would load, and the engine would still
    run on memory no admission counted. The engine is left as it was for the next
    direct caller."""
    loader = UNPORTED_LOADERS[module](monkeypatch)
    load_engine = loader.handle()
    engine = load_engine()
    assert loader.opened == [engine.backend]
    with invocation_grants() as grants:
        grants.update(granted)
        with pytest.raises(REFUSAL):
            load_engine()
        # A handle the node makes inside the call is refused the same engine.
        with pytest.raises(REFUSAL):
            loader.handle()()
    assert loader.opened == [engine.backend], "a managed call opened a second backend"
    assert load_engine() is engine and loader.handle()() is engine


@MANAGED_GRANTS
@pytest.mark.parametrize("moment", ["while_the_call_is_live", "after_the_call_ended"])
@pytest.mark.parametrize("module", sorted(UNPORTED_LOADERS))
def test_an_unported_loader_gets_no_backend_in_a_context_copied_from_a_managed_call(
    monkeypatch: pytest.MonkeyPatch, module: str, granted: dict[str, int], moment: str
) -> None:
    """A thread or task a call started keeps a copy of the call's context, as the decoder
    thread of text generation does. The copy belongs to the call the worker manages, while
    the call runs and after it ended: an unported loader is refused in it and is never
    taken for a direct caller's."""
    loader = UNPORTED_LOADERS[module](monkeypatch)

    def load() -> Any:
        return loader.handle()()

    with invocation_grants() as grants:
        grants.update(granted)
        copied = contextvars.copy_context()
        if moment == "while_the_call_is_live":
            with ThreadPoolExecutor(max_workers=1) as threads, pytest.raises(REFUSAL):
                threads.submit(copied.run, load).result()
    if moment == "after_the_call_ended":
        with pytest.raises(REFUSAL):
            copied.run(load)
    assert loader.opened == [], "an unported loader opened a backend for a managed call's copy"
    # A caller outside any managed call is still served.
    engine = load()
    assert loader.opened == [engine.backend]


@pytest.mark.parametrize("module", sorted(UNPORTED_LOADERS))
def test_an_unported_loader_serves_a_direct_caller(
    monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    loader = UNPORTED_LOADERS[module](monkeypatch)
    engine = loader.handle()()
    assert loader.opened == [engine.backend]
    # Later calls share the resident engine.
    assert loader.handle()() is engine and loader.opened == [engine.backend]


def test_the_text_encoder_h3_runs_managed_is_served_in_a_call_that_planned_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MiniMax H3 encodes text with a Qwen3-VL model the runtime runs under managed
    execution. It is not the unported Qwen3 language model: a call that planned it loads
    it on the shared pool's backend, within the call's grant, and encodes."""
    world = _World(monkeypatch)
    minimax = import_module("dinkster_minimax.native")
    loaded: list[Any] = []

    class Encoder:
        mapped_vmm_bytes = 0

        def __init__(self, backend: _Backend, path: object, grant: object = None) -> None:
            self.backend = backend
            loaded.append(self)

        def encode_buffer(self, tokens: list[int], grant: object = None) -> memoryview[float]:
            # The call passes the grant it runs under.
            assert grant is not None
            return memoryview(bytes(24)).cast("f", (2, 3))

    world.runtime.DinksterQwen3VlEncoder = Encoder
    world.runtime.host_weight_bytes_by_model = lambda models: [0] * len(models)
    monkeypatch.setattr(minimax, "import_module", lambda name: world.runtime)
    monkeypatch.setattr(minimax, "native_pool", world.pool)
    monkeypatch.setattr(minimax, "obtain_resident", world.obtain_resident)
    monkeypatch.setattr(minimax, "MIXED_WORKER", False)
    monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
    monkeypatch.setattr(LocalAssetRef, "local_path", lambda item: Path(item.name))
    clip = minimax.NativeClip(LocalAssetRef("qwen3-vl", "qwen3-vl", 1, "qwen3-vl"), None)
    invocation = SimpleNamespace(
        node_type="dinkster.conditioning.clip_text_encode",
        inputs={"clip": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: clip)},
    )
    assert isinstance(invocation, InvocationView)
    with _invocation(invocation) as requests:
        assert [request.residency for request in requests] == ["ram", "vram:cuda:0"]
        assert [item["kind"] for item in world.admitted[-1]["weights"]] == ["qwen3_vl.text"]
        clip.encode_from_tokens_scheduled([1, 2, 3])
        (backend,) = world.opened
        assert [encoder.backend for encoder in loaded] == [backend] and backend.limit == GRANT


# The text encoders of the families ported after MiniMax H3 and Flux: the module of the
# pack's native handles, its text encoder handle, the runtime class it loads, the kind
# its plan declares the weights as, and whether the runtime loads it for a caller with no
# grant. Qwen-Image loads under a grant alone and refuses such a caller by name.
PORTED_TEXT_ENCODERS = {
    "wan": ("dinkster_wan.native", "NativeWanClip", "DinksterWanTextEncoder", "t5.text", True),
    "qwen_image": (
        "dinkster_qwen.native",
        "NativeQwenImageClip",
        "DinksterQwenImageTextEncoder",
        "qwen25_vl.text",
        False,
    ),
}


@pytest.mark.parametrize("family", sorted(PORTED_TEXT_ENCODERS))
def test_a_ported_text_encoder_loads_and_encodes_only_under_the_grant_of_its_own_call(
    monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """A call that planned the encoder loads it on the shared pool's backend, at the
    call's grant, and encodes under that grant. The next call finds it resident and
    encodes under its own grant, not the one it was loaded under. A call the worker
    manages that planned nothing gets no encoder, loaded or resident. A caller outside any
    managed call loads and encodes with no grant where the runtime has such a load, and
    is refused by name, with nothing loaded, where the family loads under a grant alone."""
    module, handle, engine, kind, loads_without_a_grant = PORTED_TEXT_ENCODERS[family]
    world = _World(monkeypatch)
    native = import_module(module)
    stages = import_module("dinkster_pack_helpers.native_stages")
    loaded: list[Any] = []
    encoded: list[object] = []

    class Encoder:
        mapped_vmm_bytes = 0

        def __init__(self, backend: _Backend, path: object, grant: object = None) -> None:
            if grant is None and not loads_without_a_grant:
                raise RuntimeError(
                    f"{engine} loads only under a managed grant. Pass the grant of the call "
                    "that declared its checkpoint."
                )
            self.backend, self.grant = backend, grant
            loaded.append(self)

        def encode(self, text: str, grant: object = None) -> memoryview[float]:
            encoded.append(grant)
            return memoryview(bytes(24)).cast("f", (2, 3))

    setattr(world.runtime, engine, Encoder)
    world.runtime.host_weight_bytes_by_model = lambda models: [0] * len(models)

    def imported(name: str) -> object:
        return world.runtime if name == "dinkster_runtime" else import_module(name)

    for patched in (native, stages):
        monkeypatch.setattr(patched, "import_module", imported)
        monkeypatch.setattr(patched, "native_pool", world.pool)
    monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
    monkeypatch.setattr(LocalAssetRef, "local_path", lambda item: Path(item.name))

    def call(clip: Any, *, planned: bool = True) -> InvocationView:
        meta = {"reservationPlan": "native"} if planned else {}
        invocation = SimpleNamespace(
            node_type="dinkster.conditioning.clip_text_encode",
            inputs={"clip": SimpleNamespace(meta=meta, resolve=lambda: clip)},
        )
        assert isinstance(invocation, InvocationView)
        return invocation

    clip = getattr(native, handle)(LocalAssetRef("text", "text", 1, "text"))
    with _invocation(call(clip)) as requests:
        assert [request.residency for request in requests] == ["ram", "vram:cuda:0"]
        assert [item["kind"] for item in world.admitted[-1]["weights"]] == [kind]
        ((states, _),) = clip.encode_from_tokens_scheduled("a prompt")
        assert tuple(states.shape) == (1, 2, 3)
        (backend,) = world.opened
        (encoder,) = loaded
        assert encoder.backend is backend and backend.limit == GRANT
        assert encoder.grant is not None and encoded == [encoder.grant]

    # Resident, and run by the next call under that call's own grant.
    backend.limit = 1
    with _invocation(call(clip)):
        clip.encode_from_tokens_scheduled("another prompt")
        assert backend.limit == GRANT
    assert loaded == [encoder] and world.opened == [backend]
    assert encoded[1] is not None and encoded[1] is not encoded[0]

    # A call the worker manages that planned nothing: the resident encoder does not run
    # for it, and an encoder of another file is not loaded for it.
    other = getattr(native, handle)(LocalAssetRef("other", "other", 1, "other"))
    for unplanned in (clip, other):
        with _invocation(call(unplanned, planned=False)) as requests:
            assert not requests
            with pytest.raises(REFUSAL):
                unplanned.encode_from_tokens_scheduled("a prompt")
    assert loaded == [encoder] and world.opened == [backend] and len(encoded) == 2

    # Outside any managed call the caller is on its own: no grant to load or encode.
    if loads_without_a_grant:
        other.encode_from_tokens_scheduled("a prompt")
        assert [made.grant for made in loaded] == [encoder.grant, None]
        assert encoded[2:] == [None]
    else:
        with pytest.raises(RuntimeError, match=f"^{engine} loads only under a managed grant"):
            other.encode_from_tokens_scheduled("a prompt")
        assert loaded == [encoder] and len(encoded) == 2
