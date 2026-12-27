"""In a worker that manages memory, native models load and run only under the grant of
a call that planned them."""

import contextvars
import json
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from importlib import import_module
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dinkster_api.v1 import InvocationView, LocalAssetRef, obtain_resident
from dinkster_flux import native as flux
from dinkster_inference_wire.conditioning import ConditioningSet, PayloadReference
from dinkster_inference_wire.conditioning_wire import (
    PayloadBinding,
    ResidentConditioningCarrier,
    make_conditioning_carrier,
)
from dinkster_memory import resident
from dinkster_memory.reservations import invocation_grants, plan_for_invocation
from dinkster_minimax import native as minimax
from dinkster_models.device_routing import ExecutionPreferences
from dinkster_models.model_advanced import ModelSamplingAuraFlow, ModelSamplingSD3
from dinkster_models.model_attention import ModelAttention
from dinkster_pack_helpers import native_memory, native_ranks, native_stages
from dinkster_qwen import native as qwen
from dinkster_wan import native as wan

_GIB = 1 << 30


class _Grant:
    """The runtime's grant for one call, open until its planner's holds are released."""

    def __init__(self, weights, call):
        self.weights = weights
        self.call = call
        self.required, self.persistent = 50, 300
        self.open = True
        self.assigned = []
        self.loaded = lambda model: None

    def assign(self, backend, nbytes):
        assert self.open
        self.assigned.append((backend, nbytes))
        return nbytes


class _Model:
    """A runtime model that records the grant it loaded with and the grant each call on
    it passed. Like the runtime's, it runs a call only under an open grant the call
    passes itself."""

    mapped_vmm_bytes = 0

    def __init__(self, backend, *paths, grant):
        assert grant is not None and grant.open and (backend, _GIB) in grant.assigned
        self.backend = backend
        self.paths = paths
        self.grants = [grant]

    def _run(self, grant):
        assert grant is not None, "ran with no grant of its own"
        assert grant.open, "ran under a grant that has closed"
        self.grants.append(grant)

    def decode(self, latent, *, grant=None):
        self._run(grant)
        return memoryview(bytearray(4 * 3 * 16 * 16)).cast("f", (1, 3, 16, 16))

    def encode_buffer(self, ids, *, grant=None):
        self._run(grant)
        return memoryview(bytes(24)).cast("f", (2, 3))


@pytest.fixture
def worker(monkeypatch):
    """A worker with a fake runtime. Returns the grants it opened and the backends and
    models it created."""
    grants, backends, models = [], [], []

    @contextmanager
    def managed_grant(weights, **call):
        grant = _Grant(weights, call)
        grants.append(grant)
        try:
            yield grant
        finally:
            grant.open = False

    class Backend:
        def __init__(self, budget_gib, device_ordinal):
            self.device_ordinal = device_ordinal
            self.resized = []
            backends.append(self)

        def resize_budget(self, limit):
            self.resized.append(limit)

        def set_host_reclaimer(self, callback):
            pass

    def model(*args, **kwargs):
        models.append(_Model(*args, **kwargs))
        return models[-1]

    runtime = SimpleNamespace(
        managed_grant=managed_grant,
        cuda_device_capacity=lambda ordinal: 8 * _GIB,
        DinksterBackend=Backend,
        DinksterFluxVae=model,
        DinksterWanVideoVae=model,
        DinksterQwen3VlEncoder=model,
        host_weight_bytes_by_model=lambda loaded: [0] * len(loaded),
    )
    pool = native_memory.NativePoolConsumer()

    def imported(name):
        return runtime if name == "dinkster_runtime" else import_module(name)

    for module in (native_memory, native_stages, flux, minimax):
        monkeypatch.setattr(module, "import_module", imported)
        monkeypatch.setattr(module, "native_pool", pool)
    monkeypatch.setattr(native_ranks, "native_pool", pool)
    monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
    monkeypatch.setattr(LocalAssetRef, "local_revision", lambda item: (Path(item.name), (1,)))
    monkeypatch.setattr(LocalAssetRef, "local_path", lambda item: Path(item.name))
    monkeypatch.setattr(minimax, "MIXED_WORKER", False)
    return SimpleNamespace(grants=grants, backends=backends, models=models)


@contextmanager
def _managed_call(planner, invocation):
    """One call as the worker runs it: plan, grant memory, execute, then release."""
    assert isinstance(invocation, InvocationView)
    with ExitStack() as holds, invocation_grants() as granted:
        if planner is not None:
            plan_for_invocation(planner, invocation, holds)
        granted.update({"ram": _GIB, "vram:cuda:0": _GIB})
        yield


def _flux_decode():
    vae = flux.NativeFluxVae(LocalAssetRef("vae", "vae", 1, "vae"))
    samples = {"samples": torch.zeros(1, 16, 2, 2)}
    invocation = SimpleNamespace(
        node_type="decode", inputs={"samples": SimpleNamespace(meta={"shape": [1, 16, 2, 2]})}
    )
    declared = {"kind": "autoencoder_kl.decoder", "path": Path("vae"), "latent": [1, 2, 2]}
    return (
        lambda view: vae.plan_native_decode(view, "video"),
        invocation,
        lambda: vae.decode_native(samples, "video"),
        declared,
    )


def _wan_decode():
    vae = native_stages.NativeWanVae(LocalAssetRef("vae", "vae", 1, "vae"), 48, 16)
    samples = {"samples": torch.zeros(1, 48, 2, 3, 4)}
    invocation = SimpleNamespace(
        node_type="decode", inputs={"samples": SimpleNamespace(meta={"shape": [1, 48, 2, 3, 4]})}
    )
    declared = {"kind": "wan.video_decoder", "path": Path("vae"), "latent": [2, 3, 4]}
    return (
        lambda view: vae.plan_native_decode(view, "video"),
        invocation,
        lambda: vae.decode_native(samples, "video"),
        declared,
    )


def _minimax_encode():
    clip = minimax.NativeClip(LocalAssetRef("qwen", "qwen", 1, "qwen"), None)
    handle = SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: clip)
    invocation = SimpleNamespace(
        node_type="dinkster.conditioning.clip_text_encode", inputs={"clip": handle}
    )
    declared = {"kind": "qwen3_vl.text", "path": Path("qwen")}
    return (
        native_memory.plan_reservations,
        invocation,
        lambda: clip.encode_from_tokens_scheduled([1, 2]),
        declared,
    )


@pytest.mark.parametrize("stage", [_flux_decode, _wan_decode, _minimax_encode])
def test_a_native_model_loads_and_runs_only_under_the_grant_of_a_call_that_planned_it(
    worker, stage
):
    planner, invocation, run, declared = stage()

    # A call the worker manages that planned no native weights has no grant. It is
    # refused before a backend is opened, a model is loaded or a grant is asked for.
    with _managed_call(None, invocation), pytest.raises(MemoryError, match="planned no native"):
        run()
    assert not worker.grants and not worker.backends and not worker.models

    # A planned call's grant declares its weights, is given the device with the
    # call's budget, and is what the model loads with.
    with _managed_call(planner, invocation):
        run()
        (first,) = worker.grants
        (backend,) = worker.backends
        (model,) = worker.models
        assert first.weights == [declared]
        assert first.assigned == [(backend, _GIB)]
        assert model.grants[0] is first
    assert not first.open

    # The next call finds the model loaded and runs it under its own grant.
    with _managed_call(planner, invocation):
        run()
        second = worker.grants[-1]
        assert second is not first and second.assigned == [(backend, _GIB)]
        assert worker.models == [model] and model.grants[-1] is second

    # The loaded model does not let a later unplanned call through.
    with _managed_call(None, invocation), pytest.raises(MemoryError, match="planned no native"):
        run()
    assert len(worker.grants) == 2


def test_calls_that_share_a_model_on_one_thread_each_run_it_under_their_own_grant(worker):
    """Two calls are open at once on one thread, each in a context of its own as two
    tasks are, and share a loaded model. Each run of the model passes the grant of the
    call that makes it, whichever call ran before it, and a call that goes on after the
    other has ended still runs under its own."""
    planner, invocation, run, _ = _flux_decode()

    def opened():
        call = ExitStack()
        call.enter_context(_managed_call(planner, invocation))
        return call

    first, second = contextvars.copy_context(), contextvars.copy_context()
    ending_first, ending_second = first.run(opened), second.run(opened)
    first.run(run)
    (model,) = worker.models
    mine, theirs = worker.grants
    assert model.grants == [mine, mine]
    turns = [(second, theirs), (second, theirs), (first, mine), (second, theirs), (first, mine)]
    for context, grant in turns:
        context.run(run)
        assert model.grants[-1] is grant
    second.run(ending_second.close)
    assert not theirs.open and mine.open
    first.run(run)
    assert model.grants[-1] is mine and worker.models == [model]
    first.run(ending_first.close)


def test_an_unplanned_call_gets_nothing_of_the_memory_a_loaded_backend_already_holds(worker):
    """A backend that stays loaded holds device memory the pool counts as reusable. A
    call the worker manages and granted nothing, because it planned nothing, is not
    handed those bytes: it is refused with the backend, its budget and its model as the
    planned call left them."""
    planner, invocation, run, _ = _flux_decode()
    with _managed_call(planner, invocation):
        run()
    (grant,) = worker.grants
    (backend,) = worker.backends
    (model,) = worker.models
    bound = list(model.grants)
    backend._handle = object()
    backend.allocated_vmm_bytes = 64 << 20

    with invocation_grants() as granted:
        assert not granted
        # The pool would open the backend at what it holds for a call that got this far.
        assert native_memory.native_pool.device_budget(0) == 64 << 20
        with pytest.raises(MemoryError, match="planned no native"):
            run()
    assert worker.grants == [grant] and worker.backends == [backend]
    assert backend.resized == [] and grant.assigned == [(backend, _GIB)]
    assert worker.models == [model] and model.grants == bound


def test_a_context_copied_from_a_call_that_ended_gets_no_backend(worker):
    """A thread or task a call started keeps a copy of its context. Once the call has
    ended the copy is refused the backend the call was given, alone and beside a later
    call that is running on it, and that call is not disturbed."""
    planner, invocation, run, _ = _flux_decode()
    with _managed_call(planner, invocation):
        run()
        stale = contextvars.copy_context()
    (grant,) = worker.grants
    (backend,) = worker.backends
    (model,) = worker.models
    bound = list(model.grants)

    def the_stale_copy_asks():
        with pytest.raises(MemoryError, match="planned no native"):
            stale.run(run)
        assert backend.resized == [] and grant.assigned == [(backend, _GIB)]
        assert worker.backends == [backend] and worker.models == [model]

    the_stale_copy_asks()
    assert model.grants == bound
    with _managed_call(planner, invocation):
        run()
        live = worker.grants[-1]
        bound = list(model.grants)
        the_stale_copy_asks()
        assert worker.grants[-1] is live and model.grants == bound
        run()


def test_a_call_that_reserved_native_memory_gets_no_model_that_runs_under_no_grant(worker):
    """A model the runtime holds to no grant is refused to a call from the moment the
    call reserves native memory: before the worker admits it, while it holds its grants,
    once its lease has ended, and in a context copied from it after it is over. A direct
    caller is not refused, before the call or after it."""
    planner, invocation, _, _ = _flux_decode()
    assert isinstance(invocation, InvocationView)
    refusal = pytest.raises(MemoryError, match="does not run under a memory grant")

    def ask():
        native_memory.refuse_unported("A model no grant covers")

    ask()
    with ExitStack() as holds:
        plan_for_invocation(planner, invocation, holds)
        with refusal:
            ask()
        with invocation_grants() as granted:
            granted.update({"ram": _GIB, "vram:cuda:0": _GIB})
            with refusal:
                ask()
        with refusal:
            ask()
        stale = contextvars.copy_context()
    with refusal:
        stale.run(ask)
    ask()


def _value(value):
    """A conditioning input as the planner sees it."""
    return SimpleNamespace(meta={}, resolve=lambda: value)


# An input the planner must not read.
_UNREAD = SimpleNamespace(meta={"storage_bytes": 12})


def _flux_prompt(rows, dtype=torch.float32, **metadata):
    text = torch.zeros(1, rows, 4096, dtype=dtype)
    return [[text, {"pooled_output": torch.zeros(1, 768), **metadata}]]


def _h3_carrier(rows, guides=(), references=(), spans=()):
    """A MiniMax H3 prompt as the native encoder stores it: the text, frame guides and
    reference latents of the given shapes, and the rows of the text that are vision
    tokens."""
    text = PayloadBinding("text", (1, rows, 5120), "F32", minimax._SPACE, bytes(rows * 20480))
    passed = [
        PayloadBinding(
            f"latent-{index}", shape, "F32", minimax._FRAME_SPACE, bytes(4 * prod(shape))
        )
        for index, shape in enumerate((*guides, *references))
    ]
    refs = [PayloadReference(binding.reference_id) for binding in passed]
    (record,) = minimax._text_record(text).records
    metadata = (
        (minimax._GUIDES, tuple((0, ref) for ref in refs[: len(guides)])),
        (minimax._REFERENCES, tuple(refs[len(guides) :])),
        *(((minimax._VISION, spans),) if spans else ()),
    )
    record = replace(record, extension_metadata=metadata)
    return make_conditioning_carrier(ConditioningSet((record,)), (text, *passed))


_IMAGE = {"shape": [1, 16, 96, 128], "storage_bytes": 786432}
_FLUX = _value(_flux_prompt(2))


def _sampling(cfg, positive, negative, latent=_IMAGE, streams=(), text=flux._text_stream):
    weights = ({"kind": "flux1.diffusion", "path": Path("flux")},)
    plan = native_memory.HostPlan("sampler", weights, streams=streams, text=text)
    model = SimpleNamespace(native_host_plan=lambda: plan)
    inputs = {
        "model": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: model),
        "cfg": SimpleNamespace(resolve=lambda: cfg),
        "steps": SimpleNamespace(resolve=lambda: 4),
        "sampler_name": SimpleNamespace(resolve=lambda: "euler"),
        "positive": positive,
        "latent_image": SimpleNamespace(meta=latent),
    }
    if negative is not None:
        inputs["negative"] = negative
    return SimpleNamespace(node_type="dinkster.sampling.k_sampler", inputs=inputs)


_FLUX_TEXT = {"shape": [1, 2, 4096], "dtype": "F32"}
_H3_TEXT = {"shape": [1, 2, 5120], "dtype": "F32"}
_GUIDE, _PICTURE = (1, 24, 1, 2, 2), (1, 24, 3, 2, 2)


@pytest.mark.parametrize(
    ("text", "cfg", "positive", "negative", "told", "python_bytes"),
    [
        # A guidance value is no CFG: at a CFG of one the sampler is handed no negative,
        # whatever is wired, and the negative is not read.
        (
            flux._text_stream,
            1.0,
            _flux_prompt(2, guidance=3.5),
            _UNREAD,
            {"positive": _FLUX_TEXT},
            0,
        ),
        # Python copies a text it holds in half precision to float32 for the runtime.
        (
            flux._text_stream,
            7.0,
            _flux_prompt(2),
            _value(_flux_prompt(3, torch.float16)),
            {"positive": _FLUX_TEXT, "negative": {"shape": [1, 3, 4096], "dtype": "F16"}},
            3 * 4096 * 4,
        ),
        # A serialized prompt is read from its text, not from the bytes the whole of it
        # is stored in, and the guides and references it carries are named one by one.
        # The sampler is passed a tag for each row only of a prompt with vision tokens.
        (
            minimax._text_stream,
            1.0,
            _h3_carrier(2, guides=[_GUIDE], references=[_PICTURE, _GUIDE], spans=((0, 1),)),
            None,
            {"positive": {**_H3_TEXT, "tags": 2, "latents": [96, 288, 96]}},
            0,
        ),
        (
            minimax._text_stream,
            3.0,
            _h3_carrier(2, guides=[_GUIDE]),
            _value(_h3_carrier(5)),
            {
                "positive": {**_H3_TEXT, "latents": [96]},
                "negative": {"shape": [1, 5, 5120], "dtype": "F32"},
            },
            0,
        ),
        # The same text as a tensor still in the worker is the same stream to the
        # runtime. Python copies it into the form the sampler reads.
        (
            minimax._text_stream,
            1.0,
            [[torch.zeros(1, 2, 5120), {"pooled_output": None}]],
            None,
            {"positive": _H3_TEXT},
            2 * 5120 * 4,
        ),
        (
            minimax._text_stream,
            1.0,
            ResidentConditioningCarrier([[torch.zeros(1, 2, 5120), {"pooled_output": None}]]),
            None,
            {"positive": _H3_TEXT},
            2 * 5120 * 4,
        ),
    ],
    ids=["flux_guidance", "flux_cfg", "h3_stored", "h3_stored_cfg", "h3_tensor", "h3_resident"],
)
def test_a_sampling_call_tells_the_runtime_the_exact_text_of_each_stream_it_runs(
    worker, text, cfg, positive, negative, told, python_bytes
):
    call = _sampling(cfg, _value(positive), negative, text=text)
    with _managed_call(native_memory.plan_reservations, call):
        (grant,) = worker.grants
        assert grant.call["conditioning"] == {"cfg": cfg, **told}
        # What the sampler's copies come to is the runtime's to work out. The caller's
        # own bytes are only the copies Python makes.
        assert grant.call["extra"] == python_bytes


@pytest.mark.parametrize(
    ("text", "cfg", "positive", "negative", "refusal"),
    [
        (None, 1.0, _flux_prompt(2), None, "Missing native conditioning description"),
        (flux._text_stream, 1.0, _flux_prompt(2, torch.int64), None, "cannot be held as"),
        (flux._text_stream, 7.0, _flux_prompt(2), _flux_prompt(2, mask=1), "one plain text prompt"),
        (minimax._text_stream, 1.0, [[torch.zeros(2, 5120), {}]], None, "Qwen3-VL text"),
        (minimax._text_stream, 3.0, _h3_carrier(2), object(), "Expected one text conditioning"),
    ],
    ids=["no_description", "integers", "masked_negative", "h3_rows_only", "h3_not_conditioning"],
)
def test_a_text_stream_the_sampler_runs_that_cannot_be_described_is_refused_before_admission(
    worker, text, cfg, positive, negative, refusal
):
    negative = None if negative is None else _value(negative)
    with (
        pytest.raises(ValueError, match=refusal),
        _managed_call(
            native_memory.plan_reservations, _sampling(cfg, _value(positive), negative, text=text)
        ),
    ):
        pass
    assert not worker.grants


def test_a_tokenizer_python_holds_is_charged_to_the_call_that_loads_it_and_to_no_other(worker):
    """The MiniMax H3 encoder's tokenizer is a Python object. The call that has to load
    it counts its bytes as the caller's own; a call that finds it resident pins it and
    counts nothing. Neither call names it among the weights the runtime holds."""
    planner, invocation, _, declared = _minimax_encode()
    clip = invocation.inputs["clip"].resolve()
    assert clip.tokenizer_size > 0
    with _managed_call(planner, invocation):
        (missed,) = worker.grants
        assert (missed.weights, missed.call["extra"]) == ([declared], clip.tokenizer_size)
        obtain_resident(clip.tokenizer_key, object, ram_bytes=lambda _: clip.tokenizer_size)
    with _managed_call(planner, invocation):
        hit = worker.grants[-1]
        assert (hit.weights, hit.call["extra"]) == ([declared], 0)


_AV = ("video", "audio")
_STREAMS = {"video": [1, 24, 7, 30, 52], "audio": [1, 32, 2, 11]}


@pytest.mark.parametrize(
    ("streams", "latent", "told"),
    [
        ((), _IMAGE, [1, 16, 96, 128]),
        # A latent of several streams is named by the shapes of the streams its model
        # samples, whatever else its metadata carries.
        (_AV, {"stream_shapes": _STREAMS, "storage_bytes": 4}, _STREAMS),
        (_AV, {"stream_shapes": {**_STREAMS, "depth": [1]}, "shape": [9]}, _STREAMS),
    ],
    ids=["image", "streams", "streams_only"],
)
def test_a_sampling_call_names_the_schedule_and_latent_the_runtime_holds_it_to(
    worker, streams, latent, told
):
    call = _sampling(1.0, _FLUX, None, latent, streams)
    with _managed_call(native_memory.plan_reservations, call):
        (grant,) = worker.grants
        assert grant.call["latent"] == told
        assert grant.call["schedule"] == (4, "euler")


@pytest.mark.parametrize(
    ("streams", "latent"),
    [
        ((), {}),
        ((), {"storage_bytes": 4}),
        ((), {"stream_shapes": _STREAMS}),
        (_AV, {"shape": [1, 16, 96, 128]}),
        (_AV, {"stream_shapes": {"video": _STREAMS["video"]}}),
    ],
    ids=["nothing", "a_size", "streams_for_an_image", "an_image_for_streams", "one_stream"],
)
def test_a_sampling_call_whose_latent_has_no_shape_is_refused_before_admission(
    worker, streams, latent
):
    call = _sampling(1.0, _FLUX, None, latent, streams)
    with (
        pytest.raises(ValueError, match="Missing native latent shapes"),
        _managed_call(native_memory.plan_reservations, call),
    ):
        pass
    assert not worker.grants


@pytest.mark.parametrize(
    "factory",
    [
        flux.NativeFluxModel,
        wan.NativeWanModel,
        qwen.NativeQwenImageModel,
        lambda asset: minimax._Model(asset, 1, False),
    ],
)
def test_attention_is_independent_of_placement_and_survives_placement_bypass(factory, monkeypatch):
    base = factory(LocalAssetRef("model", "model", 1, "model"))

    def attention(model):
        result = ModelAttention.execute(
            model=model,
            schedule="hybrid",
            method="sage_int8_fp8",
            exact_start=10,
            exact_end=15,
            policy="require",
            sparse="sol_sparse",
            dense_blocks="0,74-75",
        )["MODEL"]
        assert isinstance(
            result,
            (flux.NativeFluxModel, wan.NativeWanModel, qwen.NativeQwenImageModel, minimax._Model),
        )
        return result

    def placed(model):
        result = ExecutionPreferences.execute(model=model, strategy="single")["MODEL"]
        assert isinstance(
            result,
            (flux.NativeFluxModel, wan.NativeWanModel, qwen.NativeQwenImageModel, minimax._Model),
        )
        return result

    monkeypatch.delenv("DINKSTER_DEVICE_HINTS", raising=False)
    scheduled = attention(base)
    assert placed(scheduled) == attention(placed(base))
    assert placed(scheduled).strategy != base.strategy
    assert placed(scheduled).attention_schedule == scheduled.attention_schedule
    monkeypatch.setenv("DINKSTER_DEVICE_HINTS", "off")
    assert attention(base) == scheduled
    assert base.attention_schedule is None
    assert scheduled.attention_schedule is not None
    plan = json.loads(scheduled.attention_schedule)
    assert plan["require"] and plan["dense"] == "auto_exact"
    assert plan["intervals"] == [
        {"start": 100, "end": 850, "method": "sage_int8_fp8", "blocks": []}
    ]
    assert plan["sparse"]["dense_blocks"] == [0, 74, 75]


def test_model_sampling_sd3_gives_a_native_model_its_shift_without_patching_it():
    """A native model has no Python sampling object to patch. The node hands it the shift,
    which its sampler passes to the runtime, and leaves the model it was given as it was."""
    model = wan.NativeWanModel(LocalAssetRef("wan", "wan", 1, "wan"))
    shifted = ModelSamplingSD3.execute(model=model, shift=5.0)["MODEL"]
    assert isinstance(shifted, wan.NativeWanModel)
    assert (model.shift, shifted.shift) == (8.0, 5.0)
    assert replace(shifted, shift=8.0) == model


def test_model_sampling_aura_flow_gives_a_native_model_its_shift_and_refuses_velocity():
    """Qwen-Image workflows set the shift with Model Sampling AuraFlow. A native model takes
    it as a number, and has no image-to-image velocity sampling to switch to."""
    model = qwen.NativeQwenImageModel(LocalAssetRef("qwen", "qwen", 1, "qwen"))
    shifted = ModelSamplingAuraFlow.execute(model=model, shift=3.1)["MODEL"]
    assert isinstance(shifted, qwen.NativeQwenImageModel)
    assert (model.shift, shifted.shift) == (None, 3.1)
    assert replace(shifted, shift=None) == model
    with pytest.raises(ValueError, match="flow sampling alone"):
        ModelSamplingAuraFlow.execute(model=model, shift=3.1, sampling="img_to_img_velocity")
