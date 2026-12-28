"""Public interfaces for native model-sampling and model patches."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from dinkster_api.v1 import MODEL_TYPE, NumberWidget, TypeExpr
from dinkster_models import NODES, device_routing, model_advanced

from tests.body_rows import advanced_ids

MODEL_ADVANCED_NODES = (
    model_advanced.ModelSamplingDiscrete,
    model_advanced.ModelSamplingContinuousEDM,
    model_advanced.ModelSamplingContinuousV,
    model_advanced.ModelSamplingStableCascade,
    model_advanced.ModelSamplingSD3,
    model_advanced.ModelSamplingAuraFlow,
    model_advanced.ModelSamplingFlux,
    model_advanced.ModelNoiseScale,
    model_advanced.RescaleCFG,
    model_advanced.ModelComputeDtype,
    model_advanced.ModelAttentionBackend,
)
DEVICE_ROUTING_NODES = (
    device_routing.MultiGPUWorkUnits,
    device_routing.SelectModelDevice,
    device_routing.SelectCLIPDevice,
    device_routing.SelectVAEDevice,
)


def test_advanced_model_patch_interfaces() -> None:
    # Named classes below, F bc5f880d, define_schema() without inputs.
    # MODEL uses the canonical native public identity.
    expected = {
        "dinkster.models.model_sampling_discrete": ("model", "sampling"),
        "dinkster.models.model_sampling_continuous_edm": ("model", "sampling"),
        "dinkster.models.model_sampling_continuous_v": ("model", "sampling"),
        "dinkster.models.model_sampling_stable_cascade": ("model", "shift"),
        "dinkster.models.model_sampling_sd3": ("model", "shift"),
        "dinkster.models.model_sampling_aura_flow": ("model", "shift"),
        "dinkster.models.model_sampling_flux": ("model", "width", "height"),
        "dinkster.models.model_noise_scale": ("model", "noise_scale"),
        "dinkster.models.rescale_cfg": ("model", "multiplier"),
        "dinkster.models.model_compute_dtype": ("model",),
        "dinkster.models.model_attention_backend": ("model", "attention"),
    }
    advanced = {
        "dinkster.models.model_sampling_discrete": ("zsnr",),
        "dinkster.models.model_sampling_continuous_edm": ("sigma_max", "sigma_min"),
        "dinkster.models.model_sampling_continuous_v": ("sigma_max", "sigma_min"),
        "dinkster.models.model_sampling_aura_flow": ("sampling",),
        "dinkster.models.model_sampling_flux": ("max_shift", "base_shift"),
        "dinkster.models.model_compute_dtype": ("dtype",),
    }
    assert {node.define_schema().node_type for node in MODEL_ADVANCED_NODES} == set(expected)
    for node in MODEL_ADVANCED_NODES:
        assert node in NODES
        schema = node.define_schema()
        shown = advanced.get(schema.node_type, ())
        assert tuple(item.id for item in schema.inputs) == (*expected[schema.node_type], *shown)
        assert advanced_ids(schema.body) == shown
        assert schema.inputs[0].type == TypeExpr.concrete(MODEL_TYPE)
        assert [(item.id, item.type) for item in schema.outputs] == [
            ("MODEL", TypeExpr.concrete(MODEL_TYPE))
        ]
        if schema.node_type in (
            "dinkster.models.model_sampling_continuous_edm",
            "dinkster.models.model_sampling_continuous_v",
        ):
            for item in schema.inputs[2:]:
                assert item.widget == NumberWidget(min=0.0, max=1000.0, step=0.001)
    aura = next(node for node in MODEL_ADVANCED_NODES if node.__name__ == "ModelSamplingAuraFlow")
    assert not aura.define_schema().inputs[-1].required
    attention = MODEL_ADVANCED_NODES[-1].define_schema()
    assert attention.outputs[0].label == "model"


def test_device_routing_required_inputs_and_cold_discovery() -> None:
    expected = {
        "dinkster.models.multi_gpu_work_units": ("model", "max_gpus"),
        "dinkster.models.select_model_device": ("model", "device"),
        "dinkster.models.select_clip_device": (
            "clip",
            "strategy",
            "device",
            "policy",
            "gpu_count",
            "max_gpus",
        ),
        "dinkster.models.select_vae_device": (
            "vae",
            "strategy",
            "device",
            "policy",
            "gpu_count",
            "max_gpus",
        ),
    }
    assert {node.schema().node_type for node in DEVICE_ROUTING_NODES} == set(expected)
    for node in DEVICE_ROUTING_NODES:
        assert node in NODES
        schema = node.schema()
        assert tuple(item.id for item in schema.inputs) == expected[schema.node_type]
        assert all(item.required for item in schema.inputs)
        assert len(schema.outputs) == 1
        assert schema.inputs[0].type == schema.outputs[0].type


def test_disabled_device_hints_pass_through_without_loading_a_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DINKSTER_DEVICE_HINTS", "off")
    value = SimpleNamespace(clone=None, cached_patcher_init=True)
    assert device_routing.MultiGPUWorkUnits.execute(model=value)["MODEL"] is value
    assert device_routing.SelectModelDevice.execute(model=value, device="gpu:1")["MODEL"] is value
    assert device_routing.SelectCLIPDevice.execute(clip=value, device="cpu")["CLIP"] is value
    assert device_routing.SelectVAEDevice.execute(vae=value, device="gpu:1")["VAE"] is value
    with pytest.raises(ValueError, match="disabled"):
        device_routing.ExecutionPreferences.execute(model=value, strategy="ring", policy="require")
    with pytest.raises(ValueError, match="disabled"):
        device_routing.SelectCLIPDevice.execute(clip=value, strategy="tp", gpu_count="exact")
    with pytest.raises(ValueError, match="disabled"):
        device_routing.SelectVAEDevice.execute(vae=value, strategy="batch", policy="require")


def test_automatic_clip_device_can_pin_and_release_a_native_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinkster_api.v1 import LocalAssetRef
    from dinkster_pack_helpers import native_ranks
    from dinkster_qwen.native import NativeQwenImageClip

    monkeypatch.setenv("DINKSTER_DEVICE_HINTS", "on")
    runtime = SimpleNamespace(cuda_visible_device_count=lambda: 2)
    monkeypatch.setattr(native_ranks, "native_runtime", lambda: runtime)
    clip = NativeQwenImageClip(LocalAssetRef("text", "text", 1, "text"))
    select = device_routing.SelectCLIPDevice.execute
    pinned = select(clip=clip, device="gpu:1")["CLIP"]
    assert isinstance(pinned, NativeQwenImageClip)
    assert pinned.execution.device == 1
    automatic = select(clip=pinned, gpu_count="exact", max_gpus=3)["CLIP"]
    assert isinstance(automatic, NativeQwenImageClip)
    assert automatic.execution.device is None
    assert automatic.execution.devices == 2
    assert automatic.execution.strategy == "auto"
    assert clip.execution.layout([]).devices == (0,)


def test_vae_target_can_shrink_only_when_preferred(monkeypatch: pytest.MonkeyPatch) -> None:
    from dinkster_api.v1 import LocalAssetRef
    from dinkster_pack_helpers import native_ranks
    from dinkster_pack_helpers.native_memory import native_pool
    from dinkster_pack_helpers.native_stages import NativeWanVae

    monkeypatch.setenv("DINKSTER_DEVICE_HINTS", "on")
    monkeypatch.setattr(native_ranks, "reserved_devices", lambda: (0, 1, 2))
    monkeypatch.setattr(native_pool, "device_limit", lambda i: int(i != 1))
    vae = NativeWanVae(LocalAssetRef("vae", "vae", 1, "vae"), 16, 8)
    select = device_routing.SelectVAEDevice.execute
    with pytest.raises(ValueError, match="does not support"):
        select(vae=vae, strategy="chunks", policy="require")
    for policy in ("prefer", "require"):
        routed = select(vae=vae, strategy="batch", policy=policy, gpu_count="exact", max_gpus=3)
        selected = routed["VAE"]
        assert isinstance(selected, NativeWanVae)
        placement = selected.vae_placement
        if policy == "prefer":
            assert placement.granted() == (0, 2)
        else:
            with pytest.raises(MemoryError, match="received memory"):
                placement.granted()


def test_attention_schema_discovery_never_requests_torch_or_inference() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _COLD_ATTENTION],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_attention_backend_resolves_pytorch_only_when_executing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = SimpleNamespace(initialized=False)
    pytorch = object()
    runtime = SimpleNamespace(
        get_attention_function=lambda name, default=None: pytorch if name == "pytorch" else default
    )

    def initialize() -> None:
        state.initialized = True

    def load(name: str) -> object:
        assert name == "dinkster_inference.ldm.modules.attention"
        assert state.initialized
        return runtime

    monkeypatch.setattr(device_routing, "importlib", SimpleNamespace(import_module=load))
    monkeypatch.setattr(device_routing, "initialize_inference_process", initialize)
    clone = SimpleNamespace(attention=None)
    clone.set_model_optimized_attention = lambda callback: setattr(clone, "attention", callback)
    original = SimpleNamespace(attention=None, clone=lambda: clone)
    model_advanced.ModelAttentionBackend.schema()
    assert not state.initialized
    result = model_advanced.ModelAttentionBackend.execute(
        model=original, attention="pytorch attention"
    )["MODEL"]
    assert result is clone
    assert clone.attention is pytorch
    assert original.attention is None


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("attention", ["comfy kitchen attention", "unknown"])
def test_portable_attention_uses_available_backend_or_pytorch_fallback(
    monkeypatch: pytest.MonkeyPatch, available: bool, attention: str
) -> None:
    pytorch, kitchen = object(), object()
    functions = {"pytorch": pytorch}
    if available:
        functions["comfy_kitchen_int8"] = kitchen
    runtime = SimpleNamespace(
        get_attention_function=lambda name, default=None: functions.get(name, default)
    )
    monkeypatch.setattr(device_routing, "initialize_inference_process", lambda: None)
    monkeypatch.setattr(
        device_routing, "importlib", SimpleNamespace(import_module=lambda name: runtime)
    )
    clone = SimpleNamespace(attention=None)
    clone.set_model_optimized_attention = lambda callback: setattr(clone, "attention", callback)
    original = SimpleNamespace(attention=None, clone=lambda: clone)
    result = model_advanced.ModelAttentionBackend.execute(model=original, attention=attention)[
        "MODEL"
    ]
    assert result is clone
    assert clone.attention is (
        kitchen if available and attention == "comfy kitchen attention" else pytorch
    )
    assert original.attention is None


@pytest.mark.parametrize("manual", [False, True])
def test_python_weight_settings_reach_placement_without_native_runtime(
    monkeypatch: pytest.MonkeyPatch, manual: bool
) -> None:
    first, second = ("cuda", 1), ("cuda", 0)

    class Device(tuple):
        type = "cuda"

    primary, extra = Device(first), Device(second)
    original = SimpleNamespace(cached_patcher_init=True, is_dynamic=lambda: True)
    original.load_device = primary
    copies = [SimpleNamespace(load_device=extra)]
    routed = SimpleNamespace(load_device=primary, get_additional_models_with_key=lambda key: copies)
    placed = object()

    def clone(model: object, count: int, *, reuse_loaded: bool) -> object:
        assert model is original and count == 2 and reuse_loaded
        return routed

    def place(model: object, *, shares: tuple[int, ...] | None) -> tuple[object, object]:
        assert model is routed
        assert shares == ((65, 35) if manual else None)
        return placed, object()

    modules = {
        "dinkster_inference.model_management": SimpleNamespace(
            get_all_torch_devices=lambda **kwargs: [primary, extra]
        ),
        "dinkster_inference.multigpu": SimpleNamespace(create_multigpu_deepclones=clone),
        "dinkster_inference.block_placement": SimpleNamespace(
            place_blocks=place, PlacementRefused=RuntimeError
        ),
    }
    monkeypatch.setattr(device_routing, "initialize_inference_process", lambda: None)
    monkeypatch.setattr(
        device_routing, "importlib", SimpleNamespace(import_module=modules.__getitem__)
    )
    assert device_routing.ExecutionPreferences.execute(model=original)["MODEL"] is original
    result = device_routing.ExecutionPreferences.execute(
        model=original,
        backend="python",
        strategy="weights",
        gpu_count="exact",
        max_gpus=2,
        policy="require",
        placement="manual" if manual else "auto",
        first_share=65,
    )
    assert result["MODEL"] is placed
    copies.clear()
    with pytest.raises(RuntimeError, match="distinct GPU devices"):
        device_routing.ExecutionPreferences.execute(
            model=original, strategy="weights", gpu_count="limit", max_gpus=2
        )


_COLD_ATTENTION = """
import importlib.abc
import sys

class NoTensorRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'dinkster_inference'}:
            raise AssertionError('cold discovery requested ' + fullname)

sys.meta_path.insert(0, NoTensorRuntime())
from dinkster_models.model_advanced import ModelAttentionBackend
from dinkster_models.device_routing import (
    MultiGPUWorkUnits, SelectModelDevice, SelectCLIPDevice, SelectVAEDevice, device_choices,
)
from dinkster_schema import schema_to_wire

for node in (MultiGPUWorkUnits, SelectModelDevice, SelectCLIPDevice, SelectVAEDevice):
    assert node.define_schema()
assert all(callable(provider) for provider in device_choices().values())
schema = schema_to_wire(ModelAttentionBackend.schema())
assert schema
widget = ModelAttentionBackend.schema().inputs[1].widget
# A host without the inference runtime retains both portable choices.
assert widget.options == ('pytorch attention', 'comfy kitchen attention')
assert not widget.remote_route
assert not any(name.split('.')[0] in {'torch', 'dinkster_inference'} for name in sys.modules)
"""
