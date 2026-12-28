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


def test_clip_device_selection_encodes_with_the_retargeted_model(monkeypatch) -> None:
    source_model = SimpleNamespace(encode=lambda: "source encoder")
    target_model = SimpleNamespace(encode=lambda: "routed encoder")
    target_patcher = SimpleNamespace(model=target_model, load_device="gpu:1", offload_device="cpu")
    source_patcher = SimpleNamespace(
        model=source_model,
        load_device="gpu:0",
        offload_device="cpu",
        deepclone_multigpu=lambda **_: target_patcher,
    )
    original = SimpleNamespace(patcher=source_patcher, cond_stage_model=source_model)
    original.clone = lambda: SimpleNamespace(patcher=source_patcher, cond_stage_model=source_model)
    monkeypatch.setattr(
        device_routing,
        "_model_management",
        lambda: SimpleNamespace(resolve_gpu_device_option=lambda _: "gpu:1"),
    )
    routed = device_routing.SelectCLIPDevice.execute(clip=original, device="gpu:1")["CLIP"]
    assert isinstance(routed, SimpleNamespace)
    assert routed.cond_stage_model.encode() == "routed encoder"
    assert routed.cond_stage_model is routed.patcher.model
    assert original.cond_stage_model.encode() == "source encoder"
    assert original.patcher.load_device == "gpu:0"


@pytest.mark.parametrize("device", ["default", "gpu:2"])
@pytest.mark.parametrize(
    ("node", "port", "strategy", "encoded"),
    [
        (device_routing.SelectCLIPDevice, "CLIP", "layer_ranges", "exact:3:layer_ranges"),
        (device_routing.SelectVAEDevice, "VAE", "batch", "batch"),
        (device_routing.SelectVAEDevice, "VAE", "spatial", "spatial"),
    ],
)
def test_automatic_selection_clears_only_its_branch_split(
    monkeypatch, device, node, port, strategy, encoded
) -> None:
    def branch(strategy="auto", max_gpus=None):
        patcher = SimpleNamespace(
            model=SimpleNamespace(),
            load_device="gpu:0",
            offload_device="cpu",
            deepclone_multigpu=lambda new_load_device: SimpleNamespace(
                model=SimpleNamespace(), load_device=new_load_device, offload_device="cpu"
            ),
        )
        value = SimpleNamespace(patcher=patcher, preferences=(strategy, max_gpus))
        value.clone = lambda: branch(strategy, max_gpus)
        value.with_execution_preferences = lambda **preferences: branch(
            preferences["strategy"], preferences["max_gpus"]
        )
        return value

    monkeypatch.setattr(
        device_routing,
        "_model_management",
        lambda: SimpleNamespace(
            resolve_gpu_device_option=lambda choice: None if choice == "default" else choice,
            vae_offload_device=lambda: "cpu",
        ),
    )
    original = branch()
    split = node.execute(
        **{port.lower(): original}, strategy=strategy, gpu_count="exact", max_gpus=3
    )[port]
    automatic = node.execute(**{port.lower(): split}, device=device)[port]
    assert isinstance(split, SimpleNamespace) and isinstance(automatic, SimpleNamespace)
    assert automatic.preferences == ("auto", None)
    assert automatic.patcher.load_device == ("gpu:0" if device == "default" else device)
    assert split.preferences == (encoded, 3)
    assert original.preferences == ("auto", None)
    monkeypatch.setenv("DINKSTER_DEVICE_HINTS", "off")
    assert node.execute(**{port.lower(): split})[port] is split


@pytest.mark.parametrize(
    ("node", "port", "strategy"),
    [
        (device_routing.ExecutionPreferences, "MODEL", "ring"),
        (device_routing.SelectCLIPDevice, "CLIP", "layer_ranges"),
        (device_routing.SelectCLIPDevice, "CLIP", "tp"),
        (device_routing.SelectVAEDevice, "VAE", "spatial"),
        (device_routing.SelectVAEDevice, "VAE", "chunks"),
    ],
)
def test_preference_count_contract_and_branch_independence(node, port, strategy) -> None:
    value = SimpleNamespace(with_execution_preferences=lambda **preferences: preferences)
    automatic = node.execute(**{port.lower(): value}, strategy=strategy)[port]
    limited = node.execute(
        **{port.lower(): value}, strategy=strategy, gpu_count="limit", max_gpus=3
    )[port]
    required_limited = node.execute(
        **{port.lower(): value}, strategy=strategy, policy="require", gpu_count="limit", max_gpus=3
    )[port]
    target = node.execute(
        **{port.lower(): value}, strategy=strategy, gpu_count="exact", max_gpus=3
    )[port]
    required = node.execute(
        **{port.lower(): value}, strategy=strategy, policy="require", gpu_count="exact", max_gpus=3
    )[port]
    assert automatic["max_gpus"] is None
    assert automatic["strategy"] == strategy
    assert limited["max_gpus"] == 3
    assert limited["strategy"] == strategy
    assert required_limited["max_gpus"] == 3
    assert required_limited["strategy"] == f"require:{strategy}"
    assert target["strategy"] == (strategy if port == "VAE" else f"exact:3:{strategy}")
    assert required["strategy"] == f"exact:3:require:{strategy}"
    assert automatic["strategy"] == strategy
    assert vars(value).keys() == {"with_execution_preferences"}


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize(
    ("node", "port", "strategy"),
    [
        (device_routing.ExecutionPreferences, "MODEL", "window"),
        (device_routing.ExecutionPreferences, "MODEL", "guidance"),
        (device_routing.SelectCLIPDevice, "CLIP", "layer_ranges"),
        (device_routing.SelectCLIPDevice, "CLIP", "pp"),
        (device_routing.SelectVAEDevice, "VAE", "batch"),
        (device_routing.SelectVAEDevice, "VAE", "spatial"),
    ],
)
def test_unsupported_preferences_explain_fallback_or_refuse(
    monkeypatch, caplog, disabled, node, port, strategy
) -> None:
    monkeypatch.setenv("DINKSTER_DEVICE_HINTS", "off" if disabled else "on")
    value = SimpleNamespace(with_execution_preferences=None)
    if disabled:
        value.with_execution_preferences = lambda **_: pytest.fail("disabled preferences executed")
    caplog.set_level("INFO")
    assert node.execute(**{port.lower(): value}, strategy=strategy)[port] is value
    assert caplog.records
    with pytest.raises(ValueError, match="disabled|cannot enforce"):
        node.execute(**{port.lower(): value}, strategy=strategy, policy="require")
    if port != "VAE":
        with pytest.raises(ValueError, match="disabled|cannot enforce"):
            node.execute(**{port.lower(): value}, strategy=strategy, gpu_count="exact")
    else:
        assert (
            node.execute(vae=value, strategy=strategy, gpu_count="exact", max_gpus=3)[port] is value
        )


def test_manual_weight_shares_and_hidden_controls() -> None:
    value = SimpleNamespace(with_execution_preferences=lambda **preferences: preferences)
    execute = device_routing.ExecutionPreferences.execute
    assert execute(
        model=value,
        strategy="weights",
        policy="require",
        gpu_count="exact",
        placement="manual",
        first_share=65,
    )["MODEL"] == {"strategy": "exact:2:require:weights:65,35", "max_gpus": 2, "attention": None}
    assert execute(
        model=value,
        strategy="weights",
        gpu_count="exact",
        max_gpus=3,
        placement="manual",
        shares="60, 25, 15",
    )["MODEL"] == {"strategy": "exact:3:weights:60,25,15", "max_gpus": 3, "attention": None}
    with pytest.raises(ValueError, match="3 positive integer"):
        execute(
            model=value,
            strategy="weights",
            gpu_count="exact",
            max_gpus=3,
            placement="manual",
            shares="60,0,40",
        )
    assert execute(
        model=value,
        strategy="single",
        policy="require",
        gpu_count="exact",
        max_gpus=9,
        placement="manual",
        shares="invalid",
    )["MODEL"] == {"strategy": "exact:1:auto", "max_gpus": 1, "attention": None}
    assert execute(
        model=value,
        strategy="ring",
        allow_approximate=False,
        attention="comfy_kitchen_int8",
        transfer="fp8",
    )["MODEL"] == {"strategy": "ring", "max_gpus": None, "attention": None}


@pytest.mark.parametrize("count", [1, 9])
def test_vae_target_validates_parallel_count(count) -> None:
    with pytest.raises(ValueError, match="between 2 and 8"):
        device_routing.SelectVAEDevice.execute(
            vae=object(), strategy="batch", gpu_count="exact", max_gpus=count
        )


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


_COLD_ATTENTION = """
import importlib.abc
import sys

class NoTensorRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'dinkster_inference', 'dinkster_runtime'}:
            raise AssertionError('cold discovery requested ' + fullname)

sys.meta_path.insert(0, NoTensorRuntime())
from dinkster_models.model_advanced import ModelAttentionBackend
from dinkster_models.device_routing import (
    ExecutionPreferences, MultiGPUWorkUnits, SelectModelDevice, SelectCLIPDevice,
    SelectVAEDevice, device_choices,
)
from dinkster_schema import schema_to_wire

for node in (ExecutionPreferences, MultiGPUWorkUnits, SelectModelDevice,
             SelectCLIPDevice, SelectVAEDevice):
    assert schema_to_wire(node.define_schema())
assert all(callable(provider) for provider in device_choices().values())
schema = schema_to_wire(ModelAttentionBackend.schema())
assert schema
widget = ModelAttentionBackend.schema().inputs[1].widget
# A host without the inference runtime retains both portable choices.
assert widget.options == ('pytorch attention', 'comfy kitchen attention')
assert not widget.remote_route
assert not any(name.split('.')[0] in {'torch', 'dinkster_inference'} for name in sys.modules)
"""
