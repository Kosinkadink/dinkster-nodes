"""Execution settings preserve placement policy without requiring a native runtime."""

from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest
from dinkster_models import weight_routing
from dinkster_models.device_routing import ExecutionPreferences


class Device(NamedTuple):
    type: str
    ordinal: int


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    devices = [Device("cuda", index) for index in range(3)]
    model = SimpleNamespace(
        load_device=devices[1],
        cached_patcher_init=True,
        is_dynamic=lambda: True,
        model_options={},
        get_wrappers=lambda *args: [],
    )
    state = SimpleNamespace(
        model=model, devices=devices, duplicate=False, failure=None, missing=False
    )

    class PlacementRefused(RuntimeError):
        pass

    def clones(value: object, count: int, **kwargs: object) -> SimpleNamespace:
        peers = [device for device in state.devices if device != model.load_device][: count - 1]
        if state.duplicate:
            peers.append(peers[0])
        return SimpleNamespace(
            load_device=model.load_device,
            get_additional_models_with_key=lambda key: [
                SimpleNamespace(load_device=device, is_multigpu_base_clone=True) for device in peers
            ],
        )

    def place(value: Any, *, shares: tuple[int, ...] | None) -> tuple[object, object]:
        if state.failure == "unsupported":
            raise PlacementRefused("Unsupported model family")
        if state.failure == "unexpected":
            raise RuntimeError("Broken placement implementation")
        devices = [
            value.load_device,
            *(peer.load_device for peer in value.get_additional_models_with_key("multigpu")),
        ]
        return SimpleNamespace(placed=True, shares=shares, devices=devices), object()

    modules = {
        "dinkster_inference.block_placement": SimpleNamespace(
            place_blocks=place, PlacementRefused=PlacementRefused
        ),
        "dinkster_inference.patcher_extension": SimpleNamespace(
            WrappersMP=SimpleNamespace(PREPARE_SAMPLING="prepare_sampling")
        ),
        "dinkster_inference.model_management": SimpleNamespace(
            get_all_torch_devices=lambda **kwargs: state.devices
        ),
        "dinkster_inference.multigpu": SimpleNamespace(create_multigpu_deepclones=clones),
    }

    def load(name: str) -> object:
        if state.missing and name == "dinkster_inference.block_placement":
            raise ModuleNotFoundError("No placement module", name=name)
        return modules[name]

    monkeypatch.setattr(weight_routing, "initialize_inference_process", lambda: None)
    monkeypatch.setattr(weight_routing, "importlib", SimpleNamespace(import_module=load))
    return state


@pytest.mark.parametrize(
    ("scenario", "policy", "count", "expected"),
    [
        ("automatic", "prefer", "auto", "placed"),
        ("limit", "prefer", "limit", "placed"),
        ("exact", "prefer", "exact", "placed"),
        ("shares", "require", "exact", "placed"),
        ("unsupported", "prefer", "auto", "fallback"),
        ("unsupported", "require", "auto", "Unsupported model"),
        ("unsupported", "prefer", "exact", "Unsupported model"),
        ("missing", "prefer", "auto", "fallback"),
        ("missing", "require", "auto", "does not support weight placement"),
        ("one_device", "prefer", "auto", "fallback"),
        ("one_device", "require", "auto", "at least two"),
        ("one_device", "prefer", "exact", "exactly 2 GPUs"),
        ("duplicate", "prefer", "auto", "duplicate GPU replicas"),
        ("unexpected", "prefer", "auto", "Broken placement implementation"),
        ("static", "prefer", "auto", "fallback"),
        ("static", "require", "auto", "dynamic model patcher"),
        ("sequence", "prefer", "auto", "cannot combine"),
    ],
)
def test_weight_execution_preserves_policy_and_counts(
    worker: SimpleNamespace,
    caplog: pytest.LogCaptureFixture,
    scenario: str,
    policy: str,
    count: str,
    expected: str,
) -> None:
    if scenario in ("unsupported", "unexpected"):
        worker.failure = scenario
    elif scenario == "one_device":
        worker.devices = [worker.model.load_device]
    elif scenario == "duplicate":
        worker.duplicate = True
    elif scenario == "missing":
        worker.missing = True
    elif scenario == "static":
        worker.model.is_dynamic = lambda: False
    elif scenario == "sequence":
        worker.model.model_options["dinkster_sequence"] = "ring"
    assert ExecutionPreferences.execute(model=worker.model)["MODEL"] is worker.model
    options = dict(
        model=worker.model,
        strategy="weights",
        policy=policy,
        gpu_count=count,
        max_gpus=2,
        placement="manual" if scenario == "shares" else "auto",
        first_share=65,
    )
    if expected not in ("placed", "fallback"):
        with pytest.raises((ValueError, RuntimeError), match=expected):
            ExecutionPreferences.execute(**options)
        assert "keeping existing execution" not in caplog.text
    else:
        result = ExecutionPreferences.execute(**options)["MODEL"]
        if expected == "fallback":
            assert result is worker.model
            assert "Python weight placement unavailable" in caplog.text
            assert "keeping existing execution" in caplog.text
        else:
            assert isinstance(result, SimpleNamespace)
            assert result.placed
            assert result.shares == ((65, 35) if scenario == "shares" else None)
            assert result.devices == [
                Device("cuda", 1),
                Device("cuda", 0),
                *([Device("cuda", 2)] if count == "auto" else []),
            ]


@pytest.mark.parametrize("scenario", ["peers", "alone", "cpu", "placement", "sequence", "disabled"])
def test_single_gpu_is_strict_and_branch_local(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    import torch
    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.patcher_extension import WrappersMP

    device = torch.device("cpu" if scenario == "cpu" else "cuda:1")
    model = ModelPatcher(torch.nn.Linear(2, 3), device, torch.device("cpu"))
    peer = ModelPatcher(torch.nn.Linear(2, 3), torch.device("cuda:0"), torch.device("cpu"))
    if scenario != "alone":
        model.set_additional_models("multigpu", [peer])
        model.model_options["multigpu_clones"] = {peer.load_device: peer}
        model.model_options["multigpu_options"] = {peer.load_device: {"relative_speed": 1.0}}
    if scenario == "placement":
        model.add_wrapper_with_key(WrappersMP.PREPARE_SAMPLING, "block_placement", lambda: None)
    elif scenario == "sequence":
        model.model_options["dinkster_sequence"] = "ring"
    elif scenario == "disabled":
        monkeypatch.setenv("DINKSTER_DEVICE_HINTS", "off")
    assert ExecutionPreferences.execute(model=model)["MODEL"] is model
    if scenario in ("cpu", "placement", "sequence", "disabled"):
        reason = {
            "cpu": "loaded on a GPU",
            "placement": "block placement",
            "sequence": "cannot combine",
            "disabled": "disabled",
        }[scenario]
        with pytest.raises(ValueError, match=reason):
            ExecutionPreferences.execute(model=model, strategy="single")
    else:
        routed = ExecutionPreferences.execute(model=model, strategy="single")["MODEL"]
        assert routed is not model
        assert routed.model is model.model
        assert routed.load_device == device
        assert routed.get_additional_models_with_key("multigpu") == []
        assert "multigpu_clones" not in routed.model_options
        assert "multigpu_options" not in routed.model_options
    assert model.get_additional_models_with_key("multigpu") == (
        [] if scenario == "alone" else [peer]
    )
