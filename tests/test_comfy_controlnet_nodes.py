"""ControlNet public schemas and zero-strength behavior without Torch."""

from __future__ import annotations

import tomllib
from pathlib import Path

from dinkster_api.v1 import ComboOption, ComboWidget
from dinkster_conditioning import NODES
from dinkster_conditioning.controlnet import (
    ControlNetApplyAdvanced,
    SetUnionControlNetType,
)


def test_controlnet_schemas_register_the_first_party_ids() -> None:
    assert SetUnionControlNetType in NODES
    manifest = tomllib.loads(
        (
            Path(__file__).resolve().parents[1]
            / "packages/dinkster-nodes-conditioning/dinkster-pack.toml"
        ).read_text()
    )
    assert manifest["pack"]["namespaces"] == ["dinkster.conditioning"]
    expected_ids = {
        ControlNetApplyAdvanced: "dinkster.conditioning.control_net_apply_advanced",
        SetUnionControlNetType: "dinkster.conditioning.set_union_control_net_type",
    }
    for node, node_type in expected_ids.items():
        assert node in NODES
        schema = node.define_schema()
        assert schema.node_type == node_type
        assert schema.category == "model/conditioning/controlnet"
    schema = ControlNetApplyAdvanced.define_schema()
    assert [port.id for port in schema.inputs] == [
        "positive",
        "negative",
        "control_net",
        "image",
        "strength",
        "start_percent",
        "end_percent",
        "vae",
        "source_mask",
        "inpaint_image",
    ]
    assert not schema.inputs[-1].required
    assert [(port.id, port.default) for port in schema.inputs[4:7]] == [
        ("strength", 1.0),
        ("start_percent", 0.0),
        ("end_percent", 1.0),
    ]
    union = SetUnionControlNetType.define_schema().inputs[1].widget
    assert isinstance(union, ComboWidget)
    assert isinstance(union.options, tuple)
    assert [
        option.value if isinstance(option, ComboOption) else option for option in union.options
    ] == [
        "auto",
        "openpose",
        "depth",
        "hed/pidi/scribble/ted",
        "canny/lineart/anime_lineart/mlsd",
        "normal",
        "segment",
        "tile",
        "repaint",
    ]


def test_zero_strength_returns_sources_without_accessing_control_or_image() -> None:
    positive = [["positive", {"control": object(), "strength": 0.7}]]
    negative = [["negative", {"strength": 0.2}]]
    advanced = ControlNetApplyAdvanced.execute(
        positive=positive, negative=negative, control_net=object(), image=object(), strength=0.0
    )
    assert advanced["positive"] is positive
    assert advanced["negative"] is negative
