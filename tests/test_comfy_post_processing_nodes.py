"""Post-processing nodes keep their source schemas and CPU behavior."""

from __future__ import annotations

from typing import Any, cast

import pytest
from dinkster_api.v1 import (
    Record,
    schema_to_wire,
)
from dinkster_image import NODES as IMAGE_NODES
from dinkster_image.ported.post_processing import (
    ColorTransfer,
)


def _wire(node: type[Any]) -> dict[str, Any]:
    return cast("dict[str, Any]", schema_to_wire(node.schema()))


def test_post_processing_schemas_use_exact_core_ids_and_dynamic_interfaces() -> None:
    nodes = (ColorTransfer,)
    assert all(node in IMAGE_NODES for node in nodes)
    schemas = {node.schema().node_type: _wire(node) for node in nodes}
    assert tuple(schemas) == ("dinkster.image.color_transfer",)
    color = schemas["dinkster.image.color_transfer"]
    assert [item["id"] for item in color["body"]] == [
        "image_target",
        "image_ref",
        "method",
        "source_stats",
        "strength",
        "image",
    ]
    assert [option["key"] for option in color["body"][3]["options"]] == [
        "per_frame",
        "uniform",
        "target_frame",
    ]


def test_color_transfer_identity_strength_does_not_materialize_the_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = object()
    monkeypatch.setattr(
        "dinkster_image.ported.post_processing.materialize_image", lambda value: value
    )
    assert (
        ColorTransfer.execute(
            image_target=target,
            image_ref=None,
            method="histogram",
            source_stats=Record("per_frame", {}),
            strength=0.0,
        )["image"]
        is target
    )
