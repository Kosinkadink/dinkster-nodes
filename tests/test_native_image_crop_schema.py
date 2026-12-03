"""Schema contract for the native bounding box primitive."""

from __future__ import annotations

from dinkster_api.v1 import (
    BOUNDING_BOX_TYPE,
    CORE_INT,
    schema_from_wire,
    schema_to_wire,
)
from dinkster_utilities.image_crop import PrimitiveBoundingBox

from tests.body_rows import wire_entry

_entry = wire_entry


def test_bounding_box_schema_uses_canonical_type_and_reference_defaults() -> None:
    schema = PrimitiveBoundingBox.schema()
    wire = schema_to_wire(schema)

    assert schema.node_type == "dinkster.utilities.primitive_bounding_box"
    assert schema_from_wire(wire) == schema
    for name, default, minimum in (("x", 0, 0), ("y", 0, 0), ("width", 512, 1), ("height", 512, 1)):
        entry = _entry(wire, name)
        assert entry["type"] == {"kind": "concrete", "types": [CORE_INT]}
        assert entry["required"] is True
        assert entry["default"] == default
        assert entry["widget"] == {"type": "NUMBER", "min": minimum, "max": 16_384}
    assert _entry(wire, "BOUNDING_BOX")["type"] == {
        "kind": "concrete",
        "types": [BOUNDING_BOX_TYPE],
    }
