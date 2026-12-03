from __future__ import annotations

import pytest
from dinkster_image.compositor import CreateLayeredImage
from dinkster_image.glsl import GlslShader
from dinkster_image.layer_document import EditLayers, FlattenLayers
from dinkster_image.layer_io import LoadLayers
from dinkster_schema import Node
from dinkster_utilities.curve_editor import CurveEditor


@pytest.mark.parametrize(
    ("node", "role"),
    [
        (CurveEditor, "curve"),
        (CreateLayeredImage, "compositor"),
        (GlslShader, "glsl"),
        (FlattenLayers, "layers-flatten"),
        (EditLayers, "layers-edit"),
        (LoadLayers, "layers-load"),
    ],
)
def test_editor_capabilities_are_declared_by_schema(node: type[Node], role: str) -> None:
    assert node.schema().editor_role == role
