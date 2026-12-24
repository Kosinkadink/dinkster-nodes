"""Static model layouts from the first frame of a regions value."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from dinkster_api.v1 import (
    MappingSource,
    NodeSchema,
    Regions,
    with_identity_replacement,
)


def layout_elements(regions: Regions) -> list[dict[str, object]]:
    if regions.image_size is None:
        raise ValueError("Regions need a frame size to position boxes in the prompt.")
    height, width = regions.image_size
    elements: list[dict[str, object]] = []
    for item in regions.frames[0] if regions.frames else ():
        box = item.box
        x, y = box.x / width, box.y / height
        w, h = box.width / width, box.height / height
        ymin, xmin, ymax, xmax = (
            max(0, min(1000, round(value * 1000))) for value in (y, x, y + h, x + w)
        )
        text = item.properties.get("text", "")
        element: dict[str, object] = {
            "type": "text" if isinstance(text, str) and text else "obj",
            "bbox": [min(ymin, ymax), min(xmin, xmax), max(ymin, ymax), max(xmin, xmax)],
        }
        if element["type"] == "text":
            element["text"] = text
        element["desc"] = item.label or ""
        colors = item.properties.get("colors", ())
        if isinstance(colors, tuple):
            palette = [
                color.upper()
                for color in cast("tuple[object, ...]", colors)
                if isinstance(color, str) and color
            ]
            if palette:
                element["color_palette"] = palette[:5]
        elements.append(element)
    return elements


def with_layout_prompt_replacement(schema: NodeSchema, source_type: str) -> NodeSchema:
    """Keep the predecessor's element wire connected to the regions input."""
    declared = with_identity_replacement(schema, source_type)
    return replace(
        declared,
        replacements=tuple(
            replace(
                rule,
                cases=tuple(
                    replace(
                        case,
                        inputs=tuple(
                            (name, MappingSource.copy("element") if name == "regions" else source)
                            for name, source in case.inputs
                        ),
                    )
                    for case in rule.cases
                ),
            )
            for rule in declared.replacements
        ),
    )
