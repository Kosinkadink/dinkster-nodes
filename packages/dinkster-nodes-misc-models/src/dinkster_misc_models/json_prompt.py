"""Structured Ideogram prompts using regions and color inputs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    COLOR_TYPE,
    JSON_TYPE,
    REGION_TYPE,
    Choice,
    Input,
    Node,
    NodeSchema,
    Option,
    Output,
    Record,
    Regions,
    StringWidget,
    TypeExpr,
)
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.layout_prompt import layout_elements, with_layout_prompt_replacement


class BuildJsonPromptIdeogram(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.build_json_prompt_ideogram",
            display_name="Build JSON Prompt (Ideogram)",
            category="text",
            description="Build a JSON prompt for the Ideogram 4 model.",
            body=(
                Input("regions", TypeExpr.concrete(REGION_TYPE)),
                Input(
                    "high_level_description",
                    _STRING,
                    default="",
                    widget=StringWidget(multiline=True),
                ),
                Input("background", _STRING, default="", widget=StringWidget(multiline=True)),
                Choice(
                    "style",
                    options=(
                        Option("none"),
                        Option(
                            "photo",
                            rows=(
                                Input(
                                    "photo",
                                    _STRING,
                                    default="",
                                    widget=StringWidget(multiline=False),
                                ),
                            ),
                        ),
                        Option(
                            "art_style",
                            rows=(
                                Input(
                                    "art_style",
                                    _STRING,
                                    default="",
                                    widget=StringWidget(multiline=False),
                                ),
                            ),
                        ),
                    ),
                ),
                Input("aesthetics", _STRING, default="", widget=StringWidget(multiline=False)),
                Input("lighting", _STRING, default="", widget=StringWidget(multiline=False)),
                Input("medium", _STRING, default="", widget=StringWidget(multiline=False)),
                Input("color_palette", TypeExpr.list_of(TypeExpr.concrete(COLOR_TYPE)), default=[]),
                Output("prompt", TypeExpr.concrete(JSON_TYPE), label="prompt"),
            ),
        )
        return with_layout_prompt_replacement(schema, "BuildJsonPromptIdeogram")

    @classmethod
    def execute(
        cls,
        *,
        regions: Regions,
        style: Record,
        high_level_description: str = "",
        background: str = "",
        aesthetics: str = "",
        lighting: str = "",
        medium: str = "",
        color_palette: Any = None,
    ) -> Mapping[str, object]:
        colors: Any = color_palette or []
        if isinstance(colors, dict):
            colors = cast("dict[object, Any]", colors).values()
        palette = [
            color.upper()
            for color in cast("Iterable[Any]", colors)
            if isinstance(color, str) and color
        ]
        caption: dict[str, Any] = {}
        if high_level_description.strip():
            caption["high_level_description"] = high_level_description
        if style.key != "none":
            description: dict[str, Any] = {"aesthetics": aesthetics, "lighting": lighting}
            if style.key == "photo":
                description["photo"] = style.get("photo", "")
                description["medium"] = medium
            else:
                description["medium"] = medium
                description["art_style"] = style.get("art_style", "")
            if palette:
                description["color_palette"] = palette
            caption["style_description"] = description
        caption["compositional_deconstruction"] = {
            "background": background,
            "elements": layout_elements(regions),
        }
        return cls.outputs(prompt=caption)
