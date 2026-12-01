"""Native color and resolution utilities from the fixed ComfyUI reference."""

from __future__ import annotations

import math
from collections.abc import Mapping

from dinkster_api.v1 import (
    COLOR_TYPE,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    ColorWidget,
    ComboOption,
    ComboWidget,
    Formula,
    Input,
    MirrorBinding,
    Node,
    NodeSchema,
    Note,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    with_identity_replacement,
)

_ASPECT_RATIOS = {
    "1:1 (Square)": (1, 1),
    "2:3 (Portrait Photo)": (2, 3),
    "3:2 (Photo)": (3, 2),
    "3:4 (Portrait Standard)": (3, 4),
    "4:3 (Standard)": (4, 3),
    "9:16 (Portrait Widescreen)": (9, 16),
    "16:9 (Widescreen)": (16, 9),
    "21:9 (Ultrawide)": (21, 9),
}


def _side_formula(side: int) -> Formula:
    """The width (0) or height (1) execute gives, for local output previews."""
    return Formula(
        f"round(aspect_ratios[aspect_ratio][{side}] * sqrt(megapixels * 1024 * 1024"
        " / (aspect_ratios[aspect_ratio][0] * aspect_ratios[aspect_ratio][1]))"
        " / multiple) * multiple"
    )


_INT = TypeExpr.concrete(CORE_INT)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_COLOR = TypeExpr.concrete(COLOR_TYPE)


class ColorToRGBInt(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.utilities.color_to_rgb_int",
            display_name="Color Picker",
            category="utilities",
            preview_section=False,
            description="Return a color RGB integer value and hexadecimal representation.",
            mirror_bindings={"held_color": MirrorBinding("color")},
            tables={"hex_digits": {digit: value for value, digit in enumerate("0123456789abcdef")}},
            derived={
                "rgb_value": Formula(
                    "sum([hex_digits[lower(held_color[digit + 1])] * 16 ** (5 - digit)"
                    " for digit in range(6)])"
                ),
                "alpha_value": Formula(
                    "(hex_digits[lower(held_color[7])] * 16 + hex_digits[lower(held_color[8])])"
                    " / 255 if len(held_color) == 9 else 1.0"
                ),
                "valid_color": Formula(
                    "len(held_color) in [7, 9] and held_color[0] == '#'"
                    " and known(rgb_value) and known(alpha_value)"
                ),
            },
            body=(
                Input("color", _COLOR, default="#ffffff", widget=ColorWidget(alpha=True)),
                Output("rgb_int", _INT, mirror=Formula("rgb_value if valid_color else 1 / 0")),
                Output(
                    "hex",
                    _COLOR,
                    mirror=Formula(
                        "(join('', [held_color[digit] for digit in range(7)])"
                        " if alpha_value == 1.0 else held_color) if valid_color else 1 / 0"
                    ),
                ),
                Output("alpha", _FLOAT, mirror=Formula("alpha_value if valid_color else 1 / 0")),
            ),
        )
        return with_identity_replacement(schema, "ColorToRGBInt")

    @classmethod
    def execute(cls, *, color: str) -> Mapping[str, object]:
        message = "Color must be in format #RRGGBB or #RRGGBBAA"
        if len(color) not in (7, 9) or color[0] != "#":
            raise ValueError(message)
        try:
            int(color[1:], 16)
        except ValueError:
            raise ValueError(message) from None
        alpha = int(color[7:9], 16) / 255.0 if len(color) == 9 else 1.0
        # The field always arrives with its opacity digits; hex keeps them only when not full.
        hex_color = color[:7] if alpha == 1.0 else color
        color = color[:7]
        try:
            red, green, blue = (int(color[index : index + 2], 16) for index in (1, 3, 5))
        except ValueError:
            # The reference color helper falls back to white after whole-string validation.
            red, green, blue = 255, 255, 255
        return cls.outputs(rgb_int=red * 256 * 256 + green * 256 + blue, hex=hex_color, alpha=alpha)


class ResolutionSelector(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.utilities.resolution_selector",
            display_name="Resolution Selector",
            category="utilities",
            preview_section=False,
            description=(
                "Calculate width and height from aspect ratio and megapixel target. Useful for "
                "setting up Empty Latent Image dimensions."
            ),
            tables={"aspect_ratios": {name: list(sides) for name, sides in _ASPECT_RATIOS.items()}},
            derived={"width": _side_formula(0), "height": _side_formula(1)},
            body=(
                Input(
                    "aspect_ratio",
                    TypeExpr.concrete(CORE_COMBO),
                    default="1:1 (Square)",
                    tooltip="The aspect ratio for the output dimensions.",
                    widget=ComboWidget(tuple(ComboOption(value) for value in _ASPECT_RATIOS)),
                ),
                Input(
                    "megapixels",
                    _FLOAT,
                    default=1.0,
                    tooltip="Target total megapixels. 1.0 MP is approximately 1024x1024 for "
                    "square.",
                    widget=NumberWidget(min=0.1, max=16.0, step=0.1),
                ),
                Note(
                    "preview",
                    text=Formula('str(width) + " x " + str(height) + " pixels"'),
                    unknown="Not known until a run",
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "multiple",
                            _INT,
                            default=8,
                            tooltip="Nearest multiple of the result to set the selected resolution "
                            "to.",
                            widget=NumberWidget(min=8, max=128, step=4),
                        ),
                    ),
                ),
                Output(
                    "width",
                    _INT,
                    tooltip="Calculated width in pixels multiplied by the selected multiple.",
                    mirror=Formula("width"),
                ),
                Output(
                    "height",
                    _INT,
                    tooltip="Calculated height in pixels multiplied by the selected multiple.",
                    mirror=Formula("height"),
                ),
            ),
        )
        return with_identity_replacement(schema, "ResolutionSelector")

    @classmethod
    def execute(
        cls, *, aspect_ratio: str, megapixels: float, multiple: int
    ) -> Mapping[str, object]:
        width_ratio, height_ratio = _ASPECT_RATIOS[aspect_ratio]
        scale = math.sqrt(megapixels * 1024.0 * 1024.0 / (width_ratio * height_ratio))
        return cls.outputs(
            width=round(width_ratio * scale / multiple) * multiple,
            height=round(height_ratio * scale / multiple) * multiple,
        )
