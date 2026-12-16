"""Native batch text overlay with straight-alpha source-over compositing."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    COLOR_TYPE,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    BooleanWidget,
    ColorWidget,
    ComboOption,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementPredicate,
    ReplacementRule,
    StringWidget,
    TypeExpr,
    materialize_image,
    with_identity_replacement,
)


class TextOverlay(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.text_overlay",
            display_name="Draw Text Overlay",
            category="text",
            description="Draw text overlay on an image or batch of images.",
            search_terms=(
                "text",
                "label",
                "caption",
                "subtitle",
                "watermark",
                "title",
                "addlabel",
                "overlay",
            ),
            body=(
                Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                Input(
                    "text",
                    TypeExpr.concrete(CORE_STRING),
                    default="",
                    widget=StringWidget(multiline=True),
                ),
                Input(
                    "font_size",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=5.0,
                    tooltip="Font size as a percentage of the image height.",
                    widget=NumberWidget(min=0.5, max=50.0, step=0.5),
                ),
                Input(
                    "color",
                    TypeExpr.concrete(COLOR_TYPE),
                    default="#ffffff",
                    tooltip="Color of the text.",
                    widget=ColorWidget(alpha=True),
                    pin=False,
                ),
                Input(
                    "position",
                    TypeExpr.concrete(CORE_COMBO),
                    default="top",
                    widget=ComboWidget((ComboOption("top"), ComboOption("bottom"))),
                ),
                Input(
                    "align",
                    TypeExpr.concrete(CORE_COMBO),
                    default="left",
                    widget=ComboWidget(
                        tuple(ComboOption(value) for value in ("left", "center", "right"))
                    ),
                ),
                Input(
                    "outline",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    default=True,
                    tooltip="Draw a black outline around the text.",
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Output("images", TypeExpr.concrete(IMAGE_TYPE)),
            ),
            replacements=(
                ReplacementRule(
                    from_type="AddLabel",
                    source_body=(
                        Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                        *(
                            Input(name, TypeExpr.concrete(CORE_INT), default=default)
                            for name, default in (
                                ("text_x", 10),
                                ("text_y", 2),
                                ("height", 48),
                                ("font_size", 32),
                            )
                        ),
                        Input("font_color", TypeExpr.concrete(CORE_STRING), default="white"),
                        Input("label_color", TypeExpr.concrete(CORE_STRING), default="black"),
                        Input("font", TypeExpr.concrete(CORE_COMBO), widget=ComboWidget()),
                        Input("text", TypeExpr.concrete(CORE_STRING), default="Text"),
                        Input(
                            "direction",
                            TypeExpr.concrete(CORE_COMBO),
                            default="up",
                            widget=ComboWidget(options=("up", "down", "left", "right", "overlay")),
                        ),
                        Input(
                            "caption", TypeExpr.concrete(CORE_STRING), required=False, default=""
                        ),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            "dinkster.image.text_overlay",
                            when=ReplacementPredicate.all_of(
                                *(
                                    (
                                        ReplacementPredicate.not_(
                                            ReplacementPredicate.input_connected("direction")
                                        ),
                                        ReplacementPredicate.any_of(
                                            ReplacementPredicate.value_equals(
                                                "direction", direction
                                            ),
                                            *(
                                                (
                                                    ReplacementPredicate.not_(
                                                        ReplacementPredicate.value_present(
                                                            "direction"
                                                        )
                                                    ),
                                                )
                                                if direction == "up"
                                                else ()
                                            ),
                                        ),
                                    )
                                    if direction is not None
                                    else ()
                                ),
                                ReplacementPredicate.input_connected("caption")
                                if caption
                                else ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("caption")
                                ),
                            )
                            if direction is not None or caption
                            else None,
                            inputs={
                                "images": MappingSource.copy("image"),
                                "text": MappingSource.copy("text"),
                                "position": MappingSource.constant(position),
                            },
                            outputs={"images": "IMAGE"},
                            warning=" ".join(
                                (
                                    *(
                                        (
                                            "Text is drawn on the image "
                                            "instead of in an added strip.",
                                        )
                                        if direction != "overlay"
                                        else ()
                                    ),
                                    "Font, colors and text positions are not kept.",
                                    *(("The caption input is not kept.",) if caption else ()),
                                    *(("Placement is set to top.",) if direction is None else ()),
                                )
                            ),
                        )
                        for direction, position in (
                            ("up", "top"),
                            ("down", "bottom"),
                            ("overlay", "top"),
                            (None, "top"),
                        )
                        for caption in (True, False)
                    ),
                ),
            ),
        )
        identity = with_identity_replacement(schema, "TextOverlay")
        return replace(identity, replacements=(*schema.replacements, *identity.replacements))

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        text: str,
        font_size: float,
        color: str,
        position: str,
        align: str,
        outline: bool,
    ) -> Mapping[str, object]:
        images = materialize_image(images)
        if text.strip() == "":
            return cls.outputs(images=images)
        torch = importlib.import_module("torch")
        image_color = importlib.import_module("PIL.ImageColor")
        text = text.replace("\\n", "\n").replace("\\t", "\t")
        parsed = image_color.getrgb(color)
        text_rgba = (*parsed, 255) if len(parsed) == 3 else parsed
        outline_rgba = (0, 0, 0, 255) if outline else (0, 0, 0, 0)
        height, width = images.shape[1:3]
        overlay_rgb, overlay_alpha = cls.render_overlay_text(
            width, height, text, position, align, font_size, text_rgba, outline_rgba
        )
        overlay_rgb = overlay_rgb.to(device=images.device, dtype=images.dtype)
        overlay_alpha = overlay_alpha.to(device=images.device, dtype=images.dtype)
        if images.shape[-1] == 4:
            rgb, dst_alpha = images[..., :3], images[..., 3:]
            out_alpha = overlay_alpha + (1.0 - overlay_alpha) * dst_alpha
            out_rgb = overlay_rgb * overlay_alpha + (1.0 - overlay_alpha) * rgb * dst_alpha
            out_rgb = torch.where(out_alpha > 1e-5, out_rgb / out_alpha, torch.zeros_like(out_rgb))
            return cls.outputs(images=torch.cat((torch.clamp(out_rgb, 0, 1), out_alpha), dim=-1))
        return cls.outputs(images=images * (1.0 - overlay_alpha) + overlay_rgb * overlay_alpha)

    @classmethod
    def render_overlay_text(
        cls,
        width: int,
        height: int,
        text: str,
        position: str,
        align: str,
        font_size: float,
        text_rgba: tuple[int, ...],
        outline_rgba: tuple[int, ...],
    ) -> tuple[Any, Any]:
        image = importlib.import_module("PIL.Image")
        image_draw = importlib.import_module("PIL.ImageDraw")
        image_font = importlib.import_module("PIL.ImageFont")
        np = importlib.import_module("numpy")
        torch = importlib.import_module("torch")
        layer = image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = image_draw.Draw(layer)
        margin = int(round(0.01 * min(width, height)))
        max_width, max_height = max(1, width - 2 * margin), max(1, height - 2 * margin)
        size = max(1, int(round(font_size / 100.0 * height)))
        floor = min(size, max(10, int(round(0.02 * height))))
        while True:
            font = image_font.load_default(size=size)
            stroke = max(1, int(round(size * 0.04))) if outline_rgba[3] > 0 else 0
            block = "\n".join(cls.wrap_text(text, font, max_width))
            single = draw.textbbox((0, 0), "Ay", font=font, stroke_width=stroke)
            double = draw.multiline_textbbox(
                (0, 0), "Ay\nAy", font=font, spacing=0, stroke_width=stroke
            )
            natural_advance = (double[3] - double[1]) - (single[3] - single[1])
            pixel_spacing = int(round(size * 1.2 - natural_advance))
            box = draw.multiline_textbbox(
                (0, 0), block, font=font, spacing=pixel_spacing, stroke_width=stroke
            )
            if box[3] - box[1] <= max_height or size <= floor:
                break
            size = max(floor, int(size * 0.9))
        anchor_h, x = {
            "left": ("l", margin),
            "center": ("m", width / 2),
            "right": ("r", width - margin),
        }[align]
        y = height - margin - box[3] if position == "bottom" else margin - box[1]
        draw.multiline_text(
            (x, y),
            block,
            font=font,
            fill=text_rgba,
            anchor=anchor_h + "a",
            align=align,
            spacing=pixel_spacing,
            stroke_width=stroke,
            stroke_fill=outline_rgba,
        )
        overlay = np.array(layer).astype(np.float32) / 255.0
        return torch.from_numpy(overlay[:, :, :3]), torch.from_numpy(overlay[:, :, 3:4])

    @staticmethod
    def wrap_text(text: str, font: Any, max_width: int) -> list[str]:
        lines: list[str] = []
        for raw_line in text.split("\n"):
            words = raw_line.split()
            if not words:
                lines.append("")
                continue
            current = ""
            for word in words:
                while font.getlength(word) > max_width and len(word) > 1:
                    cut = 1
                    while cut < len(word) and font.getlength(word[: cut + 1]) <= max_width:
                        cut += 1
                    if current:
                        lines.append(current)
                        current = ""
                    lines.append(word[:cut])
                    word = word[cut:]
                candidate = word if not current else current + " " + word
                if not current or font.getlength(candidate) <= max_width:
                    current = candidate
                else:
                    lines.append(current)
                    current = word
            if current:
                lines.append(current)
        return lines
