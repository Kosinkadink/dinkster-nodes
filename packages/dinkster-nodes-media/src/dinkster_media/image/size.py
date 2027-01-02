"""Size operations for images and masks."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import replace
from itertools import product
from typing import Any, cast

from dinkster_api.v1 import (
    COLOR_TYPE,
    CORE_BOOLEAN,
    CORE_COMBO,
    IMAGE_TYPE,
    MASK_TYPE,
    BooleanWidget,
    Choice,
    ColorWidget,
    ComboWidget,
    Formula,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    MirrorBinding,
    Node,
    NodeSchema,
    NumberChain,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementJoin,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementNotice,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeExpr,
    Use,
    ValueTransform,
    crop_edit,
    flatten,
    flip_edit,
    from_comfy_layers,
    materialize_image,
    needed_outputs,
    open_media_window,
    resize_edit,
    rotate_90_edit,
)
from dinkster_pack_helpers.batch_resize import ANTIALIAS_HELP, RESIZE_METHODS
from dinkster_pack_helpers.declaration_types import FLOAT as FLOAT
from dinkster_pack_helpers.declaration_types import INT as INT
from dinkster_pack_helpers.declaration_types import MASK as MASK

from .support import is_non_cpu_tensor, media_dimensions, record_media_edits

MEDIA = TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))


def number(
    name: str, default: int | float, minimum: int | float = 0, *, chain: NumberChain | None = None
) -> Input:
    return Input(
        name,
        INT if isinstance(default, int) else FLOAT,
        default=default,
        widget=NumberWidget(min=minimum, max=65536, chain=chain),
    )


def combo(name: str, values: tuple[str, ...], default: str) -> Input:
    return Input(name, TypeExpr.concrete(CORE_COMBO), default=default, widget=ComboWidget(values))


def fill_choice(*, mirror: bool) -> Choice:
    return Choice(
        "fill",
        options=(
            Option(
                "color",
                rows=(
                    Input(
                        "color",
                        TypeExpr.concrete(COLOR_TYPE),
                        default="#000000",
                        widget=ColorWidget(alpha=True),
                    ),
                ),
            ),
            Option("edge"),
            *((Option("mirror"),) if mirror else ()),
            Option("blurred"),
        ),
        default="color",
    )


def tensor(value: Any) -> tuple[Any, bool]:
    """Keep the mask plane separate from image channels."""
    import torch

    value = torch.as_tensor(materialize_image(value))
    mask = value.ndim == 3
    return (value.unsqueeze(-1) if mask else value), mask


def resize(value: Any, width: int, height: int, method: str, *, antialias: bool = True) -> Any:
    import torch.nn.functional as F

    if value.shape[1:3] == (height, width) and method not in ("lanczos", "bicubic (ffmpeg, 8-bit)"):
        return value
    if method == "bicubic (ffmpeg, 8-bit)":
        import av
        import numpy as np
        import torch

        channels = value.shape[-1]
        result = value.new_empty((len(value), height, width, channels))
        for index, picture in enumerate(value):
            rgba = np.zeros((*picture.shape[:2], 4), dtype=np.uint8)
            source = picture.detach().float().cpu().numpy()
            if channels == 1:
                # MASK stores transparency; FFmpeg filters opacity before inversion.
                rgba[..., 3] = np.rint((1 - source[..., 0]).clip(0, 1) * 255).astype(np.uint8)
            else:
                rgba[..., :channels] = np.rint(source.clip(0, 1) * 255).astype(np.uint8)
                if channels == 3:
                    rgba[..., 3] = 255
            frame = av.VideoFrame.from_ndarray(rgba, format="rgba")
            output = (
                frame.reformat(
                    width=width, height=height, format="rgba64le", interpolation="BICUBIC"
                )
                .to_ndarray()
                .astype(np.float32)
                / 65535
            )
            planes = 1 - output[..., 3:] if channels == 1 else output[..., :channels]
            result[index] = torch.tensor(planes, device=value.device, dtype=value.dtype)
        return result
    planes = value.movedim(-1, 1)
    if method == "lanczos":
        utils = importlib.import_module("dinkster_inference.utils")
        return utils.common_upscale(planes, width, height, method, "disabled").movedim(1, -1)
    options: dict[str, Any] = {}
    if method in ("bilinear", "bicubic"):
        options = {"align_corners": False, "antialias": antialias}
    return F.interpolate(planes, size=(height, width), mode=method, **options).movedim(1, -1)


def pad_media(
    value: Any, sides: tuple[int, int, int, int], fill: Record, feather: int = 0
) -> tuple[Any, Any]:
    import torch

    left, top, right, bottom = sides
    batch, height, width, channels = value.shape
    ys = torch.arange(-top, height + bottom, device=value.device)
    xs = torch.arange(-left, width + right, device=value.device)

    def indexes(index: Any, size: int) -> Any:
        if fill.key != "mirror" or size == 1:
            return index.clamp(0, size - 1)
        period = 2 * (size - 1)
        folded = index.remainder(period)
        return torch.minimum(folded, period - folded)

    if fill.key == "color":
        text = str(fill["color"]).lstrip("#")
        rgb = [int(text[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        alpha = int(text[6:8], 16) / 255 if len(text) == 8 else 1.0
        result = (
            torch.tensor(
                (rgb + [alpha] + [1.0] * channels)[:channels],
                dtype=value.dtype,
                device=value.device,
            )
            .expand(batch, height + top + bottom, width + left + right, channels)
            .clone()
        )
    elif fill.key == "blurred":
        gaussian_blur = importlib.import_module("torchvision.transforms.functional").gaussian_blur

        background = resize(value, width + left + right, height + top + bottom, "bilinear")
        # Replicated borders support even one-pixel inputs and large padding.
        planes = torch.nn.functional.pad(background.movedim(-1, 1), (8, 8, 8, 8), mode="replicate")
        result = gaussian_blur(planes, [17, 17], [5.0, 5.0])[:, :, 8:-8, 8:-8].movedim(1, -1)
    else:
        result = value[:, indexes(ys, height)[:, None], indexes(xs, width)[None, :]].clone()
    added = torch.ones(
        (batch, result.shape[1], result.shape[2]), dtype=value.dtype, device=value.device
    )
    inner = added[:, top : top + height, left : left + width]
    inner.zero_()
    if feather:
        y = torch.arange(height, device=value.device)
        x = torch.arange(width, device=value.device)
        dy = torch.full_like(y, feather)
        dx = torch.full_like(x, feather)
        if top:
            dy = torch.minimum(dy, y)
        if bottom:
            dy = torch.minimum(dy, height - 1 - y)
        if left:
            dx = torch.minimum(dx, x)
        if right:
            dx = torch.minimum(dx, width - 1 - x)
        inner[:] = (1 - torch.minimum(dy[:, None], dx[None, :]) / feather).clamp(0, 1)
    target = result[:, top : top + height, left : left + width]
    target[:] = value * (1 - inner.unsqueeze(-1)) + target * inner.unsqueeze(-1)
    return result, added


class Resize(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.resize",
            display_name="Resize",
            category="image/size",
            search_terms=(
                "image",
                "mask",
                "video",
                "Upscale Image",
                "Upscale Image By",
                "Scale Image to Total Pixels",
                "Scale Image to Max Dimension",
                "Resize And Pad Image",
                "Resize Image/Mask",
            ),
            body=(
                Input("input", MEDIA, accepts_edits=True, preserve_precision=False),
                Choice(
                    "to",
                    options=(
                        Option(
                            "size",
                            rows=(
                                *(
                                    replace(
                                        number(side, 512),
                                        widget=NumberWidget(
                                            min=0,
                                            max=65536,
                                            special={0: "auto"},
                                            chain=NumberChain(
                                                ("width", "height"), "follow_picture"
                                            ),
                                            auto_value=Formula(
                                                f"{side}(input) if {other} == 0 else "
                                                f"max(1, round({side}(input) * {other} / "
                                                f"{other}(input)))"
                                            ),
                                        ),
                                        tooltip="0 is auto: this side is worked out from the other "
                                        "one, so the picture keeps its shape.",
                                    )
                                    for side, other in (("width", "height"), ("height", "width"))
                                ),
                                Choice(
                                    "fit",
                                    disabled=Formula(
                                        "(known(width) and width == 0) or "
                                        "(known(height) and height == 0)"
                                    ),
                                    options=(
                                        Option("stretch"),
                                        Option("fit inside"),
                                        Option("fill and crop"),
                                        Option(
                                            "pad",
                                            rows=(fill_choice(mirror=False), Output("mask", MASK)),
                                        ),
                                    ),
                                    default="fill and crop",
                                ),
                            ),
                        ),
                        Option("longest side", rows=(Use("length"),)),
                        Option("shortest side", rows=(Use("length"),)),
                        Option("scale", rows=(number("scale", 1.0, 0.01),)),
                        Option("megapixels", rows=(number("megapixels", 1.0, 0.001),)),
                        Option(
                            "match",
                            rows=(
                                Input(
                                    "match",
                                    TypeExpr.union(IMAGE_TYPE, MASK_TYPE),
                                    accepts_edits=True,
                                ),
                            ),
                        ),
                    ),
                    default="size",
                    shared=(number("length", 1024, 1),),
                ),
                replace(
                    number("multiple", 1, 1),
                    label="multiple of",
                    tooltip="Align both sides to multiples of this many pixels. 1 is off.",
                ),
                Section(
                    "details",
                    label="Details",
                    collapsed=True,
                    rows=(
                        replace(
                            combo("only_when", ("always", "bigger", "smaller"), "always"),
                            label="only when",
                        ),
                        combo(
                            "method",
                            (*RESIZE_METHODS[:3], "bicubic (ffmpeg, 8-bit)", *RESIZE_METHODS[3:]),
                            "bicubic",
                        ),
                        Input(
                            "antialias",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=True,
                            tooltip=ANTIALIAS_HELP,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                            disabled=Formula("method != 'bilinear' and method != 'bicubic'"),
                        ),
                        Input(
                            "multiple_by",
                            TypeExpr.concrete(CORE_COMBO),
                            default="lower, crop",
                            widget=ComboWidget(
                                ("lower, crop", "lower, stretch", "nearest, stretch"),
                                fit_options=True,
                            ),
                            label="multiple by",
                            tooltip=(
                                "Lower rounds down. Nearest breaks ties toward an even "
                                "multiplier: with a multiple of 8, 20 becomes 16 and 28 "
                                "becomes 32. Crop trims edges to preserve shape when possible. "
                                "Stretch can change proportions."
                            ),
                            disabled=Formula("multiple == 1"),
                        ),
                    ),
                ),
                Output("output", MEDIA, preserve_precision=False),
            ),
        )
        rules: list[ReplacementRule] = []
        for source, choice, fields, historical in (
            (
                "ImageScaleBy",
                "scale",
                {"to.scale": "scale_by"},
                ("image", "upscale_method", "scale_by"),
            ),
            (
                "ImageScaleToTotalPixels",
                "megapixels",
                {"to.megapixels": "megapixels", "multiple": "resolution_steps"},
                ("image", "upscale_method", "megapixels", "resolution_steps"),
            ),
            (
                "ImageScaleToMaxDimension",
                "longest side",
                {"to.length": "largest_size"},
                ("image", "upscale_method", "largest_size"),
            ),
            (
                "ResizeImagesByLongerEdge",
                "longest side",
                {"to.length": "longer_edge"},
                ("images", "longer_edge"),
            ),
        ):
            rules.append(
                ReplacementRule(
                    from_type=source,
                    migration=ReplacementMigration(historical),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"to": choice},
                            inputs={
                                "input": MappingSource.copy(
                                    "images" if source == "ResizeImagesByLongerEdge" else "image"
                                ),
                                "method": MappingSource.constant("lanczos")
                                if source == "ResizeImagesByLongerEdge"
                                else MappingSource.copy("upscale_method"),
                                "antialias": MappingSource.constant(False),
                                "multiple_by": MappingSource.constant("nearest, stretch"),
                                **{
                                    target: MappingSource.copy(old)
                                    for target, old in fields.items()
                                },
                            },
                            outputs={
                                "output": "images"
                                if source == "ResizeImagesByLongerEdge"
                                else "IMAGE"
                            },
                        ),
                    ),
                )
            )
        rules.append(
            ReplacementRule(
                from_type="ImageScale",
                migration=ReplacementMigration(
                    ("image", "upscale_method", "width", "height", "crop")
                ),
                cases=tuple(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.value_equals("crop", crop)
                        if crop == "center"
                        else None,
                        slot_variants={"to": "size", "to.fit": fit},
                        inputs={
                            "input": MappingSource.copy("image"),
                            "method": MappingSource.copy("upscale_method"),
                            "antialias": MappingSource.constant(False),
                            "to.width": MappingSource.copy("width"),
                            "to.height": MappingSource.copy("height"),
                        },
                        outputs={"output": "IMAGE"},
                    )
                    for crop, fit in (("center", "fill and crop"), ("disabled", "stretch"))
                ),
            )
        )
        resize_mask_cases: list[ReplacementCase] = []
        for keep, fit in (
            (True, "fit inside"),
            (False, "fill and crop"),
            (False, "stretch"),
        ):
            side_states = (
                product(("wired", "zero", "value"), repeat=2) if keep else (("value", "value"),)
            )
            for states, size_outputs in product(side_states, (True, False)):
                predicates = (
                    [ReplacementPredicate.value_equals("keep_proportions", True)]
                    if keep
                    else [ReplacementPredicate.value_equals("crop", "center")]
                    if fit == "fill and crop"
                    else []
                )
                connected_size = ReplacementPredicate.any_of(
                    ReplacementPredicate.output_connected("width"),
                    ReplacementPredicate.output_connected("height"),
                )
                if size_outputs:
                    predicates.append(connected_size)
                wired = "wired" in states
                inputs = {
                    "original:image" if wired else "input": MappingSource.copy("mask"),
                    "method": MappingSource.copy("upscale_method"),
                    "antialias": MappingSource.constant(False),
                }
                if keep and "zero" in states:
                    inputs["only_when"] = MappingSource.constant("bigger")
                nodes = {
                    name: ReplacementNode.build("dinkster.image.info")
                    for name, needed in (("original", wired), ("result", size_outputs))
                    if needed
                }
                families: dict[str, InputFamilyMapping] = {}
                mask_links = [
                    link
                    for link, needed in (
                        (ReplacementLink("original:image", "input"), wired),
                        (ReplacementLink("output", "result:image"), size_outputs),
                    )
                    if needed
                ]
                for side, state in zip(("width", "height"), states, strict=True):
                    if keep:
                        connected = ReplacementPredicate.input_connected(side)
                        zero = ReplacementPredicate.value_equals(side, 0)
                        predicates.append(
                            connected if state == "wired" else ReplacementPredicate.not_(connected)
                        )
                        if state != "wired":
                            predicates.append(
                                zero if state == "zero" else ReplacementPredicate.not_(zero)
                            )
                    if state == "wired":
                        nodes[side] = ReplacementNode.build("dinkster.utilities.math_expression")
                        inputs[f"{side}:expression"] = MappingSource.constant("a if a else b")
                        families[f"{side}:values"] = InputFamilyMapping.from_members(
                            InputFamilyMember.build(
                                "a", inputs={"value": MappingSource.copy(side)}
                            ),
                            InputFamilyMember.build("b", inputs={}),
                        )
                        mask_links.extend(
                            (
                                ReplacementLink(f"original:{side}", f"{side}:values.b"),
                                ReplacementLink(f"{side}:INT", f"to.{side}"),
                            )
                        )
                    else:
                        inputs[f"to.{side}"] = MappingSource.copy(side)
                loss_condition = ReplacementPredicate.any_of(
                    *(ReplacementPredicate.input_connected(side) for side in ("width", "height")),
                    *(ReplacementPredicate.value_equals(side, 0) for side in ("width", "height")),
                )
                typed_zero = ReplacementPredicate.any_of(
                    *(
                        ReplacementPredicate.all_of(
                            ReplacementPredicate.value_equals(side, 0),
                            ReplacementPredicate.not_(ReplacementPredicate.input_connected(side)),
                        )
                        for side in ("width", "height")
                    )
                )
                resize_mask_cases.extend(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.all_of(
                            *predicates, *((condition,) if condition is not None else ())
                        )
                        if predicates or condition is not None
                        else None,
                        slot_variants={"to": "size", "to.fit": fit},
                        inputs=inputs,
                        nodes=nodes,
                        input_families=families,
                        links=tuple(mask_links),
                        outputs={
                            "output": "mask",
                            **(
                                {"result:width": "width", "result:height": "height"}
                                if size_outputs
                                else {}
                            ),
                        },
                        discard_inputs=("keep_proportions", "crop"),
                        warning_inputs=warning_inputs,
                        warning=warning,
                    )
                    for condition, warning, warning_inputs in (
                        tuple(
                            (
                                ReplacementPredicate.all_of(
                                    *(
                                        predicate
                                        for applies, predicate in (
                                            (
                                                center,
                                                ReplacementPredicate.value_equals("crop", "center"),
                                            ),
                                            (
                                                lanczos,
                                                ReplacementPredicate.any_of(
                                                    ReplacementPredicate.input_connected(
                                                        "upscale_method"
                                                    ),
                                                    ReplacementPredicate.input_controlled(
                                                        "upscale_method"
                                                    ),
                                                    ReplacementPredicate.value_equals(
                                                        "upscale_method", "lanczos"
                                                    ),
                                                ),
                                            ),
                                        )
                                        if applies
                                    )
                                )
                                if center or lanczos
                                else None,
                                "\n".join(
                                    text
                                    for applies, text in (
                                        (
                                            center,
                                            "The original also cropped from the centre. "
                                            "Resize fits inside instead, so the mask's edges "
                                            "can differ by less than a pixel.",
                                        ),
                                        (
                                            lanczos,
                                            "With Lanczos, a mask that does not need resizing "
                                            "is left exactly as it came. The original changed "
                                            "its values by up to one step in 255.",
                                        ),
                                    )
                                    if applies
                                ),
                                ("crop",) if center else (),
                            )
                            for center, lanczos in product(
                                (True, False), (True, False) if "zero" in states else (False,)
                            )
                        )
                        if keep
                        else (
                            (
                                typed_zero,
                                "A side was 0 with keep proportions off. The original node errored "
                                "or returned an empty mask; Resize works that side out "
                                "from the other one.",
                                (),
                            ),
                            (
                                loss_condition,
                                "With proportions off, a size of 0 resizes instead of failing.",
                                (),
                            ),
                            (None, "", ()),
                        )
                    )
                )
        rules.append(
            ReplacementRule(
                "ResizeMask",
                cases=tuple(resize_mask_cases),
                migration=ReplacementMigration(
                    ("mask", "width", "height", "keep_proportions", "upscale_method", "crop")
                ),
                source_body=(
                    Input("mask", MASK),
                    number("width", 512),
                    number("height", 512),
                    Input(
                        "keep_proportions",
                        TypeExpr.concrete(CORE_BOOLEAN),
                        default=False,
                        widget=BooleanWidget(label_on="true", label_off="false"),
                    ),
                    combo(
                        "upscale_method",
                        ("nearest-exact", "bilinear", "area", "bicubic", "lanczos"),
                        "nearest-exact",
                    ),
                    combo("crop", ("disabled", "center"), "disabled"),
                    Output("mask", MASK),
                    Output("width", INT),
                    Output("height", INT),
                ),
            )
        )
        rules.append(
            ReplacementRule(
                from_type="ResizeAndPadImage",
                migration=ReplacementMigration(
                    ("image", "target_width", "target_height", "padding_color", "interpolation")
                ),
                cases=tuple(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.value_equals("padding_color", color)
                        if color == "white"
                        else None,
                        slot_variants={"to": "size", "to.fit": "pad", "to.fit.fill": "color"},
                        inputs={
                            "input": MappingSource.copy("image"),
                            "method": MappingSource.copy("interpolation"),
                            "antialias": MappingSource.constant(False),
                            "to.width": MappingSource.copy("target_width"),
                            "to.height": MappingSource.copy("target_height"),
                            "to.fit.fill.color": MappingSource.constant(hex_value),
                        },
                        outputs={"output": "IMAGE"},
                    )
                    for color, hex_value in (("white", "#ffffffff"), ("black", "#00000000"))
                ),
            )
        )
        mask_cases: list[ReplacementCase] = []
        for source, target, fields in (
            ("scale by multiplier", "scale", {"to.scale": "multiplier"}),
            ("scale longer dimension", "longest side", {"to.length": "longer_size"}),
            ("scale shorter dimension", "shortest side", {"to.length": "shorter_size"}),
            ("scale total pixels", "megapixels", {"to.megapixels": "megapixels"}),
            ("match size", "size", {}),
            ("scale width", "size", {"to.width": "width"}),
            ("scale height", "size", {"to.height": "height"}),
            ("scale to multiple", "scale", {"multiple": "multiple"}),
            ("stretch to multiple", "scale", {"multiple": "multiple"}),
            ("scale dimensions", "size", {"to.width": "width", "to.height": "height"}),
        ):
            fits = (
                ("fill and crop", "stretch")
                if source in ("scale dimensions", "match size")
                else ("stretch",)
            )
            for fit in fits:
                predicates = [ReplacementPredicate.value_equals("resize_type", source)]
                if fit == "fill and crop":
                    predicates.append(
                        ReplacementPredicate.value_equals("resize_type.crop", "center")
                    )
                variants = {"to": target}
                inputs = {
                    "input": MappingSource.copy("input"),
                    "method": MappingSource.copy("scale_method"),
                    "antialias": MappingSource.constant(False),
                    "multiple_by": MappingSource.constant(
                        "lower, stretch" if source == "stretch to multiple" else "lower, crop"
                    ),
                    "only_when": MappingSource.constant(
                        "bigger" if source == "scale to multiple" else "always"
                    ),
                    **{
                        name: MappingSource.copy(f"resize_type.{old}")
                        for name, old in fields.items()
                    },
                }
                if target == "size":
                    variants["to.fit"] = fit
                    for side in ("width", "height"):
                        inputs.setdefault(f"to.{side}", MappingSource.constant(0))
                nodes: dict[str, ReplacementNode] = {}
                links: tuple[ReplacementLink, ...] = ()
                if source == "match size":
                    nodes["dimensions"] = ReplacementNode.build("dinkster.image.info")
                    inputs["dimensions:image"] = MappingSource.copy("resize_type.match")
                    for side in ("width", "height"):
                        del inputs[f"to.{side}"]
                    links = (
                        ReplacementLink("dimensions:width", "to.width"),
                        ReplacementLink("dimensions:height", "to.height"),
                    )
                mask_cases.append(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.all_of(*predicates)
                        if source != "scale dimensions" or fit != "stretch"
                        else None,
                        slot_variants=variants,
                        inputs=inputs,
                        nodes=nodes,
                        links=links,
                        outputs={"output": "resized"},
                    )
                )
        rules.append(
            ReplacementRule(
                from_type="ResizeImageMaskNode",
                source_body=(
                    Input("input", MEDIA),
                    Choice(
                        "resize_type",
                        shared=(
                            number("width", 512),
                            number("height", 512),
                            number("multiple", 8),
                            combo("crop", ("disabled", "center"), "center"),
                        ),
                        options=(
                            Option(
                                "scale dimensions",
                                rows=(Use("width"), Use("height"), Use("crop")),
                            ),
                            Option("scale by multiplier", rows=(number("multiplier", 1.0),)),
                            Option("scale longer dimension", rows=(number("longer_size", 512),)),
                            Option("scale shorter dimension", rows=(number("shorter_size", 512),)),
                            Option("scale width", rows=(Use("width"),)),
                            Option("scale height", rows=(Use("height"),)),
                            Option("scale total pixels", rows=(number("megapixels", 1.0),)),
                            Option(
                                "match size",
                                rows=(
                                    Input("match", TypeExpr.union(IMAGE_TYPE, MASK_TYPE)),
                                    Use("crop"),
                                ),
                            ),
                            Option("scale to multiple", rows=(Use("multiple"),)),
                            Option("stretch to multiple", rows=(Use("multiple"),)),
                        ),
                        default="scale dimensions",
                    ),
                    combo(
                        "scale_method",
                        ("nearest-exact", "bilinear", "area", "bicubic", "lanczos"),
                        "area",
                    ),
                    Output("resized", MEDIA),
                ),
                cases=tuple(mask_cases),
            )
        )
        return replace(schema, replacements=tuple(rules))

    @classmethod
    def execute(
        cls,
        *,
        input: Any,
        to: Any,
        multiple: int = 1,
        only_when: str = "always",
        method: str = "bicubic",
        antialias: bool = True,
        multiple_by: str = "lower, crop",
    ) -> Mapping[str, object]:
        import torch

        _, height, width, mask = media_dimensions(input)
        target_width, target_height = width, height
        fit = "stretch"
        preserves_shape = to.key not in ("size", "match")
        if to.key == "size":
            target_width, target_height = int(to["width"]), int(to["height"])
            preserves_shape = not target_width or not target_height or to["fit"].key == "fit inside"
            if not target_width and not target_height:
                target_width, target_height = width, height
            elif not target_width:
                target_width = max(1, round(width * target_height / height))
            elif not target_height:
                target_height = max(1, round(height * target_width / width))
            fit = to["fit"].key
        elif to.key == "match":
            _, target_height, target_width, _ = media_dimensions(to["match"])
        else:
            factor = (
                float(to["scale"])
                if to.key == "scale"
                else math.sqrt(float(to["megapixels"]) * 1024 * 1024 / (width * height))
                if to.key == "megapixels"
                else float(to["length"])
                / (max(width, height) if to.key == "longest side" else min(width, height))
            )
            target_width, target_height = width * factor, height * factor
        if fit == "fit inside":
            factor = min(target_width / width, target_height / height)
            target_width, target_height = (
                max(1, round(width * factor)),
                max(1, round(height * factor)),
            )
        round_multiple = round if multiple == 1 or multiple_by == "nearest, stretch" else math.floor
        unaligned_width, unaligned_height = target_width, target_height
        target_width = round_multiple(target_width / multiple) * multiple
        target_height = round_multiple(target_height / multiple) * multiple
        crop_multiple = (
            preserves_shape and fit != "pad" and multiple > 1 and multiple_by == "lower, crop"
        )
        if crop_multiple and (target_width == 0 or target_height == 0):
            target_width, target_height = round(unaligned_width), round(unaligned_height)
            crop_multiple = False
        elif preserves_shape and fit != "pad" and multiple > 1 and multiple_by == "lower, stretch":
            target_width, target_height = max(multiple, target_width), max(multiple, target_height)
        out_width, out_height = target_width, target_height
        crop_left = crop_top = 0
        if crop_multiple:
            if target_width / width >= target_height / height:
                out_height = math.ceil(height * (target_width / width))
            else:
                out_width = math.ceil(width * (target_height / height))
            crop_left, crop_top = (out_width - target_width) // 2, (out_height - target_height) // 2
        allowed = (
            only_when == "always"
            or (only_when == "bigger" and width * height > target_width * target_height)
            or (only_when == "smaller" and width * height < target_width * target_height)
        )
        if (target_width, target_height) == (width, height):
            if fit != "pad":
                return cls.outputs(output=input)
            value, _ = tensor(input)
            added = torch.zeros(value.shape[:3], dtype=value.dtype, device=value.device)
            return cls.outputs(
                output=input, to=Record("size", {"fit": Record("pad", {"mask": added})})
            )
        left = top = 0
        if fit == "fill and crop" and not crop_multiple:
            old_aspect = width / height
            new_aspect = target_width / target_height
            if old_aspect > new_aspect:
                left = round((width - width * (new_aspect / old_aspect)) / 2)
            elif old_aspect < new_aspect:
                top = round((height - height * (old_aspect / new_aspect)) / 2)
        cropped_width, cropped_height = width - 2 * left, height - 2 * top
        if method == "bicubic (ffmpeg, 8-bit)" and fit == "fill and crop" and not crop_multiple:
            # FFmpeg rounds extent and centered offset, with ties to even.
            cropped_width = min(width, round(height * target_width / target_height))
            cropped_height = min(height, round(width * target_height / target_width))
            left, top = round((width - cropped_width) / 2), round((height - cropped_height) / 2)
        needs_resize = (
            method == "bicubic (ffmpeg, 8-bit)"
            or (out_width, out_height) != (cropped_width, cropped_height)
            or (method == "lanczos" and (multiple == 1 or multiple_by == "nearest, stretch"))
        )
        if (
            method != "bicubic (ffmpeg, 8-bit)"
            and fit != "pad"
            and target_width > 0
            and target_height > 0
            and not is_non_cpu_tensor(input)
        ):
            if not allowed:
                return cls.outputs(output=input)
            edits: list[dict[str, object]] = []
            if left or top:
                edits.append(crop_edit(left, top, cropped_width, cropped_height))
            if needs_resize:
                supports_antialias = method in ("bilinear", "bicubic")
                align_corners = False if supports_antialias else None
                edits.append(
                    resize_edit(
                        out_width,
                        out_height,
                        method=method,
                        kernel="torch",
                        antialias=antialias and supports_antialias,
                        align_corners=align_corners,
                        fit="stretch",
                    )
                )
            if (out_width, out_height) != (target_width, target_height):
                edits.append(crop_edit(crop_left, crop_top, target_width, target_height))
            output = record_media_edits(input, edits, is_mask=mask) if edits else input
            return cls.outputs(output=output)

        value, mask = tensor(input)
        added = torch.zeros(value.shape[:3], dtype=value.dtype, device=value.device)
        if allowed:
            if (cropped_width, cropped_height) != (width, height):
                value = value[:, top : top + cropped_height, left : left + cropped_width]
            if fit == "pad":
                factor = min(target_width / width, target_height / height)
                out_width, out_height = (
                    int(width * factor),
                    int(height * factor),
                )
            if needs_resize or fit == "pad":
                value = resize(value, out_width, out_height, method, antialias=antialias)
            if crop_multiple:
                value = value[
                    :, crop_top : crop_top + target_height, crop_left : crop_left + target_width
                ]
            added = torch.zeros(value.shape[:3], dtype=value.dtype, device=value.device)
            if fit == "pad":
                dx, dy = target_width - out_width, target_height - out_height
                value, added = pad_media(
                    value, (dx // 2, dy // 2, dx - dx // 2, dy - dy // 2), to["fit"]["fill"]
                )
        result: dict[str, object] = {"output": value[..., 0] if mask else value}
        if fit == "pad":
            result["to"] = Record("size", {"fit": Record("pad", {"mask": added})})
        return cls.outputs(**result)


class Pad(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.pad",
            display_name="Pad",
            category="image/size",
            search_terms=("image", "mask", "video", "Pad Image for Outpainting", "Pad Image"),
            body=(
                Input("input", MEDIA, preserve_precision=False),
                Choice(
                    "pad",
                    options=(
                        Option(
                            "by sides",
                            rows=tuple(
                                number(
                                    side,
                                    0,
                                    chain=NumberChain(
                                        ("left", "top", "right", "bottom"), "share_number"
                                    ),
                                )
                                for side in ("left", "top", "right", "bottom")
                            ),
                        ),
                        Option(
                            "to a size",
                            rows=tuple(
                                number(
                                    side,
                                    1024,
                                    1,
                                    chain=NumberChain(("width", "height"), "keep_ratio"),
                                )
                                for side in ("width", "height")
                            ),
                        ),
                        Option(
                            "to a multiple",
                            rows=(
                                replace(
                                    number("multiple", 64, 1),
                                    tooltip=(
                                        "Pad each side length up to a multiple of this many "
                                        "pixels. A dimension that already fits stays unchanged."
                                    ),
                                ),
                            ),
                        ),
                    ),
                    default="by sides",
                ),
                fill_choice(mirror=True),
                number("feather", 0),
                Output("output", MEDIA, preserve_precision=False),
                Output("mask", MASK, preserve_precision=False),
            ),
        )
        outpaint = ReplacementRule(
            from_type="ImagePadForOutpaint",
            migration=ReplacementMigration(
                ("image", "left", "top", "right", "bottom", "feathering")
            ),
            cases=(
                ReplacementCase.build(
                    schema.node_type,
                    slot_variants={"pad": "by sides", "fill": "color"},
                    inputs={
                        "input": MappingSource.copy("image"),
                        "feather": MappingSource.copy("feathering"),
                        "fill.color": MappingSource.constant("#808080"),
                        **{
                            f"pad.{side}": MappingSource.copy(side)
                            for side in ("left", "top", "right", "bottom")
                        },
                    },
                    outputs={"output": "IMAGE", "mask": "MASK"},
                ),
            ),
        )
        pad_cases: list[ReplacementCase] = []
        for source in ("pad by multiplier", "pad to multiple", "pad dimensions"):
            for style in ("mirror image", "color"):
                inputs = {"input": MappingSource.copy("image")}
                variants = {"fill": "mirror" if style == "mirror image" else "color"}
                nodes: dict[str, ReplacementNode] = {}
                links: tuple[ReplacementLink, ...] = ()
                if style == "color":
                    inputs.update(
                        {
                            "fill.color": MappingSource.copy("padding_style.color"),
                            "feather": MappingSource.copy("padding_style.feathering"),
                        }
                    )
                if source == "pad dimensions":
                    variants["pad"] = "by sides"
                    inputs.update(
                        {
                            f"pad.{side}": MappingSource.copy(f"padding_type.{side}")
                            for side in ("left", "top", "right", "bottom")
                        }
                    )
                elif source == "pad to multiple":
                    variants["pad"] = "to a multiple"
                    inputs["pad.multiple"] = MappingSource.copy("padding_type.multiple")
                else:
                    variants.update(
                        {
                            "pad": "to a size",
                            "original:to": "scale",
                            "scaled:to": "scale",
                        }
                    )
                    nodes = {
                        "original": ReplacementNode.build("dinkster.image.resize"),
                        "scaled": ReplacementNode.build("dinkster.image.resize"),
                        "dimensions": ReplacementNode.build("dinkster.image.info"),
                    }
                    del inputs["input"]
                    inputs.update(
                        {
                            "original:input": MappingSource.copy("image"),
                            "scaled:to.scale": MappingSource.copy("padding_type.multiplier"),
                        }
                    )
                    links = (
                        ReplacementLink("original:output", "input"),
                        ReplacementLink("original:output", "scaled:input"),
                        ReplacementLink("scaled:output", "dimensions:image"),
                        ReplacementLink("dimensions:width", "pad.width"),
                        ReplacementLink("dimensions:height", "pad.height"),
                    )
                pad_cases.append(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.all_of(
                            ReplacementPredicate.value_equals("padding_type", source),
                            ReplacementPredicate.value_equals("padding_style", style),
                        )
                        if source != "pad dimensions" or style != "color"
                        else None,
                        slot_variants=variants,
                        inputs=inputs,
                        nodes=nodes,
                        links=links,
                        outputs={"output": "image"},
                    )
                )
        return replace(
            schema,
            replacements=(
                outpaint,
                ReplacementRule(
                    from_type="ImagePadForOutpaintMasked",
                    migration=ReplacementMigration(
                        ("image", "left", "top", "right", "bottom", "feathering", "mask")
                    ),
                    source_body=(
                        Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                        *(number(side, 0) for side in ("left", "top", "right", "bottom")),
                        number("feathering", 0),
                        Input("mask", MASK, required=False),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("MASK", MASK),
                    ),
                    cases=tuple(
                        replace(
                            outpaint.cases[0],
                            when=ReplacementPredicate.all_of(
                                *(
                                    (ReplacementPredicate.input_connected("mask"),)
                                    if masked
                                    else ()
                                ),
                                *(
                                    (
                                        ReplacementPredicate.any_of(
                                            ReplacementPredicate.input_connected("feathering"),
                                            ReplacementPredicate.not_(
                                                ReplacementPredicate.value_equals("feathering", 0)
                                            ),
                                        ),
                                    )
                                    if feathered
                                    else ()
                                ),
                            )
                            if masked or feathered
                            else None,
                            discard_inputs=("mask",),
                            warning_inputs=("mask",) if masked else (),
                            warning=" ".join(
                                sentence
                                for enabled, sentence in (
                                    (
                                        masked,
                                        "The input mask is not joined to the new padding mask.",
                                    ),
                                    (
                                        feathered,
                                        "Nonzero feathering also softens the picture's edge "
                                        "and changes how the mask fades.",
                                    ),
                                )
                                if enabled
                            ),
                        )
                        for masked, feathered in (
                            (True, True),
                            (True, False),
                            (False, True),
                            (False, False),
                        )
                    ),
                ),
                ReplacementRule(
                    from_type="ImagePadForOutpaintTargetSize",
                    migration=ReplacementMigration(
                        (
                            "image",
                            "target_width",
                            "target_height",
                            "feathering",
                            "upscale_method",
                            "mask",
                        )
                    ),
                    source_body=(
                        Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                        number("target_width", 0),
                        number("target_height", 0),
                        number("feathering", 0),
                        combo(
                            "upscale_method",
                            ("nearest-exact", "bilinear", "area", "bicubic", "lanczos"),
                            "nearest-exact",
                        ),
                        Input("mask", MASK, required=False),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("MASK", MASK),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=when,
                            slot_variants={
                                "pad": "to a size",
                                "fill": "color",
                                "resize:to": "size",
                                "resize:to.fit": "stretch",
                            },
                            inputs={
                                "original:image": MappingSource.copy("image"),
                                "resize:method": MappingSource.copy("upscale_method"),
                                "resize:only_when": MappingSource.constant("always"),
                                "width:value": MappingSource.copy("target_width"),
                                "height:value": MappingSource.copy("target_height"),
                                "feather": MappingSource.copy("feathering"),
                                "fill.color": MappingSource.constant("#808080"),
                                **{
                                    f"{axis}:expression": MappingSource.constant(
                                        f"{dimension} * min(1, c / a, d / b)"
                                    )
                                    for axis, dimension in (("fit_width", "a"), ("fit_height", "b"))
                                },
                            },
                            nodes={
                                "original": ReplacementNode.build("dinkster.image.info"),
                                "resize": ReplacementNode.build("dinkster.image.resize"),
                                "width": ReplacementNode.build("dinkster.utilities.primitive_int"),
                                "height": ReplacementNode.build("dinkster.utilities.primitive_int"),
                                **{
                                    axis: ReplacementNode.build(
                                        "dinkster.utilities.math_expression"
                                    )
                                    for axis in ("fit_width", "fit_height")
                                },
                            },
                            input_families={
                                f"{axis}:values": InputFamilyMapping.from_members(
                                    *(InputFamilyMember.build(name, inputs={}) for name in "abcd")
                                )
                                for axis in ("fit_width", "fit_height")
                            },
                            links=(
                                ReplacementLink("original:image", "resize:input"),
                                ReplacementLink("resize:output", "input"),
                                ReplacementLink("fit_width:INT", "resize:to.width"),
                                ReplacementLink("fit_height:INT", "resize:to.height"),
                                ReplacementLink("width:INT", "pad.width"),
                                ReplacementLink("height:INT", "pad.height"),
                                *(
                                    ReplacementLink(source, f"{axis}:values.{name}")
                                    for axis in ("fit_width", "fit_height")
                                    for source, name in (
                                        ("original:width", "a"),
                                        ("original:height", "b"),
                                        ("width:INT", "c"),
                                        ("height:INT", "d"),
                                    )
                                ),
                            ),
                            outputs={"output": "IMAGE", "mask": "MASK"},
                            discard_inputs=("mask",),
                            warning_inputs=warning_inputs,
                            warning=warning,
                        )
                        for when, warning, warning_inputs in (
                            (
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.input_connected("mask"),
                                    ReplacementPredicate.any_of(
                                        ReplacementPredicate.input_connected("feathering"),
                                        ReplacementPredicate.not_(
                                            ReplacementPredicate.value_equals("feathering", 0)
                                        ),
                                    ),
                                ),
                                "The input mask is not joined to the new padding mask. "
                                "Nonzero feathering also softens the picture's edge "
                                "and changes how the mask fades.",
                                ("mask",),
                            ),
                            (
                                ReplacementPredicate.input_connected("mask"),
                                "The input mask is not joined to the new padding mask.",
                                ("mask",),
                            ),
                            (
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected("feathering")
                                    ),
                                    ReplacementPredicate.value_equals("feathering", 0),
                                ),
                                "",
                                (),
                            ),
                            (
                                None,
                                "Nonzero feathering also softens the picture's edge "
                                "and changes how the mask fades.",
                                (),
                            ),
                        )
                    ),
                ),
                ReplacementRule(
                    from_type="PadImageNode",
                    source_body=(
                        Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                        Choice(
                            "padding_type",
                            options=(
                                Option(
                                    "pad dimensions",
                                    rows=tuple(
                                        number(side, 0)
                                        for side in ("left", "top", "right", "bottom")
                                    ),
                                ),
                                Option("pad by multiplier", rows=(number("multiplier", 1.0),)),
                                Option("pad to multiple", rows=(number("multiple", 32),)),
                            ),
                            default="pad dimensions",
                        ),
                        Choice(
                            "padding_style",
                            options=(
                                Option(
                                    "color",
                                    rows=(
                                        Input(
                                            "color",
                                            TypeExpr.concrete(COLOR_TYPE),
                                            default="#000000",
                                            widget=ColorWidget(),
                                        ),
                                        number("feathering", 0),
                                    ),
                                ),
                                Option("mirror image"),
                            ),
                            default="color",
                        ),
                        Output("image", TypeExpr.concrete(IMAGE_TYPE)),
                    ),
                    cases=tuple(pad_cases),
                ),
            ),
        )

    @classmethod
    def execute(
        cls, *, input: Any, pad: Any, fill: Record, feather: int = 0
    ) -> Mapping[str, object]:
        value, mask = tensor(input)
        height, width = value.shape[1:3]
        if pad.key == "by sides":
            sides = cast(
                tuple[int, int, int, int],
                tuple(int(pad[side]) for side in ("left", "top", "right", "bottom")),
            )
        else:
            dx, dy = (
                (max(0, int(pad["width"]) - width), max(0, int(pad["height"]) - height))
                if pad.key == "to a size"
                else (-width % int(pad["multiple"]), -height % int(pad["multiple"]))
            )
            sides = (dx // 2, dy // 2, dx - dx // 2, dy - dy // 2)
        value, added = pad_media(value, sides, fill, feather)
        return cls.outputs(output=value[..., 0] if mask else value, mask=added)


def _offset_mask_cases() -> tuple[ReplacementCase, ...]:
    predicate = ReplacementPredicate

    def saved(input_id: str, value: object) -> ReplacementPredicate:
        return predicate.all_of(
            predicate.not_(predicate.input_connected(input_id)),
            predicate.value_equals(input_id, value),
        )

    shifted = predicate.any_of(*(predicate.not_(saved(axis, 0)) for axis in ("x", "y")))
    dynamic = predicate.any_of(
        predicate.input_connected("angle"), predicate.input_controlled("angle")
    )
    nonpositive = predicate.any_of(
        *(predicate.value_equals("angle", angle) for angle in range(-360, 1))
    )
    losses = (
        (
            predicate.not_(saved("duplication_factor", 1)),
            "Mask copies are not kept.",
        ),
        (
            predicate.all_of(
                shifted,
                predicate.any_of(
                    predicate.value_equals("roll", True), predicate.input_connected("roll")
                ),
            ),
            "Shifted edges no longer wrap around.",
        ),
        (
            predicate.all_of(
                predicate.not_(saved("incremental", False)),
                predicate.any_of(shifted, predicate.not_(saved("angle", 0))),
            ),
            "Movement no longer increases for each frame.",
        ),
    )
    routes = (
        (saved("roll", True), True),
        (saved("padding_mode", "empty"), True),
        (None, False),
    )
    cases: list[ReplacementCase] = []
    for guard, rotation in (
        (dynamic, None),
        (nonpositive, MappingSource.constant(0)),
        (None, MappingSource.from_value("angle", ValueTransform.scale(-1))),
    ):
        rotated = (
            predicate.not_(saved("angle", 360))
            if guard is not nonpositive
            else predicate.not_(predicate.always())
        )
        rendered_rotation = predicate.all_of(
            rotated,
            predicate.not_(predicate.any_of(*(saved("angle", angle) for angle in (90, 180, 270)))),
        )
        for route, copy_offsets in routes:
            route_losses = (
                *losses,
                (
                    predicate.all_of(rotated, predicate.not_(saved("angle", 180))),
                    "Rotation no longer crops to the original canvas.",
                ),
                (
                    predicate.any_of(rendered_rotation, shifted)
                    if copy_offsets
                    else rendered_rotation,
                    "Mask values may be rounded.",
                ),
                *(
                    (
                        (
                            shifted,
                            "Offsets are no longer limited by the mask size.",
                        ),
                    )
                    if copy_offsets
                    else (
                        (
                            predicate.all_of(
                                shifted,
                                predicate.any_of(
                                    predicate.input_connected("padding_mode"),
                                    predicate.input_connected("roll"),
                                ),
                            ),
                            "Offsets were not kept because a movement setting is wired.",
                        ),
                    )
                ),
            )
            cases.append(
                ReplacementCase.build(
                    "dinkster.image.transform",
                    when=route
                    if guard is None
                    else guard
                    if route is None
                    else predicate.all_of(guard, route),
                    nodes={
                        "angle": ReplacementNode.build("dinkster.utilities.primitive_int"),
                        "rotation": ReplacementNode.build("dinkster.utilities.math_expression"),
                    }
                    if rotation is None
                    else {},
                    inputs={
                        "input": MappingSource.link("mask"),
                        **(
                            {
                                "angle:value": MappingSource.copy("angle"),
                                "rotation:expression": MappingSource.constant("-max(0, a)"),
                            }
                            if rotation is None
                            else {"rotate": rotation}
                        ),
                        **(
                            {axis: MappingSource.copy(axis) for axis in ("x", "y")}
                            if copy_offsets
                            else {}
                        ),
                    },
                    input_families={
                        "rotation:values": InputFamilyMapping.from_members(
                            InputFamilyMember.build("a", inputs={})
                        )
                    }
                    if rotation is None
                    else {},
                    links=(
                        ReplacementLink("angle:INT", "rotation:values.a"),
                        ReplacementLink("rotation:FLOAT", "rotate"),
                    )
                    if rotation is None
                    else (),
                    outputs={"output": "mask"},
                    notices=tuple(
                        ReplacementNotice(when=condition, text=sentence)
                        for condition, sentence in route_losses
                    ),
                )
            )
    return tuple(cases)


class Transform(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.transform",
            display_name="Transform",
            category="image/size",
            search_terms=("image", "mask", "video", "Rotate Image", "Flip Image"),
            body=(
                Input("input", MEDIA, accepts_edits=True),
                number("rotate", 0.0, -360),
                combo("flip", ("none", "horizontal", "vertical", "both"), "none"),
                number("x", 0, -65536),
                number("y", 0, -65536),
                number("scale", 1.0, 0.001),
                Output("output", MEDIA),
            ),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    from_type="ImageRotate",
                    migration=ReplacementMigration(("image", "rotation")),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.value_equals("rotation", old)
                            if angle
                            else None,
                            inputs={
                                "input": MappingSource.copy("image"),
                                "rotate": MappingSource.constant(angle),
                            },
                            outputs={"output": "IMAGE"},
                        )
                        for old, angle in (
                            ("90 degrees", 90),
                            ("180 degrees", 180),
                            ("270 degrees", 270),
                            ("none", 0),
                        )
                    ),
                ),
                ReplacementRule(
                    from_type="ImageFlip",
                    migration=ReplacementMigration(("image", "flip_method")),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={
                                "input": MappingSource.copy("image"),
                                "flip": MappingSource.from_value(
                                    "flip_method",
                                    ValueTransform.enum_rename(
                                        {
                                            "x-axis: vertically": "vertical",
                                            "y-axis: horizontally": "horizontal",
                                        }
                                    ),
                                ),
                            },
                            outputs={"output": "IMAGE"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "OffsetMask",
                    migration=ReplacementMigration(
                        (
                            "mask",
                            "x",
                            "y",
                            "angle",
                            "duplication_factor",
                            "roll",
                            "incremental",
                            "padding_mode",
                        )
                    ),
                    source_body=(
                        Input("mask", MASK),
                        number("x", 0, -4096),
                        number("y", 0, -4096),
                        Input("angle", INT, default=0, widget=NumberWidget(min=-360, max=360)),
                        Input(
                            "duplication_factor",
                            INT,
                            default=1,
                            widget=NumberWidget(min=1, max=1000),
                        ),
                        *(
                            Input(
                                name,
                                TypeExpr.concrete(CORE_BOOLEAN),
                                default=False,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            )
                            for name in ("roll", "incremental")
                        ),
                        combo("padding_mode", ("empty", "border", "reflection"), "empty"),
                        Output("mask", MASK),
                    ),
                    cases=_offset_mask_cases(),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        input: Any,
        rotate: float = 0,
        flip: str = "none",
        x: int = 0,
        y: int = 0,
        scale: float = 1,
    ) -> Mapping[str, object]:
        if x == 0 and y == 0 and scale == 1 and math.isfinite(rotate) and rotate % 90 == 0:
            _, _, _, mask = media_dimensions(input)
            flip_h = flip in ("horizontal", "both")
            flip_v = flip in ("vertical", "both")
            turns = (round(rotate) // 90) % 4
            if not is_non_cpu_tensor(input):
                edits: list[dict[str, object]] = []
                if flip_h or flip_v:
                    edits.append(flip_edit(horizontal=flip_h, vertical=flip_v))
                if turns:
                    edits.append(rotate_90_edit(turns))
                output = record_media_edits(input, edits, is_mask=mask) if edits else input
                return cls.outputs(output=output)
            import torch

            result = input
            if flip_v:
                result = torch.flip(result, dims=(1,))
            if flip_h:
                result = torch.flip(result, dims=(2,))
            if turns:
                result = torch.rot90(result, k=-turns, dims=(1, 2))
            return cls.outputs(output=result)

        import numpy as np
        import torch

        from .ported.image_layers import AddLayer

        value, mask = tensor(input)
        height, width = value.shape[1:3]
        scaled_width, scaled_height = max(1, round(width * scale)), max(1, round(height * scale))
        angle = math.radians(rotate)
        cosine, sine = abs(math.cos(angle)), abs(math.sin(angle))
        canvas_width = math.ceil(scaled_width * cosine + scaled_height * sine - 1e-9)
        canvas_height = math.ceil(scaled_width * sine + scaled_height * cosine - 1e-9)
        frames: list[Any] = []
        for frame in value:
            source = frame.unsqueeze(0)
            if mask:
                source = source.expand(-1, -1, -1, 3)
            layers = cast(
                dict[str, Any],
                AddLayer.execute(
                    image=source,
                    x=x,
                    y=y,
                    rotation=rotate,
                    width=scaled_width,
                    height=scaled_height,
                    flip_h=flip in ("horizontal", "both"),
                    flip_v=flip in ("vertical", "both"),
                )["LAYERS"],
            )
            # Render bounded tiles through Add Layer's renderer without limiting image size.
            rendered = np.empty((canvas_height, canvas_width, 4), dtype=np.float32)
            for top in range(0, canvas_height, 2048):
                for left in range(0, canvas_width, 2048):
                    tile_width = min(2048, canvas_width - left)
                    tile_height = min(2048, canvas_height - top)
                    # Preserve fractional centering when dimensions have different parity.
                    layers["layers"][0]["x"] = x + (canvas_width - scaled_width) / 2 - left
                    layers["layers"][0]["y"] = y + (canvas_height - scaled_height) / 2 - top
                    layers["canvas"] = (tile_width, tile_height)
                    image, _ = flatten(from_comfy_layers(layers))
                    pixels = np.asarray(image)[0]
                    tile = rendered[top : top + tile_height, left : left + tile_width]
                    tile[..., :3] = pixels[..., :3]
                    tile[..., 3] = pixels[..., 3] if pixels.shape[-1] == 4 else 1.0
            if value.shape[-1] != 4 and np.all(rendered[..., 3] == 1):
                rendered = rendered[..., :3]
            frames.append(rendered)
        if not mask and (value.shape[-1] == 4 or any(frame.shape[-1] == 4 for frame in frames)):
            frames = [
                np.concatenate((frame, np.ones((*frame.shape[:2], 1), dtype=frame.dtype)), axis=-1)
                if frame.shape[-1] == 3
                else frame
                for frame in frames
            ]
        result = torch.as_tensor(np.stack(frames), dtype=value.dtype, device=value.device)
        return cls.outputs(output=result[..., 0] if mask else result)


class ImageInfo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.info",
            display_name="Image Info",
            category="image/size",
            mirror_bindings={"original": MirrorBinding("image")},
            search_terms=("Get Image Size", "dimensions", "resolution"),
            body=(
                Input("image", MEDIA, accepts_edits=True),
                *(Output(name, INT) for name in ("width", "height", "count")),
                Section(
                    "details",
                    label="Details",
                    collapsed=True,
                    rows=tuple(Output(name, FLOAT) for name in ("ratio", "megapixels", "average")),
                ),
                Output("image", MEDIA, mirror=Formula("original")),
            ),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    "GetImageSizeAndCount",
                    migration=ReplacementMigration(("image",)),
                    source_body=(
                        Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("image", TypeExpr.concrete(IMAGE_TYPE)),
                        *(Output(name, INT) for name in ("width", "height", "count")),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"image": MappingSource.copy("image")},
                            outputs={name: name for name in ("image", "width", "height", "count")},
                        ),
                    ),
                ),
                ReplacementRule(
                    "GetMaskSizeAndCount",
                    migration=ReplacementMigration(("mask",)),
                    source_body=(
                        Input("mask", MASK),
                        Output("mask", MASK),
                        *(Output(name, INT) for name in ("width", "height", "count")),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"image": MappingSource.copy("mask")},
                            outputs={name: name for name in ("width", "height", "count")},
                            joins=(ReplacementJoin("mask", "mask"),),
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="GetImageSize",
                    migration=ReplacementMigration(("image",)),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"image": MappingSource.copy("image")},
                            outputs={"width": "width", "height": "height", "count": "batch_size"},
                        ),
                    ),
                ),
                *(
                    ReplacementRule(
                        from_type=source,
                        migration=ReplacementMigration((name,)),
                        cases=(
                            ReplacementCase.build(
                                schema.node_type,
                                inputs={"image": MappingSource.copy(name)},
                                outputs={"count": "count"},
                            ),
                        ),
                    )
                    for source, name in (
                        ("VHS_GetImageCount", "images"),
                        ("VHS_GetMaskCount", "mask"),
                    )
                ),
            ),
        )

    @classmethod
    def execute(cls, *, image: Any) -> Mapping[str, object]:
        count, height, width, _ = media_dimensions(image)
        needed = needed_outputs()
        stats: dict[str, float] = {}
        if needed is None or "average" in needed:
            import torch

            if not count:
                stats["average"] = 0.0
            elif isinstance(image, torch.Tensor) and image.is_floating_point():
                stats["average"] = float(image.mean())
            else:
                total = 0.0
                elements = 0
                with open_media_window(image) as reader:
                    for chunk in reader.iter_pixel_chunks():
                        total += float(chunk.sum(dtype="float64"))
                        elements += int(chunk.size)
                stats["average"] = total / elements
        result = dict(
            image=image,
            width=width,
            height=height,
            count=count,
            ratio=width / height,
            megapixels=width * height / 1_000_000,
            **stats,
        )
        return cls.outputs(
            **{name: value for name, value in result.items() if needed is None or name in needed}
        )


NODES = (Resize, Pad, Transform, ImageInfo)
