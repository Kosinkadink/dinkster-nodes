"""Native ComfyUI image transform nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    IMAGE_TYPE,
    MASK_TYPE,
    BooleanWidget,
    ComboOption,
    ComboWidget,
    Formula,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    Record,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeExpr,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    RESIZE_METHODS,
    batch_count_input,
    match_batch_counts,
    match_image_channels,
    resize_spatial,
)

_BOOLEAN = TypeExpr.concrete(CORE_BOOLEAN)
_COMBO = TypeExpr.concrete(CORE_COMBO)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_INT = TypeExpr.concrete(CORE_INT)
_MAX_RESOLUTION = 16384


def _integer(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
    step: int | None = None,
) -> Input:
    return Input(
        name,
        _INT,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def _combo(
    name: str,
    options: tuple[str, ...],
    *,
    default: str | None = None,
) -> Input:
    return Input(
        name,
        _COMBO,
        default=default,
        widget=ComboWidget(tuple(ComboOption(option) for option in options)),
    )


def _schema(
    node_type: str, display_name: str, category: str, inputs: tuple[Input | Section, ...]
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        body=(
            *inputs,
            Output("IMAGE", _IMAGE),
        ),
    )


class ImageAddNoise(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            _schema(
                "dinkster.image.image_add_noise",
                "Add Noise to Image",
                "image/filters",
                (
                    Input("image", _IMAGE),
                    Input(
                        "seed",
                        _INT,
                        default=0,
                        widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF),
                        after_run="fixed",
                        seed=True,
                    ),
                    Input(
                        "strength",
                        _FLOAT,
                        default=0.5,
                        widget=NumberWidget(min=0.0, max=10.0, step=0.01),
                    ),
                ),
            ),
            "ImageAddNoise",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "ImageNoiseAugmentation",
                    migration=ReplacementMigration(("image", "noise_aug_strength", "seed")),
                    source_body=(
                        Input("image", _IMAGE),
                        Input("noise_aug_strength", _FLOAT),
                        Input(
                            "seed",
                            _INT,
                            default=123,
                            widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF, step=1),
                            after_run="fixed",
                            seed=True,
                        ),
                        Output("IMAGE", _IMAGE),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={
                                "image": MappingSource.copy("image"),
                                "strength": MappingSource.copy("noise_aug_strength"),
                                "seed": MappingSource.copy("seed"),
                            },
                            outputs={"IMAGE": "IMAGE"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, image: Any, seed: int, strength: float) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        image = materialize_image(image)
        generator = torch.manual_seed(seed)
        output = torch.clip(
            image
            + strength * torch.randn(image.size(), generator=generator, device="cpu").to(image),
            min=0.0,
            max=1.0,
        )
        if image.shape[-1] == 4:
            output[..., 3] = image[..., 3]
        return cls.outputs(IMAGE=output)


class ImageStitch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        media = TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))
        schema = NodeSchema(
            node_type="dinkster.image.image_stitch",
            display_name="Stitch",
            category="image/transform",
            body=(
                Input("image1", media),
                _combo("direction", ("right", "down", "left", "up"), default="right"),
                Input(
                    "match_image_size",
                    _BOOLEAN,
                    default=True,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Input("image2", TypeExpr.union(IMAGE_TYPE, MASK_TYPE), required=False),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        _combo("method", RESIZE_METHODS, default="lanczos"),
                        Input(
                            "antialias",
                            _BOOLEAN,
                            default=True,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                            disabled=Formula("method != 'bilinear' and method != 'bicubic'"),
                        ),
                        _integer(
                            "spacing_width",
                            0,
                            0,
                            1024,
                            2,
                        ),
                        _combo(
                            "spacing_color",
                            ("white", "black", "red", "green", "blue"),
                            default="white",
                        ),
                        batch_count_input(),
                    ),
                ),
                Output("IMAGE", media),
            ),
        )
        previous_body = schema.body
        schema = replace(
            schema,
            body=(
                Output("IMAGE", media, type_from_first="items", own_row=True),
                Group(
                    "items",
                    value=Input("item", media),
                    keys=Numbered("item", start=0),
                    min_members=1,
                    max_members=50,
                    independent_types=True,
                    optional_after_minimum=True,
                ),
                *previous_body[1:3],
                previous_body[4],
            ),
            search_terms=("ImageStitch", "Stitch Images"),
        )
        pair = InputFamilyMapping.from_members(
            InputFamilyMember.build("item0", inputs={"item": MappingSource.copy("image1")}),
            InputFamilyMember.build("item1", inputs={"item": MappingSource.copy("image2")}),
        )
        settings = ("direction", "match_image_size", "method", "spacing_width", "spacing_color")
        rules: list[ReplacementRule] = [
            *(
                ReplacementRule(
                    source,
                    migration=ReplacementMigration(
                        ("image1", "image2")
                        if source == schema.node_type
                        else ("image1", "image2", *settings)
                    ),
                    source_body=previous_body,
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={
                                **{name: MappingSource.copy(name) for name in settings},
                                **(
                                    {
                                        name: MappingSource.copy(name)
                                        for name in ("antialias", "if_counts_differ")
                                    }
                                    if source == schema.node_type
                                    else {"antialias": MappingSource.constant(False)}
                                ),
                            },
                            input_families={"items": pair},
                            outputs={"IMAGE": "IMAGE"},
                        ),
                    ),
                )
                for source in ("ImageStitch", schema.node_type)
            ),
            ReplacementRule(
                "ImageConcanate",
                migration=ReplacementMigration(
                    ("image1", "image2", "direction", "match_image_size")
                ),
                source_body=(
                    Input("image1", TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))),
                    Input("image2", TypeExpr.union(IMAGE_TYPE, MASK_TYPE)),
                    _combo("direction", ("right", "down", "left", "up"), default="right"),
                    Input(
                        "match_image_size",
                        _BOOLEAN,
                        default=True,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    Output("output", TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))),
                ),
                cases=(
                    ReplacementCase.build(
                        schema.node_type,
                        inputs={
                            "direction": MappingSource.copy("direction"),
                            "match_image_size": MappingSource.copy("match_image_size"),
                            "method": MappingSource.constant("bicubic"),
                            "antialias": MappingSource.constant(True),
                            "spacing_color": MappingSource.constant("black"),
                        },
                        input_families={"items": pair},
                        outputs={"IMAGE": "output"},
                    ),
                ),
            ),
        ]
        multi_inputs = tuple(f"image_{index}" for index in range(1, 1001))
        multi_cases: list[ReplacementCase] = []
        for count in range(2, 51):
            count_guard = ReplacementPredicate.value_equals("inputcount", count)
            if count == 2:
                count_guard = ReplacementPredicate.any_of(
                    ReplacementPredicate.value_equals("inputcount", 2),
                    ReplacementPredicate.not_(ReplacementPredicate.value_present("inputcount")),
                )
            holes = ReplacementPredicate.any_of(
                *(
                    ReplacementPredicate.not_(ReplacementPredicate.input_connected(name))
                    for name in multi_inputs[1:count]
                )
            )
            for has_holes in (True, False):
                guards = tuple(
                    guard for guard in (count_guard, holes if has_holes else None) if guard
                )
                warning = (
                    "Unwired inputs are skipped instead of filled with black." if has_holes else ""
                )
                multi_cases.append(
                    ReplacementCase.build(
                        schema.node_type,
                        when=ReplacementPredicate.all_of(*guards) if guards else None,
                        inputs={
                            "direction": MappingSource.copy("direction"),
                            "match_image_size": MappingSource.copy("match_image_size"),
                            "method": MappingSource.constant("bicubic"),
                            "antialias": MappingSource.constant(True),
                            "spacing_color": MappingSource.constant("black"),
                        },
                        input_families={
                            "items": InputFamilyMapping.from_members(
                                *(
                                    InputFamilyMember.build(
                                        f"item{index}", inputs={"item": MappingSource.copy(name)}
                                    )
                                    for index, name in enumerate(multi_inputs[:count])
                                )
                            )
                        },
                        outputs={"IMAGE": "output"},
                        discard_inputs=("inputcount", *multi_inputs[count:]),
                        warning=warning,
                    )
                )
        rules.append(
            ReplacementRule(
                "ImageConcatMulti",
                cases=tuple(multi_cases),
                migration=ReplacementMigration(
                    ("inputcount", *multi_inputs, "direction", "match_image_size")
                ),
                source_body=(
                    _integer("inputcount", 2, 2, 1000),
                    Input(multi_inputs[0], media),
                    _combo("direction", ("right", "down", "left", "up"), default="right"),
                    Input(
                        "match_image_size",
                        _BOOLEAN,
                        default=False,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    *(
                        Input(name, TypeExpr.union(IMAGE_TYPE, MASK_TYPE), required=False)
                        for name in multi_inputs[1:]
                    ),
                    Output("output", media),
                ),
            )
        )
        for size in (2, 3):
            nodes: dict[str, ReplacementNode] = {}
            inputs: dict[str, MappingSource] = {
                "direction": MappingSource.constant("down"),
                "match_image_size": MappingSource.constant(False),
            }
            families = {
                "items": InputFamilyMapping.from_members(
                    *(InputFamilyMember.build(f"item{row}", inputs={}) for row in range(size))
                )
            }
            links: list[ReplacementLink] = []
            for row in range(size):
                name = f"row{row}"
                nodes[name] = ReplacementNode(schema.node_type)
                inputs[f"{name}:direction"] = MappingSource.constant("right")
                inputs[f"{name}:match_image_size"] = MappingSource.constant(False)
                families[f"{name}:items"] = InputFamilyMapping.from_members(
                    *(
                        InputFamilyMember.build(
                            f"item{column}",
                            inputs={"item": MappingSource.copy(f"image{row * size + column + 1}")},
                        )
                        for column in range(size)
                    )
                )
                links.append(ReplacementLink(f"{name}:IMAGE", f"items.item{row}"))
            source_inputs = tuple(f"image{i}" for i in range(1, size * size + 1))
            rules.append(
                ReplacementRule(
                    f"ImageGridComposite{size}x{size}",
                    migration=ReplacementMigration(source_inputs),
                    source_body=(
                        *(Input(name, _IMAGE) for name in source_inputs),
                        Output("IMAGE", _IMAGE),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            nodes=nodes,
                            inputs=inputs,
                            input_families=families,
                            links=tuple(links),
                            outputs={"IMAGE": "IMAGE"},
                        ),
                    ),
                )
            )
        return replace(schema, replacements=tuple(rules))

    @classmethod
    def execute(
        cls,
        *,
        items: Members[Item],
        direction: str,
        match_image_size: bool,
        spacing_width: int,
        spacing_color: str,
        method: str = "lanczos",
        antialias: bool = True,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        values = [member.value for member in items if member.value is not None]
        if not values:
            raise ValueError("connect at least one image or mask")
        if len(values) == 1:
            return cls.outputs(IMAGE=values[0])
        torch = importlib.import_module("torch")
        arrays = match_batch_counts(
            [materialize_image(value) for value in values], if_counts_differ
        )
        first = arrays[0]
        output_is_mask = first.ndim == 3
        horizontal = direction in ("left", "right")
        batch_size = first.shape[0]
        if not output_is_mask:
            pictures = iter(
                match_image_channels(
                    [array for array in arrays if array.ndim == 4], kind="join", node="Stitch"
                )
            )
            arrays = [next(pictures) if array.ndim == 4 else array for array in arrays]
        channels = (
            1
            if output_is_mask
            else max(array.shape[-1] if array.ndim == 4 else first.shape[-1] for array in arrays)
        )
        normalized: list[Any] = []
        for index, array in enumerate(arrays):
            if output_is_mask:
                if array.ndim == 4:
                    array = array[..., : min(3, array.shape[-1])].mean(dim=-1)
                array = array.unsqueeze(-1)
            elif array.ndim == 3:
                array = array.unsqueeze(-1).expand(-1, -1, -1, channels)
            if match_image_size and index:
                height, width = array.shape[1:3]
                target_height = (
                    first.shape[1] if horizontal else int(first.shape[2] * height / width)
                )
                target_width = (
                    int(first.shape[1] * width / height) if horizontal else first.shape[2]
                )
                resized = resize_spatial(
                    array.movedim(-1, 1),
                    (target_height, target_width),
                    Record(
                        "resize to the first",
                        {
                            "method": method,
                            "fit": "stretch",
                            "antialias": antialias,
                        },
                    ),
                    mask=output_is_mask,
                )
                array = resized.movedim(1, -1)
            normalized.append(array)
        colors: dict[str, float | tuple[float, float, float]] = {
            "white": 1.0,
            "black": 0.0,
            "red": (1.0, 0.0, 0.0),
            "green": (0.0, 1.0, 0.0),
            "blue": (0.0, 0.0, 1.0),
        }
        color = colors[spacing_color]
        if output_is_mask and isinstance(color, tuple):
            color = sum(color) / len(color)
        if not match_image_size:
            axis = 1 if horizontal else 2
            target_size = max(array.shape[axis] for array in normalized)
            padding = color if isinstance(color, float) else 0.0
            for index, array in enumerate(normalized):
                difference = target_size - array.shape[axis]
                before = difference // 2
                pad = (
                    (0, 0, 0, 0, before, difference - before)
                    if horizontal
                    else (0, 0, before, difference - before)
                )
                normalized[index] = torch.nn.functional.pad(array, pad, value=padding)
        images = list(reversed(normalized)) if direction in ("left", "up") else normalized
        if spacing_width > 0:
            spacing_width += spacing_width % 2
            image1 = images[0]
            shape = (
                batch_size,
                image1.shape[1] if horizontal else spacing_width,
                spacing_width if horizontal else image1.shape[2],
                channels,
            )
            spacing = torch.full(shape, 0.0, device=image1.device)
            if isinstance(color, tuple):
                for index, value in enumerate(color):
                    if index < spacing.shape[-1]:
                        spacing[..., index] = value
                if spacing.shape[-1] == 4:
                    spacing[..., 3] = 1.0
            else:
                spacing[..., : min(3, spacing.shape[-1])] = color
                if spacing.shape[-1] == 4:
                    spacing[..., 3] = 1.0
            images = [
                part
                for index, image in enumerate(images)
                for part in ((spacing, image) if index else (image,))
            ]
        result = torch.cat(images, dim=2 if horizontal else 1)
        return cls.outputs(IMAGE=result.squeeze(-1) if output_is_mask else result)
