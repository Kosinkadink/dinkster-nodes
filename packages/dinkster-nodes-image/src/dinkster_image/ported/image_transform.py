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
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementRule,
    Section,
    TypeExpr,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import RESIZE_METHODS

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
        schema = with_identity_replacement(
            NodeSchema(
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
                        ),
                    ),
                    Output("IMAGE", media),
                ),
            ),
            "ImageStitch",
        )
        rules: list[ReplacementRule] = [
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
                            "image1": MappingSource.copy("image1"),
                            "image2": MappingSource.copy("image2"),
                            "direction": MappingSource.copy("direction"),
                            "match_image_size": MappingSource.copy("match_image_size"),
                            "method": MappingSource.constant("bicubic"),
                            "spacing_color": MappingSource.constant("black"),
                        },
                        outputs={"IMAGE": "output"},
                    ),
                ),
            )
        ]
        for size in (2, 3):
            nodes: dict[str, ReplacementNode] = {}
            inputs: dict[str, MappingSource] = {}
            links: list[ReplacementLink] = []
            row_ends: list[str] = []
            for row in range(size):
                previous = ""
                for column in range(1, size):
                    name = f"row{row}_{column}"
                    nodes[name] = ReplacementNode(schema.node_type)
                    inputs[f"{name}:direction"] = MappingSource.constant("right")
                    inputs[f"{name}:match_image_size"] = MappingSource.constant(False)
                    if column == 1:
                        inputs[f"{name}:image1"] = MappingSource.copy(f"image{row * size + 1}")
                    else:
                        links.append(ReplacementLink(f"{previous}:IMAGE", f"{name}:image1"))
                    inputs[f"{name}:image2"] = MappingSource.copy(f"image{row * size + column + 1}")
                    previous = name
                row_ends.append(previous)
            previous = row_ends[0]
            for row in range(1, size):
                name = f"stack{row}" if row < size - 1 else ""
                prefix = f"{name}:" if name else ""
                if name:
                    nodes[name] = ReplacementNode(schema.node_type)
                inputs[f"{prefix}direction"] = MappingSource.constant("down")
                inputs[f"{prefix}match_image_size"] = MappingSource.constant(False)
                links.extend(
                    (
                        ReplacementLink(f"{previous}:IMAGE", f"{prefix}image1"),
                        ReplacementLink(f"{row_ends[row]}:IMAGE", f"{prefix}image2"),
                    )
                )
                previous = name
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
                            links=tuple(links),
                            outputs={"IMAGE": "IMAGE"},
                        ),
                    ),
                )
            )
        return replace(schema, replacements=(*schema.replacements, *rules))

    @classmethod
    def execute(
        cls,
        *,
        image1: Any,
        direction: str,
        match_image_size: bool,
        spacing_width: int,
        spacing_color: str,
        method: str = "lanczos",
        image2: Any = None,
    ) -> Mapping[str, object]:
        if image2 is None:
            return cls.outputs(IMAGE=image1)
        torch = importlib.import_module("torch")
        utils = importlib.import_module("dinkster_inference.utils")
        image1 = materialize_image(image1)
        image2 = materialize_image(image2)
        output_is_mask = image1.ndim == 3
        if output_is_mask:
            if image2.ndim == 4:
                image2 = image2[..., : min(3, image2.shape[-1])].mean(dim=-1)
            image1 = image1.unsqueeze(-1)
            image2 = image2.unsqueeze(-1)
        elif image2.ndim == 3:
            image2 = image2.unsqueeze(-1).expand(-1, -1, -1, image1.shape[-1])
        if image1.shape[0] != image2.shape[0]:
            batch_size = max(image1.shape[0], image2.shape[0])
            if image1.shape[0] < batch_size:
                image1 = torch.cat(
                    [image1, image1[-1:].repeat(batch_size - image1.shape[0], 1, 1, 1)]
                )
            if image2.shape[0] < batch_size:
                image2 = torch.cat(
                    [image2, image2[-1:].repeat(batch_size - image2.shape[0], 1, 1, 1)]
                )
        if match_image_size:
            height1, width1 = image1.shape[1:3]
            height2, width2 = image2.shape[1:3]
            aspect_ratio = width2 / height2
            if direction in ("left", "right"):
                target_height, target_width = height1, int(height1 * aspect_ratio)
            else:
                target_width, target_height = width1, int(width1 / aspect_ratio)
            image2 = utils.common_upscale(
                image2.movedim(-1, 1), target_width, target_height, method, "disabled"
            )
            image2 = image2.unsqueeze(-1) if image2.ndim == 3 else image2.movedim(1, -1)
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
            height1, width1 = image1.shape[1:3]
            height2, width2 = image2.shape[1:3]
            padding = color if isinstance(color, float) else 0.0
            if direction in ("left", "right") and height1 != height2:
                target_height = max(height1, height2)
                if height1 < target_height:
                    before = (target_height - height1) // 2
                    image1 = torch.nn.functional.pad(
                        image1,
                        (0, 0, 0, 0, before, target_height - height1 - before),
                        value=padding,
                    )
                if height2 < target_height:
                    before = (target_height - height2) // 2
                    image2 = torch.nn.functional.pad(
                        image2,
                        (0, 0, 0, 0, before, target_height - height2 - before),
                        value=padding,
                    )
            elif direction in ("up", "down") and width1 != width2:
                target_width = max(width1, width2)
                if width1 < target_width:
                    before = (target_width - width1) // 2
                    image1 = torch.nn.functional.pad(
                        image1, (0, 0, before, target_width - width1 - before), value=padding
                    )
                if width2 < target_width:
                    before = (target_width - width2) // 2
                    image2 = torch.nn.functional.pad(
                        image2, (0, 0, before, target_width - width2 - before), value=padding
                    )
        if image1.shape[-1] != image2.shape[-1]:
            channels = max(image1.shape[-1], image2.shape[-1])
            if image1.shape[-1] < channels:
                image1 = torch.cat(
                    [
                        image1,
                        torch.ones(
                            *image1.shape[:-1], channels - image1.shape[-1], device=image1.device
                        ),
                    ],
                    dim=-1,
                )
            if image2.shape[-1] < channels:
                image2 = torch.cat(
                    [
                        image2,
                        torch.ones(
                            *image2.shape[:-1], channels - image2.shape[-1], device=image2.device
                        ),
                    ],
                    dim=-1,
                )
        images = [image2, image1] if direction in ("left", "up") else [image1, image2]
        if spacing_width > 0:
            spacing_width += spacing_width % 2
            shape = (
                image1.shape[0],
                max(image1.shape[1], image2.shape[1])
                if direction in ("left", "right")
                else spacing_width,
                spacing_width
                if direction in ("left", "right")
                else max(image1.shape[2], image2.shape[2]),
                image1.shape[-1],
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
            images.insert(1, spacing)
        result = torch.cat(images, dim=2 if direction in ("left", "right") else 1)
        return cls.outputs(IMAGE=result.squeeze(-1) if output_is_mask else result)
