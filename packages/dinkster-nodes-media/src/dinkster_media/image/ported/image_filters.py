"""Native ComfyUI image filter nodes."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from dinkster_api.v1 import (
    IMAGE_TYPE,
    MASK_TYPE,
    Choice,
    ComboOption,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    Section,
    TypeExpr,
    Use,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from PIL import Image

_UPSCALE_METHODS = ("nearest-exact", "bilinear", "area", "bicubic", "lanczos")
_DITHER_MODES = ("none", "floyd-steinberg", "bayer-2", "bayer-4", "bayer-8", "bayer-16")


def _number(
    name: str,
    value_type: TypeExpr,
    default: float | int,
    minimum: float | int,
    maximum: float | int,
    step: float | int | None = None,
) -> Input:
    return Input(
        name,
        value_type,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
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


def _gaussian_kernel(kernel_size: int, sigma: float, *, device: Any, dtype: Any) -> Any:
    torch = importlib.import_module("torch")
    x, y = torch.meshgrid(
        torch.linspace(-1, 1, kernel_size, device=device),
        torch.linspace(-1, 1, kernel_size, device=device),
        indexing="ij",
    )
    distance = torch.sqrt(x * x + y * y)
    kernel = torch.exp(-(distance * distance) / (2.0 * sigma * sigma))
    return (kernel / kernel.sum()).to(dtype)


class ImageBlur(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        media = TypeExpr.variable("input_type", (IMAGE_TYPE, MASK_TYPE))
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.image.image_blur",
                display_name="Blur Image or Mask",
                category="image/filters",
                search_terms=("blur mask",),
                body=(
                    Input("image", media, label="image or mask"),
                    _number("blur_radius", _INT, 1, 1, 31, 1),
                    _number("sigma", _FLOAT, 1.0, 0.1, 10.0, 0.1),
                    Output("IMAGE", media, label="blurred"),
                ),
            ),
            "ImageBlur",
        )

    @classmethod
    def execute(cls, *, image: Any, blur_radius: int, sigma: float) -> Mapping[str, object]:
        if blur_radius == 0:
            return cls.outputs(IMAGE=image)
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        image = materialize_image(image).to(management.get_torch_device())
        is_image = image.ndim == 4
        tensor_image = image.movedim(-1, 1) if is_image else image.unsqueeze(1)
        channels = tensor_image.shape[1]
        kernel_size = blur_radius * 2 + 1
        kernel = _gaussian_kernel(kernel_size, sigma, device=image.device, dtype=image.dtype)
        kernel = kernel.repeat(channels, 1, 1).unsqueeze(1)
        padded = torch.nn.functional.pad(
            tensor_image, (blur_radius, blur_radius, blur_radius, blur_radius), "reflect"
        )
        output = torch.nn.functional.conv2d(
            padded, kernel, padding=kernel_size // 2, groups=channels
        )[:, :, blur_radius:-blur_radius, blur_radius:-blur_radius]
        output = output.movedim(1, -1) if is_image else output.squeeze(1)
        return cls.outputs(IMAGE=output.to(management.intermediate_device()))


class ImageQuantize(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.image.image_quantize",
                "Quantize Image",
                "image/filters",
                (
                    Input("image", _IMAGE),
                    _number("colors", _INT, 256, 1, 256, 1),
                    Input(
                        "dither",
                        _COMBO,
                        widget=ComboWidget(tuple(ComboOption(mode) for mode in _DITHER_MODES)),
                        tooltip=(
                            "None uses the nearest palette color. Floyd-Steinberg spreads color "
                            "error to neighbors. Bayer uses a repeating pattern to soften bands."
                        ),
                    ),
                ),
            ),
            "ImageQuantize",
        )

    @staticmethod
    def bayer(image: Image.Image, palette: Image.Image, order: int) -> Image.Image:
        torch = importlib.import_module("torch")

        def normalized_bayer_matrix(size: int) -> np.ndarray:
            if size == 0:
                return np.zeros((1, 1), "float32")
            quotient = 4**size
            matrix = quotient * normalized_bayer_matrix(size - 1)
            return np.bmat(((matrix - 1.5, matrix + 0.5), (matrix + 1.5, matrix - 0.5))) / quotient

        colors = len(palette.getpalette() or []) // 3
        spread = 2 * 256 / colors
        matrix = torch.from_numpy(spread * normalized_bayer_matrix(int(math.log2(order))) + 0.5)
        result = torch.from_numpy(np.array(image).astype(np.float32))
        width_tiles = math.ceil(result.shape[0] / matrix.shape[0])
        height_tiles = math.ceil(result.shape[1] / matrix.shape[1])
        tiled_matrix = matrix.tile(width_tiles, height_tiles).unsqueeze(-1)
        result.add_(tiled_matrix[: result.shape[0], : result.shape[1]]).clamp_(0, 255)
        result = result.to(dtype=torch.uint8)
        adjusted = Image.fromarray(result.cpu().numpy())
        return adjusted.quantize(palette=palette, dither=Image.Dither.NONE)

    @classmethod
    def execute(cls, *, image: Any, colors: int, dither: str) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        image = materialize_image(image)
        rgb = image[..., :3]
        result = torch.zeros_like(rgb)
        for batch_index in range(rgb.shape[0]):
            source = Image.fromarray(
                (rgb[batch_index] * 255).detach().to(device="cpu", dtype=torch.uint8).numpy(),
                mode="RGB",
            )
            palette = source.quantize(colors=colors)
            if dither == "none":
                quantized = source.quantize(palette=palette, dither=Image.Dither.NONE)
            elif dither == "floyd-steinberg":
                quantized = source.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
            elif dither.startswith("bayer"):
                quantized = cls.bayer(source, palette, int(dither.split("-")[-1]))
            else:
                raise ValueError(f"Unsupported dither mode: {dither}")
            result[batch_index] = torch.tensor(np.array(quantized.convert("RGB"))).float() / 255
        if image.shape[-1] == 4:
            result = torch.cat((result, image[..., 3:]), dim=-1)
        return cls.outputs(IMAGE=result)


class ImageSharpen(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            _schema(
                "dinkster.image.image_sharpen",
                "Sharpen Image",
                "image/filters",
                (
                    Input("image", _IMAGE),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _number(
                                "sharpen_radius",
                                _INT,
                                1,
                                1,
                                31,
                                1,
                            ),
                            _number(
                                "sigma",
                                _FLOAT,
                                1.0,
                                0.1,
                                10.0,
                                0.01,
                            ),
                            _number(
                                "alpha",
                                _FLOAT,
                                1.0,
                                0.0,
                                5.0,
                                0.01,
                            ),
                        ),
                    ),
                ),
            ),
            "ImageSharpen",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "ImageSharpenKJ",
                    migration=ReplacementMigration(("method",)),
                    source_body=(
                        Input("image", TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))),
                        Choice(
                            "method",
                            default="rcas",
                            options=(
                                Option("rcas", rows=(Use("strength", default=0.8),)),
                                Option(
                                    "adaptive_usm",
                                    rows=(
                                        Use("strength"),
                                        Use("radius"),
                                        _number("threshold", _FLOAT, 0.05, 0, 1, 0.01),
                                    ),
                                ),
                                Option("high_pass", rows=(Use("strength"), Use("radius"))),
                                Option(
                                    "deconvolution",
                                    rows=(
                                        Use("strength"),
                                        Use("radius"),
                                        _number("iterations", _INT, 10, 1, 100, 1),
                                    ),
                                ),
                            ),
                            shared=(
                                _number("strength", _FLOAT, 0.5, 0, 3, 0.01),
                                _number("radius", _FLOAT, 1.0, 0.5, 5.0, 0.1),
                            ),
                        ),
                        Output("output", TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"image": MappingSource.copy("image")},
                            outputs={"IMAGE": "output"},
                            warning=(
                                "The sharpen method and its settings are replaced by the default "
                                "sharpening. Mask inputs are not supported."
                            ),
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls, *, image: Any, sharpen_radius: int, sigma: float, alpha: float
    ) -> Mapping[str, object]:
        if sharpen_radius == 0:
            return cls.outputs(IMAGE=image)
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        image = materialize_image(image).to(management.get_torch_device())
        channels = image.shape[-1]
        kernel_size = sharpen_radius * 2 + 1
        kernel = _gaussian_kernel(kernel_size, sigma, device=image.device, dtype=image.dtype) * -(
            alpha * 10
        )
        center = kernel_size // 2
        kernel[center, center] = kernel[center, center] - kernel.sum() + 1.0
        kernel = kernel.repeat(channels, 1, 1).unsqueeze(1)
        tensor_image = image.movedim(-1, 1)
        padded = torch.nn.functional.pad(
            tensor_image,
            (sharpen_radius, sharpen_radius, sharpen_radius, sharpen_radius),
            "reflect",
        )
        output = torch.nn.functional.conv2d(padded, kernel, padding=center, groups=channels)[
            :, :, sharpen_radius:-sharpen_radius, sharpen_radius:-sharpen_radius
        ].movedim(1, -1)
        return cls.outputs(IMAGE=torch.clamp(output, 0, 1).to(management.intermediate_device()))


class Canny(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.canny",
            display_name="Detect Edges (Canny)",
            category="image/filters",
            search_terms=("edge detection", "outline", "contour detection", "line art"),
            body=(
                Input("image", _IMAGE),
                _number("low_threshold", _FLOAT, 0.4, 0.01, 0.99, 0.01),
                _number("high_threshold", _FLOAT, 0.8, 0.01, 0.99, 0.01),
                Output("IMAGE", _IMAGE),
            ),
        )
        return with_identity_replacement(schema, "Canny")

    @classmethod
    def execute(
        cls, *, image: Any, low_threshold: float, high_threshold: float
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        filters = importlib.import_module("kornia.filters")
        image = materialize_image(image)[..., :3].to(
            device=management.get_torch_device(), dtype=torch.float32
        )
        _, edges = filters.canny(image.movedim(-1, 1), low_threshold, high_threshold)
        output = (
            edges.to(device=management.intermediate_device(), dtype=management.intermediate_dtype())
            .repeat(1, 3, 1, 1)
            .movedim(1, -1)
        )
        return cls.outputs(IMAGE=output)
