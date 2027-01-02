"""Native ComfyUI image filter nodes."""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterable, Iterator, Mapping
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

import numpy as np
from dinkster_api.v1 import (
    COLOR_TYPE,
    IMAGE_TYPE,
    IMAGE_WORKING_SET_LIMIT_BYTES,
    MASK_TYPE,
    Choice,
    ComboOption,
    ComboWidget,
    Formula,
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
    is_edited_image,
    materialize_image,
    needed_outputs,
    parse_color,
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


def _learn_palette(frames: Iterable[np.ndarray], colors: int, method: str) -> np.ndarray:
    # Keep exact RGB values for flat art. Once there are many distinct colors,
    # accumulate counts and channel sums in 32 bins per channel, across all frames.
    histogram = np.zeros((4, 32768), dtype=np.int64)
    exact: dict[int, int] | None = {}
    for frame in frames:
        pixels = frame.reshape(-1, 3)
        for start in range(0, len(pixels), 65536):
            r, g, b = pixels[start : start + 65536].astype(np.int32).T
            if exact is not None:
                keys, frequencies = np.unique((r << 16) | (g << 8) | b, return_counts=True)
                if len(keys) <= 4096:
                    for key, count in zip(keys.tolist(), frequencies.tolist(), strict=True):
                        exact[key] = exact.get(key, 0) + count
                if len(keys) > 4096 or len(exact) > 4096:
                    exact = None
            bins = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
            for row, weights in zip(histogram, (None, r, g, b), strict=True):
                row += np.bincount(bins, weights=weights, minlength=32768).astype(np.int64)
    if exact is not None:
        ordered = sorted(exact)
        points = np.array([[k >> 16, (k >> 8) & 255, k & 255] for k in ordered], dtype=np.float64)
        counts = np.array([exact[k] for k in ordered], dtype=np.int64)
    else:
        occupied = histogram[0] > 0
        counts = histogram[0, occupied]
        points = histogram[1:, occupied].T / counts[:, None]
    if len(points) <= colors:
        return points.round().astype(np.uint8)
    if method == "Pillow":
        # One representative per occupied bin plus proportional repeats.
        repeats = 1 + counts * 65536 // counts.sum()
        samples = np.repeat(points.round().astype(np.uint8), repeats, axis=0)
        palette = Image.fromarray(samples[None]).quantize(colors=colors)
        return np.asarray(palette.getpalette(), dtype=np.uint8).reshape(-1, 3)

    # Farthest-first seeds retain isolated colors without a random seed.
    centers = np.empty((colors, 3))
    distance = np.full(len(points), np.inf)
    index = counts.argmax()
    for center in centers:
        center[:] = points[index]
        np.minimum(distance, np.square(points - center).sum(axis=1), out=distance)
        index = distance.argmax()
    for _ in range(20):
        labels = _nearest(centers, points)
        mass = np.zeros(colors)
        sums = np.zeros_like(centers)
        np.add.at(mass, labels, counts)
        np.add.at(sums, labels, points * counts[:, None])
        updated = np.divide(sums, mass[:, None], out=centers.copy(), where=mass[:, None] > 0)
        if np.array_equal(updated, centers):
            break
        centers = updated
    return centers.round().astype(np.uint8)


def _nearest(centers: np.ndarray, points: np.ndarray) -> np.ndarray:
    # Pillow's palette cache groups adjacent RGB values, which loses exact mask colors.
    tree = importlib.import_module("scipy.spatial").cKDTree(centers)
    labels = np.empty(len(points), dtype=np.intp)
    for start in range(0, len(points), 65536):
        labels[start : start + 65536] = tree.query(points[start : start + 65536])[1]
    return labels


class ImageQuantize(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        palette_type = TypeExpr.list_of(TypeExpr.concrete(COLOR_TYPE))
        supplied = Formula("linked(palette)")
        reason = "Disconnect the palette to learn colors from this image."
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.image.image_quantize",
                display_name="Quantize Image",
                category="image/filters",
                body=(
                    Input("image", _IMAGE, accepts_edits=True),
                    Input(
                        "palette",
                        palette_type,
                        required=False,
                        tooltip=(
                            "Use 1 to 256 supplied colors instead of the colors, method and "
                            "scope settings. Keep the image's alpha."
                        ),
                    ),
                    replace(
                        _number("colors", _INT, 256, 1, 256, 1),
                        disabled=supplied,
                        disabled_reason=reason,
                    ),
                    Input(
                        "method",
                        _COMBO,
                        default="Pillow",
                        disabled=supplied,
                        disabled_reason=reason,
                        widget=ComboWidget(options=("Pillow", "K-means")),
                        tooltip=(
                            "Pillow splits the color range. K-means repeatedly refines "
                            "color centers for a repeatable result."
                        ),
                    ),
                    Input(
                        "scope",
                        _COMBO,
                        default="per image",
                        disabled=supplied,
                        disabled_reason=reason,
                        widget=ComboWidget(options=("per image", "shared")),
                        tooltip=(
                            "Learn separately for each image or share one palette across "
                            "all frames to reduce flicker."
                        ),
                    ),
                    Input(
                        "dither",
                        _COMBO,
                        widget=ComboWidget(tuple(ComboOption(mode) for mode in _DITHER_MODES)),
                        tooltip=(
                            "None uses the nearest palette color. Floyd-Steinberg spreads color "
                            "error to neighbors. Bayer uses a repeating pattern to soften bands."
                        ),
                    ),
                    Output("IMAGE", _IMAGE),
                    Output(
                        "palette_colors",
                        palette_type,
                        label="palette",
                        tooltip="Reuse the shared palette or the first image's palette.",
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
            return np.block([[matrix - 1.5, matrix + 0.5], [matrix + 1.5, matrix - 0.5]]) / quotient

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
    def execute(
        cls,
        *,
        image: Any,
        colors: int,
        dither: str,
        method: str = "Pillow",
        scope: str = "per image",
        palette: list[str] | None = None,
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        if (
            not 1 <= colors <= 256
            or method not in ("Pillow", "K-means")
            or scope not in ("per image", "shared")
            or dither not in _DITHER_MODES
        ):
            raise ValueError("Invalid quantization settings")
        needed = needed_outputs()
        render = needed is None or "IMAGE" in needed
        deferred = is_edited_image(image)
        if not image.shape[0]:
            raise ValueError("Quantize Image needs a known, positive frame count")
        if deferred and render and math.prod(image.shape) * 4 > IMAGE_WORKING_SET_LIMIT_BYTES:
            raise ValueError(
                "Quantized image output exceeds the image working set. Learn a shared "
                "palette first, then apply it to shorter batches."
            )

        def frames() -> Iterator[tuple[Any, np.ndarray]]:
            with image.open_window() if deferred else nullcontext() as reader:
                for i in range(image.shape[0]):
                    frame = materialize_image(reader.read(i, 1) if reader else image[i : i + 1])[0]
                    yield (
                        frame,
                        (frame[..., :3].detach().clamp(0, 1) * 255)
                        .to(device="cpu", dtype=torch.uint8)
                        .numpy(),
                    )

        shared = None
        if palette is not None:
            if not 1 <= len(palette) <= 256:
                raise ValueError("A palette must contain 1 to 256 colors")
            shared = np.rint(np.array([parse_color(c)[:3] for c in palette]) * 255).astype(np.uint8)
        elif scope == "shared":
            shared = _learn_palette((rgb for _, rgb in frames()), colors, method)
        result = None
        first = shared
        if render or shared is None:
            for i, (frame, rgb) in enumerate(frames()):
                source = Image.fromarray(rgb)
                entries = shared
                if entries is None:
                    if method == "Pillow":
                        entries = np.asarray(
                            source.quantize(colors=colors).getpalette(), dtype=np.uint8
                        ).reshape(-1, 3)
                    else:
                        entries = _learn_palette([rgb], colors, method)
                if first is None:
                    first = entries
                if not render:
                    break
                if result is None:
                    result = frame.new_empty(image.shape)
                if dither == "none":
                    mapped = entries[_nearest(entries, rgb.reshape(-1, 3))].reshape(rgb.shape)
                else:
                    table = Image.new("P", (1, 1))
                    table.putpalette(entries.tobytes())
                    if dither.startswith("bayer"):
                        quantized = cls.bayer(source, table, int(dither.split("-")[-1]))
                    else:
                        quantized = source.quantize(
                            palette=table, dither=Image.Dither.FLOYDSTEINBERG
                        )
                    mapped = np.array(quantized.convert("RGB"))
                result[i, ..., :3] = torch.from_numpy(mapped).float() / 255
                if frame.shape[-1] == 4:
                    result[i, ..., 3] = frame[..., 3]
        assert first is not None
        outputs = {"palette_colors": ["#" + row.tobytes().hex() for row in first]}
        if result is not None:
            outputs["IMAGE"] = result
        return cls.outputs(**outputs)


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
                        label="Sharpening",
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
