"""Runtime layer values and stable source fingerprints for document migration."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from dinkster_api.v1 import (
    BLEND_MODES,
    COMPOSITOR_TYPE,
    MAX_COMPOSITOR_DIMENSION,
    MAX_COMPOSITOR_LAYERS,
    CompositorLayer,
    CompositorRecipe,
    CompositorTransform,
    coerce_compositor_recipe,
)
from dinkster_api.v1 import IMAGE_DOCUMENT_TYPE as LAYERS_TYPE

from .support import check_output_size


def _finite_number(value: object, subject: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{subject} must be a number")
    try:
        result = float(cast("int | float", value))
    except OverflowError as exc:
        raise ValueError(f"{subject} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{subject} must be finite")
    return result


def _validate_name(value: object, subject: str) -> None:
    if type(value) is not str or not 1 <= len(value) <= 256:
        raise ValueError(f"{subject} must contain 1 to 256 characters")
    if any("\ud800" <= character <= "\udfff" for character in value):
        raise ValueError(f"{subject} must not contain surrogate code points")


def _image_array(obj: object, subject: str) -> np.ndarray:
    array = np.asarray(obj, dtype=np.float32)
    if array.ndim != 4 or array.shape[0] < 1 or array.shape[3] not in (1, 3, 4):
        raise ValueError(f"{subject} must have non-empty BHWC shape with 1, 3, or 4 channels")
    if array.shape[1] < 1 or array.shape[2] < 1:
        raise ValueError(f"{subject} dimensions must be non-zero")
    check_output_size(tuple(int(size) for size in array.shape))
    return np.frombuffer(array.tobytes(order="C"), dtype=np.float32).reshape(array.shape)


def _mask_array(obj: object, subject: str) -> np.ndarray:
    array = np.asarray(obj, dtype=np.float32)
    if array.ndim != 3 or any(size < 1 for size in array.shape):
        raise ValueError(f"{subject} must have non-empty BHW shape")
    check_output_size((*tuple(int(size) for size in array.shape), 1))
    return np.frombuffer(array.tobytes(order="C"), dtype=np.float32).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class CompositorSourceLayer:
    """One runtime layer source with its native placement."""

    image: np.ndarray
    mask: np.ndarray | None
    name: str
    x: float
    y: float
    width: float
    height: float
    rotation: float = 0.0
    opacity: float = 1.0
    blend_mode: str = "normal"
    visible: bool = True
    flip_horizontal: bool = False
    flip_vertical: bool = False

    def __post_init__(self) -> None:
        image = _image_array(self.image, "layer image")
        mask = None if self.mask is None else _mask_array(self.mask, "layer mask")
        if mask is not None:
            if mask.shape[0] not in (1, image.shape[0]):
                raise ValueError("layer mask batch must be one or match the image batch")
            if mask.shape[1:3] != image.shape[1:3]:
                raise ValueError("layer mask dimensions must match the image dimensions")
        _validate_name(self.name, "layer name")
        values = {
            "layer x": self.x,
            "layer y": self.y,
            "layer width": self.width,
            "layer height": self.height,
            "layer rotation": self.rotation,
            "layer opacity": self.opacity,
        }
        normalized = {name: _finite_number(value, name) for name, value in values.items()}
        if not 1.0 <= normalized["layer width"] <= MAX_COMPOSITOR_DIMENSION:
            raise ValueError(f"layer width must be between 1 and {MAX_COMPOSITOR_DIMENSION}")
        if not 1.0 <= normalized["layer height"] <= MAX_COMPOSITOR_DIMENSION:
            raise ValueError(f"layer height must be between 1 and {MAX_COMPOSITOR_DIMENSION}")
        if not 0.0 <= normalized["layer opacity"] <= 1.0:
            raise ValueError("layer opacity must be between 0 and 1")
        if self.blend_mode not in BLEND_MODES:
            raise ValueError(f"unknown compositor blend mode: {self.blend_mode}")
        for field in ("visible", "flip_horizontal", "flip_vertical"):
            if type(getattr(self, field)) is not bool:
                raise TypeError(f"layer {field} must be a boolean")
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "x", normalized["layer x"])
        object.__setattr__(self, "y", normalized["layer y"])
        object.__setattr__(self, "width", normalized["layer width"])
        object.__setattr__(self, "height", normalized["layer height"])
        object.__setattr__(self, "rotation", normalized["layer rotation"])
        object.__setattr__(self, "opacity", normalized["layer opacity"])

    @property
    def frame_count(self) -> int:
        return int(self.image.shape[0])

    def frame(self, index: int) -> CompositorSourceLayer:
        mask_index = 0 if self.mask is not None and self.mask.shape[0] == 1 else index
        return CompositorSourceLayer(
            image=self.image[index : index + 1],
            mask=None if self.mask is None else self.mask[mask_index : mask_index + 1],
            name=self.name if self.frame_count == 1 else f"{self.name} {index + 1}",
            x=self.x,
            y=self.y,
            width=self.width,
            height=self.height,
            rotation=self.rotation,
            opacity=self.opacity,
            blend_mode=self.blend_mode,
            visible=self.visible,
            flip_horizontal=self.flip_horizontal,
            flip_vertical=self.flip_vertical,
        )


@dataclass(frozen=True)
class LayerStack:
    """Ordered runtime layers; pixel arrays never enter the document recipe."""

    layers: tuple[CompositorSourceLayer, ...]
    canvas_width: int | None = None
    canvas_height: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(cast("object", self.layers), tuple) or not self.layers:
            raise ValueError("layer stack must contain an immutable non-empty tuple")
        if any(type(layer) is not CompositorSourceLayer for layer in self.layers):
            raise TypeError("layer stack members must be CompositorSourceLayer values")
        if sum(layer.frame_count for layer in self.layers) > MAX_COMPOSITOR_LAYERS:
            raise ValueError(f"layer stack cannot exceed {MAX_COMPOSITOR_LAYERS} expanded layers")
        if (self.canvas_width is None) != (self.canvas_height is None):
            raise ValueError("layer stack canvas width and height must be declared together")
        if self.canvas_width is not None:
            for name, value in (
                ("canvas width", self.canvas_width),
                ("canvas height", self.canvas_height),
            ):
                if type(value) is not int or not 1 <= value <= MAX_COMPOSITOR_DIMENSION:
                    raise ValueError(f"{name} must be between 1 and {MAX_COMPOSITOR_DIMENSION}")

    def expanded(self) -> tuple[CompositorSourceLayer, ...]:
        return tuple(
            layer.frame(index) for layer in self.layers for index in range(layer.frame_count)
        )


def _source_layer_record(
    layer: CompositorSourceLayer,
    image_size: int,
    mask_size: int,
) -> dict[str, object]:
    return {
        "imageBytes": image_size,
        "maskBytes": mask_size,
        "name": layer.name,
        "x": layer.x,
        "y": layer.y,
        "width": layer.width,
        "height": layer.height,
        "rotation": layer.rotation,
        "opacity": layer.opacity,
        "blendMode": layer.blend_mode,
        "visible": layer.visible,
        "flipHorizontal": layer.flip_horizontal,
        "flipVertical": layer.flip_vertical,
    }


def source_layer_fingerprint(layer: CompositorSourceLayer) -> str:
    """Content and native placement fingerprint for recipe replay."""

    digest = hashlib.sha256()
    for label, array in ((b"image", layer.image), (b"mask", layer.mask)):
        digest.update(len(label).to_bytes(8, "big"))
        digest.update(label)
        if array is None:
            part = b"none"
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        else:
            contiguous = np.ascontiguousarray(array, dtype="<f4")
            shape = json.dumps(contiguous.shape, separators=(",", ":")).encode("ascii")
            pixels = memoryview(contiguous).cast("B")
            for part in (shape, pixels):
                digest.update(len(part).to_bytes(8, "big"))
                digest.update(part)
    placement = json.dumps(
        _source_layer_record(layer, 0, 0),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    digest.update(len(placement).to_bytes(8, "big"))
    digest.update(placement)
    return digest.hexdigest()


__all__ = [
    "BLEND_MODES",
    "COMPOSITOR_TYPE",
    "LAYERS_TYPE",
    "MAX_COMPOSITOR_DIMENSION",
    "MAX_COMPOSITOR_LAYERS",
    "CompositorLayer",
    "CompositorRecipe",
    "CompositorSourceLayer",
    "CompositorTransform",
    "LayerStack",
    "coerce_compositor_recipe",
    "source_layer_fingerprint",
]
