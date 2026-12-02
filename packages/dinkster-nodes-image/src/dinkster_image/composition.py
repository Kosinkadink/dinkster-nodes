"""Deterministic CPU image compositing over BHWC NumPy arrays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    Output,
    Section,
    annotate_mask,
    copy_media_semantics,
)

from .geometry import (
    IMAGE,
    MASK,
)
from .migration import with_mask_polarity
from .support import Interpolation, normalize_mask_polarity
from .support import combo_input as _combo
from .support import image_array as _image_array
from .support import mask_array as _mask_array
from .support import resize_array as _resize_array

PORTER_DUFF_MODES = (
    "ADD",
    "CLEAR",
    "DARKEN",
    "DST",
    "DST_ATOP",
    "DST_IN",
    "DST_OUT",
    "DST_OVER",
    "LIGHTEN",
    "MULTIPLY",
    "OVERLAY",
    "SCREEN",
    "SRC",
    "SRC_ATOP",
    "SRC_IN",
    "SRC_OUT",
    "SRC_OVER",
    "XOR",
)


def _repeat_batch(array: np.ndarray, batch: int) -> np.ndarray:
    return np.ascontiguousarray(array[np.arange(batch) % array.shape[0]])


def _reconcile_batches(
    arrays: Sequence[tuple[str, np.ndarray]],
    policy: str,
    *,
    destination_batch: int | None = None,
) -> tuple[np.ndarray, ...]:
    sizes = tuple(int(array.shape[0]) for _, array in arrays)
    if policy == "strict":
        if len(set(sizes)) != 1:
            raise ValueError(f"strict batch policy requires equal batches, got {sizes}")
        batch = sizes[0]
    elif policy == "singleton_broadcast":
        batch = max(sizes)
        invalid = tuple(size for size in sizes if size not in (1, batch))
        if invalid:
            raise ValueError(
                f"singleton_broadcast requires each batch to be 1 or {batch}, got {sizes}"
            )
    elif policy == "destination_repeat":
        if destination_batch is None:
            raise ValueError("destination_repeat requires a destination batch")
        batch = destination_batch
    elif policy == "truncate_to_shortest":
        batch = min(sizes)
    else:
        raise ValueError(f"unknown batch policy: {policy}")

    reconciled: list[np.ndarray] = []
    for _, array in arrays:
        if array.shape[0] == batch:
            reconciled.append(array)
        elif policy == "singleton_broadcast" and array.shape[0] == 1:
            reconciled.append(np.broadcast_to(array, (batch, *array.shape[1:])))
        elif policy == "strict":
            raise AssertionError("strict batches were validated above")
        elif policy == "truncate_to_shortest":
            reconciled.append(array[:batch])
        else:
            reconciled.append(_repeat_batch(array, batch))
    return tuple(reconciled)


def _center_crop_resize(
    array: np.ndarray,
    width: int,
    height: int,
    interpolation: Interpolation,
) -> np.ndarray:
    source_height, source_width = int(array.shape[1]), int(array.shape[2])
    source_aspect = source_width / source_height
    target_aspect = width / height
    left = top = 0
    if source_aspect > target_aspect:
        left = round((source_width - source_width * (target_aspect / source_aspect)) / 2)
    elif source_aspect < target_aspect:
        top = round((source_height - source_height * (source_aspect / target_aspect)) / 2)
    cropped = array[:, top : source_height - top, left : source_width - left, ...]
    return _resize_array(cropped, width, height, interpolation)


def _porter_duff(
    source: np.ndarray,
    source_opacity: np.ndarray,
    destination: np.ndarray,
    destination_opacity: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    source_premultiplied = source * source_opacity
    destination_premultiplied = destination * destination_opacity
    if mode == "ADD":
        output_opacity = np.clip(source_opacity + destination_opacity, 0.0, 1.0)
        output = np.clip(source_premultiplied + destination_premultiplied, 0.0, 1.0)
    elif mode == "CLEAR":
        output_opacity = np.zeros_like(destination_opacity)
        output = np.zeros_like(destination_premultiplied)
    elif mode == "DARKEN":
        output_opacity = source_opacity + destination_opacity - source_opacity * destination_opacity
        output = (
            (1.0 - destination_opacity) * source_premultiplied
            + (1.0 - source_opacity) * destination_premultiplied
            + np.minimum(source_premultiplied, destination_premultiplied)
        )
    elif mode == "DST":
        output_opacity = destination_opacity
        output = destination_premultiplied
    elif mode == "DST_ATOP":
        output_opacity = source_opacity
        output = (
            source_opacity * destination_premultiplied
            + (1.0 - destination_opacity) * source_premultiplied
        )
    elif mode == "DST_IN":
        output_opacity = source_opacity * destination_opacity
        output = destination_premultiplied * source_opacity
    elif mode == "DST_OUT":
        output_opacity = (1.0 - source_opacity) * destination_opacity
        output = (1.0 - source_opacity) * destination_premultiplied
    elif mode == "DST_OVER":
        output_opacity = destination_opacity + (1.0 - destination_opacity) * source_opacity
        output = destination_premultiplied + (1.0 - destination_opacity) * source_premultiplied
    elif mode == "LIGHTEN":
        output_opacity = source_opacity + destination_opacity - source_opacity * destination_opacity
        output = (
            (1.0 - destination_opacity) * source_premultiplied
            + (1.0 - source_opacity) * destination_premultiplied
            + np.maximum(source_premultiplied, destination_premultiplied)
        )
    elif mode == "MULTIPLY":
        output_opacity = source_opacity * destination_opacity
        output = source_premultiplied * destination_premultiplied
    elif mode == "OVERLAY":
        output_opacity = source_opacity + destination_opacity - source_opacity * destination_opacity
        output = np.where(
            2.0 * destination_premultiplied < destination_opacity,
            2.0 * source_premultiplied * destination_premultiplied,
            source_opacity * destination_opacity
            - 2.0
            * (destination_opacity - source_premultiplied)
            * (source_opacity - destination_premultiplied),
        )
    elif mode == "SCREEN":
        output_opacity = source_opacity + destination_opacity - source_opacity * destination_opacity
        output = (
            source_premultiplied
            + destination_premultiplied
            - source_premultiplied * destination_premultiplied
        )
    elif mode == "SRC":
        output_opacity = source_opacity
        output = source_premultiplied
    elif mode == "SRC_ATOP":
        output_opacity = destination_opacity
        output = (
            destination_opacity * source_premultiplied
            + (1.0 - source_opacity) * destination_premultiplied
        )
    elif mode == "SRC_IN":
        output_opacity = source_opacity * destination_opacity
        output = source_premultiplied * destination_opacity
    elif mode == "SRC_OUT":
        output_opacity = (1.0 - destination_opacity) * source_opacity
        output = (1.0 - destination_opacity) * source_premultiplied
    elif mode == "SRC_OVER":
        output_opacity = source_opacity + (1.0 - source_opacity) * destination_opacity
        output = source_premultiplied + (1.0 - source_opacity) * destination_premultiplied
    elif mode == "XOR":
        output_opacity = (1.0 - destination_opacity) * source_opacity + (
            1.0 - source_opacity
        ) * destination_opacity
        output = (1.0 - destination_opacity) * source_premultiplied + (
            1.0 - source_opacity
        ) * destination_premultiplied
    else:
        raise ValueError(f"unknown Porter-Duff mode: {mode}")
    straight = np.divide(
        output,
        output_opacity,
        out=np.zeros_like(output),
        where=output_opacity > 1e-5,
    )
    return np.clip(straight, 0.0, 1.0), output_opacity


class PorterDuffComposite(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_mask_polarity(
            NodeSchema(
                node_type="dinkster.image.porter_duff",
                display_name="Porter-Duff Composite",
                category="image/composition",
                body=(
                    Input("source", IMAGE),
                    Input("source_alpha_mask", MASK, mask_semantic="alpha"),
                    Input("destination", IMAGE),
                    Input("destination_alpha_mask", MASK, mask_semantic="alpha"),
                    _combo("mode", PORTER_DUFF_MODES, "SRC_OVER"),
                    _combo(
                        "alpha_mask_polarity",
                        ("transparency", "opacity"),
                        "transparency",
                    ),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _combo(
                                "batch_policy",
                                ("singleton_broadcast", "strict", "truncate_to_shortest"),
                                "singleton_broadcast",
                            ),
                        ),
                    ),
                    Output("image", IMAGE, preview=True),
                    Output("alpha_mask", MASK, preview=True, mask_semantic="alpha"),
                ),
                search_terms=("alpha composite", "PorterDuffImageComposite", "premultiplied alpha"),
            )
        )

    @classmethod
    def execute(
        cls,
        *,
        source: object,
        source_alpha_mask: object,
        destination: object,
        destination_alpha_mask: object,
        mode: str = "SRC_OVER",
        mask_polarity: str = "transparency",
        batch_policy: str = "singleton_broadcast",
    ) -> Mapping[str, object]:
        mask_polarity = normalize_mask_polarity(mask_polarity)
        if mask_polarity not in ("transparency", "coverage"):
            raise ValueError(f"unknown alpha mask polarity: {mask_polarity}")
        source_array = _image_array(source, subject="source")
        destination_array = _image_array(destination, subject="destination")
        if source_array.shape[3] != destination_array.shape[3]:
            raise ValueError(
                "source and destination channels must match, got "
                f"{source_array.shape[3]} and {destination_array.shape[3]}"
            )
        source_alpha = _mask_array(source_alpha_mask, subject="source_alpha_mask")
        destination_alpha = _mask_array(destination_alpha_mask, subject="destination_alpha_mask")
        destination_height, destination_width = destination_array.shape[1:3]
        if source_array.shape[1:3] != destination_array.shape[1:3]:
            source_array = _center_crop_resize(
                source_array, destination_width, destination_height, "bicubic"
            )
        if source_alpha.shape[1:3] != destination_array.shape[1:3]:
            source_alpha = _center_crop_resize(
                source_alpha, destination_width, destination_height, "bicubic"
            )
        if destination_alpha.shape[1:3] != destination_array.shape[1:3]:
            destination_alpha = _center_crop_resize(
                destination_alpha, destination_width, destination_height, "bicubic"
            )
        source_array, source_alpha, destination_array, destination_alpha = _reconcile_batches(
            (
                ("source", source_array),
                ("source_alpha_mask", source_alpha),
                ("destination", destination_array),
                ("destination_alpha_mask", destination_alpha),
            ),
            batch_policy,
        )
        source_opacity = source_alpha[..., None]
        destination_opacity = destination_alpha[..., None]
        if mask_polarity == "transparency":
            source_opacity = 1.0 - source_opacity
            destination_opacity = 1.0 - destination_opacity
        image, opacity = _porter_duff(
            source_array,
            source_opacity,
            destination_array,
            destination_opacity,
            mode,
        )
        alpha_mask = opacity[..., 0]
        if mask_polarity == "transparency":
            alpha_mask = 1.0 - alpha_mask
        return cls.outputs(
            image=copy_media_semantics(destination, np.ascontiguousarray(image)),
            alpha_mask=annotate_mask(
                np.ascontiguousarray(alpha_mask), polarity=mask_polarity, semantic="alpha"
            ),
        )


COMPOSITION_NODES: tuple[type[Node], ...] = (PorterDuffComposite,)


__all__ = [
    "COMPOSITION_NODES",
    "PORTER_DUFF_MODES",
    "PorterDuffComposite",
]
