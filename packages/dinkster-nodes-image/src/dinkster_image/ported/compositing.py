"""Native ComfyUI Porter-Duff and alpha-channel nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from enum import Enum
from typing import Any

from dinkster_api.v1 import (
    ComboOption,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    Output,
    Record,
    ReplacementCase,
    ReplacementRule,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
)
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import MASK as _MASK


class PorterDuffMode(Enum):
    ADD = 0
    CLEAR = 1
    DARKEN = 2
    DST = 3
    DST_ATOP = 4
    DST_IN = 5
    DST_OUT = 6
    DST_OVER = 7
    LIGHTEN = 8
    MULTIPLY = 9
    OVERLAY = 10
    SCREEN = 11
    SRC = 12
    SRC_ATOP = 13
    SRC_IN = 14
    SRC_OUT = 15
    SRC_OVER = 16
    XOR = 17


def _porter_duff_composite(
    source_image: Any,
    source_alpha: Any,
    destination_image: Any,
    destination_alpha: Any,
    mode: PorterDuffMode,
) -> tuple[Any, Any]:
    torch = importlib.import_module("torch")
    source_alpha = 1 - source_alpha
    destination_alpha = 1 - destination_alpha
    source_image = source_image * source_alpha
    destination_image = destination_image * destination_alpha

    if mode == PorterDuffMode.ADD:
        output_alpha = torch.clamp(source_alpha + destination_alpha, 0, 1)
        output_image = torch.clamp(source_image + destination_image, 0, 1)
    elif mode == PorterDuffMode.CLEAR:
        output_alpha = torch.zeros_like(destination_alpha)
        output_image = torch.zeros_like(destination_image)
    elif mode == PorterDuffMode.DARKEN:
        output_alpha = source_alpha + destination_alpha - source_alpha * destination_alpha
        output_image = (
            (1 - destination_alpha) * source_image
            + (1 - source_alpha) * destination_image
            + torch.min(source_image * destination_alpha, destination_image * source_alpha)
        )
    elif mode == PorterDuffMode.DST:
        output_alpha = destination_alpha
        output_image = destination_image
    elif mode == PorterDuffMode.DST_ATOP:
        output_alpha = source_alpha
        output_image = source_alpha * destination_image + (1 - destination_alpha) * source_image
    elif mode == PorterDuffMode.DST_IN:
        output_alpha = source_alpha * destination_alpha
        output_image = destination_image * source_alpha
    elif mode == PorterDuffMode.DST_OUT:
        output_alpha = (1 - source_alpha) * destination_alpha
        output_image = (1 - source_alpha) * destination_image
    elif mode == PorterDuffMode.DST_OVER:
        output_alpha = destination_alpha + (1 - destination_alpha) * source_alpha
        output_image = destination_image + (1 - destination_alpha) * source_image
    elif mode == PorterDuffMode.LIGHTEN:
        output_alpha = source_alpha + destination_alpha - source_alpha * destination_alpha
        output_image = (
            (1 - destination_alpha) * source_image
            + (1 - source_alpha) * destination_image
            + torch.max(source_image * destination_alpha, destination_image * source_alpha)
        )
    elif mode == PorterDuffMode.MULTIPLY:
        output_alpha = source_alpha + destination_alpha - source_alpha * destination_alpha
        output_image = (
            (1 - destination_alpha) * source_image
            + (1 - source_alpha) * destination_image
            + source_image * destination_image
        )
    elif mode == PorterDuffMode.OVERLAY:
        output_alpha = source_alpha + destination_alpha - source_alpha * destination_alpha
        overlap = torch.where(
            2 * destination_image < destination_alpha,
            2 * source_image * destination_image,
            source_alpha * destination_alpha
            - 2 * (source_alpha - source_image) * (destination_alpha - destination_image),
        )
        output_image = (
            (1 - destination_alpha) * source_image
            + (1 - source_alpha) * destination_image
            + overlap
        )
    elif mode == PorterDuffMode.SCREEN:
        output_alpha = source_alpha + destination_alpha - source_alpha * destination_alpha
        output_image = source_image + destination_image - source_image * destination_image
    elif mode == PorterDuffMode.SRC:
        output_alpha = source_alpha
        output_image = source_image
    elif mode == PorterDuffMode.SRC_ATOP:
        output_alpha = destination_alpha
        output_image = destination_alpha * source_image + (1 - source_alpha) * destination_image
    elif mode == PorterDuffMode.SRC_IN:
        output_alpha = source_alpha * destination_alpha
        output_image = source_image * destination_alpha
    elif mode == PorterDuffMode.SRC_OUT:
        output_alpha = (1 - destination_alpha) * source_alpha
        output_image = (1 - destination_alpha) * source_image
    elif mode == PorterDuffMode.SRC_OVER:
        output_alpha = source_alpha + (1 - source_alpha) * destination_alpha
        output_image = source_image + (1 - source_alpha) * destination_image
    elif mode == PorterDuffMode.XOR:
        output_alpha = (1 - destination_alpha) * source_alpha + (
            1 - source_alpha
        ) * destination_alpha
        output_image = (1 - destination_alpha) * source_image + (
            1 - source_alpha
        ) * destination_image
    else:
        raise ValueError(f"Unsupported Porter-Duff mode: {mode}")

    output_image = torch.where(
        output_alpha > 1e-5, output_image / output_alpha, torch.zeros_like(output_image)
    )
    return torch.clamp(output_image, 0, 1), 1 - output_alpha


class PorterDuffImageComposite(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.porter_duff_image_composite",
            display_name="Porter-Duff Image Composite",
            category="image/compositing",
            search_terms=(
                "alpha composite",
                "blend modes",
                "layer blend",
                "transparency blend",
                "PorterDuffImageComposite",
            ),
            body=(
                Input("source", _IMAGE),
                Input("source_alpha", _MASK),
                Input("destination", _IMAGE),
                Input("destination_alpha", _MASK),
                Input(
                    "mode",
                    _COMBO,
                    default=PorterDuffMode.DST.name,
                    widget=ComboWidget(tuple(ComboOption(mode.name) for mode in PorterDuffMode)),
                ),
                batch_resize_section(
                    counts=True, reference="destination", input_labels=("destination", "source")
                ),
                Output("IMAGE", _IMAGE),
                Output("MASK", _MASK),
            ),
            replacements=(
                ReplacementRule(
                    "PorterDuffImageComposite",
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.porter_duff_image_composite",
                            slot_variants={"if_sizes_differ": "resize to the destination"},
                            inputs={
                                **{
                                    name: MappingSource.copy(name)
                                    for name in (
                                        "source",
                                        "source_alpha",
                                        "destination",
                                        "destination_alpha",
                                        "mode",
                                    )
                                },
                                "if_sizes_differ.method": MappingSource.constant("bicubic"),
                                "if_sizes_differ.antialias": MappingSource.constant(False),
                                "if_sizes_differ.fit": MappingSource.constant("fill and crop"),
                                "if_counts_differ": MappingSource.constant("stop at the shorter"),
                            },
                            outputs={"IMAGE": "IMAGE", "MASK": "MASK"},
                        ),
                    ),
                ),
            ),
        )
        return schema

    @classmethod
    def execute(
        cls,
        *,
        source: Any,
        source_alpha: Any,
        destination: Any,
        destination_alpha: Any,
        mode: str,
        if_sizes_differ: Record | None = None,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        source, destination = match_image_channels(
            [materialize_image(source), materialize_image(destination)],
            kind="join",
            node="Porter-Duff Image Composite",
        )
        source_alpha = materialize_image(source_alpha)
        destination_alpha = materialize_image(destination_alpha)
        destination, source, destination_alpha, source_alpha = match_batch_counts(
            [destination, source, destination_alpha, source_alpha], if_counts_differ
        )
        mask_policy = if_sizes_differ
        if mask_policy is not None and mask_policy.key != "stop":
            mask_policy = Record("resize to the first", dict(mask_policy))
        source_alpha = match_media_sizes(
            [source_alpha], mask_policy, target_size=source.shape[1:3]
        )[0]
        destination_alpha = match_media_sizes(
            [destination_alpha], mask_policy, target_size=destination.shape[1:3]
        )[0]
        destination, source = match_media_sizes(
            [destination, source], if_sizes_differ, reference="destination"
        )
        destination_alpha, source_alpha = match_media_sizes(
            [destination_alpha, source_alpha], mask_policy, target_size=destination.shape[1:3]
        )
        image, alpha = _porter_duff_composite(
            source,
            source_alpha.unsqueeze(-1),
            destination,
            destination_alpha.unsqueeze(-1),
            PorterDuffMode[mode],
        )
        return cls.outputs(IMAGE=image, MASK=alpha.squeeze(-1))


class SplitImageWithAlpha(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.split_image_with_alpha",
            display_name="Split Image with Alpha",
            category="image/compositing",
            search_terms=("extract alpha", "separate transparency", "remove alpha"),
            body=(Input("image", _IMAGE), Output("IMAGE", _IMAGE), Output("MASK", _MASK)),
        )
        return with_identity_replacement(schema, "SplitImageWithAlpha")

    @classmethod
    def execute(cls, *, image: Any) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        image = materialize_image(image)
        images = [item[:, :, :3] for item in image]
        alphas = [
            item[:, :, 3] if item.shape[2] > 3 else torch.ones_like(item[:, :, 0]) for item in image
        ]
        return cls.outputs(IMAGE=torch.stack(images), MASK=1.0 - torch.stack(alphas))


class SplitImageChannels(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.image.split_image_channels",
                display_name="Split Image Channels",
                tables={
                    "shared_compute_v1": {
                        "scratch": "0",
                        "outputs": {
                            "red": "image.pixels * 12",
                            "green": "image.pixels * 12",
                            "blue": "image.pixels * 12",
                            "alpha": "image.pixels * 4",
                        },
                    }
                },
                category="image/compositing",
                description="Splits an image into red, green, and blue images and an alpha mask.",
                search_terms=("grayscale", "extract channels", "RGB channels"),
                body=(
                    Input("image", _IMAGE),
                    Output("red", _IMAGE),
                    Output("green", _IMAGE),
                    Output("blue", _IMAGE),
                    Output("alpha", _MASK),
                ),
            ),
            "SplitImageChannels",
        )

    @classmethod
    def execute(cls, *, image: Any) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        image = materialize_image(image)
        if image.shape[-1] == 1:
            image = image.expand(*image.shape[:-1], 3)
        alpha = 1.0 - image[..., 3] if image.shape[-1] > 3 else torch.zeros_like(image[..., 0])
        shape = (*image.shape[:-1], 3)
        return cls.outputs(
            red=image[..., 0:1].expand(shape),
            green=image[..., 1:2].expand(shape),
            blue=image[..., 2:3].expand(shape),
            alpha=alpha,
        )


class JoinImageWithAlpha(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.join_image_with_alpha",
            display_name="Join Image with Alpha",
            category="image/compositing",
            search_terms=("add transparency", "apply alpha", "composite alpha", "RGBA"),
            body=(
                Input("image", _IMAGE),
                Input("alpha", _MASK),
                batch_resize_section(counts=True, input_labels=("image", "alpha")),
                Output("IMAGE", _IMAGE),
            ),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    from_type="JoinImageWithAlpha",
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={
                                "image": MappingSource.copy("image"),
                                "alpha": MappingSource.copy("alpha"),
                                "if_sizes_differ.method": MappingSource.constant("bilinear"),
                                "if_sizes_differ.antialias": MappingSource.constant(False),
                                "if_sizes_differ.fit": MappingSource.constant("stretch"),
                            },
                            slot_variants={"if_sizes_differ": "resize to the first"},
                            outputs={"IMAGE": "IMAGE"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        image: Any,
        alpha: Any,
        if_sizes_differ: Record | None = None,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        image = match_image_channels(
            [materialize_image(image)], kind="color", node="Join Image with Alpha"
        )[0]
        alpha = materialize_image(alpha)
        full_precision = (
            if_sizes_differ is not None
            and if_sizes_differ.get("method") == "lanczos (full precision)"
        )
        if full_precision:
            # Invert and scale before filtering to preserve saved alpha at byte boundaries.
            alpha = 255.0 * (1.0 - alpha.float())
        image, alpha = match_media_sizes(
            match_batch_counts([image, alpha.to(image)], if_counts_differ), if_sizes_differ
        )
        alpha = alpha / 255.0 if full_precision else 1.0 - alpha
        return cls.outputs(IMAGE=torch.cat((image, alpha.unsqueeze(-1)), dim=-1))
