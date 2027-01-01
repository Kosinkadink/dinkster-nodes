"""ComfyUI-compatible image file nodes backed by mounted assets."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from dataclasses import replace

from dinkster_api.v1 import (
    ASSET_TYPE,
    COLOR_TYPE,
    IMAGE_TYPE,
    IMAGE_WORKING_SET_LIMIT_BYTES,
    AssetRef,
    AssetWidget,
    ColorWidget,
    CustomWidgetDescriptor,
    Editor,
    FileReader,
    Input,
    LocalAssetRef,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Record,
    SourceFilenameSpec,
    TypeExpr,
    render_image_png,
    report_preview,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    batch_target_size,
    composite_output_channels,
    match_image_channels,
    match_media_sizes,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MASK as _MASK
from dinkster_pack_helpers.image_file_tools import check_dimensions, image_batch

_IMAGE_MEDIA_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif", "image/tiff")


class Painter(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.painter",
            display_name="Painter",
            category="image",
            body=(
                Input("image", _IMAGE, required=False, default=None),
                Input(
                    "mask",
                    TypeExpr.union(ASSET_TYPE, IMAGE_TYPE),
                    required=False,
                    default=None,
                    widget=AssetWidget(_IMAGE_MEDIA_TYPES, kind="media/image", allow_upload=True),
                    source_filename=SourceFilenameSpec("media/image", "input"),
                    file_reader=FileReader("dinkster.image.load_image", "image", "images"),
                ),
                Editor(
                    "painter",
                    CustomWidgetDescriptor(
                        "PAINTER",
                        writes={"mask": "mask"},
                        reads={
                            "width": "width",
                            "height": "height",
                            "image": "image",
                            "bg_color": "bg_color",
                        },
                    ),
                ),
                *(
                    Input(
                        name,
                        _INT,
                        default=512,
                        widget=NumberWidget(min=64, max=4096, step=64),
                        pin=False,
                        hidden=True,
                    )
                    for name in ("width", "height")
                ),
                Input(
                    "bg_color",
                    TypeExpr.concrete(COLOR_TYPE),
                    default="#000000",
                    widget=ColorWidget(),
                ),
                batch_resize_section(input_labels=("image", "mask")),
                Output("IMAGE", _IMAGE),
                Output("MASK", _MASK),
            ),
            emits_previews=True,
        )
        schema = with_identity_replacement(schema, "Painter")
        rule = schema.replacements[0]
        case = rule.cases[-1]
        inputs = dict(case.inputs)
        inputs.update(
            {
                "if_sizes_differ.method": MappingSource.constant("lanczos"),
                "if_sizes_differ.antialias": MappingSource.constant(False),
                "if_sizes_differ.fit": MappingSource.constant("stretch"),
            }
        )
        return replace(
            schema,
            replacements=(replace(rule, cases=(replace(case, inputs=tuple(inputs.items())),)),),
        )

    @classmethod
    def execute(
        cls,
        *,
        mask: object = None,
        width: int = 512,
        height: int = 512,
        bg_color: str = "#000000",
        image: object = None,
        if_sizes_differ: Record | None = None,
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        numpy = importlib.import_module("numpy")
        if image is not None:
            base_image = image_batch(image, channels=(1, 2, 3, 4))[:1]
            height, width = base_image.shape[1:3]
        else:
            check_dimensions(width, height)
            color = bg_color.lstrip("#")
            rgb = (
                tuple(int(color[index : index + 2], 16) / 255.0 for index in (0, 2, 4))
                if len(color) == 6
                else (0.0, 0.0, 0.0)
            )
            base_image = torch.zeros((1, height, width, 3), dtype=torch.float32)
            for channel, value in enumerate(rgb):
                base_image[..., channel] = value
        # The first-frame view retains the entire input storage. Reserve target
        # RGBA/resampling, NumPy arithmetic, IMAGE/MASK and PNG encoding scratch.
        peak_bytes = (
            base_image.untyped_storage().nbytes()
            + width * height * 48 * max(4, base_image.element_size())
            + 32_768
        )
        if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
            raise ValueError("Painter exceeds the image working-set limit")
        if mask is None:
            out_image = match_image_channels([base_image], kind="preserve", node="Painter")[0]
            mask_tensor = torch.zeros((1, height, width), dtype=torch.float32)
        else:
            if not isinstance(mask, (AssetRef, LocalAssetRef)):
                painted = image_batch(mask, channels=(1, 2, 3, 4))[:1]
                peak_bytes += painted.untyped_storage().nbytes()
            else:
                if mask.size > IMAGE_WORKING_SET_LIMIT_BYTES:
                    raise ValueError("Painter mask exceeds the input byte limit")
                image_module = importlib.import_module("PIL.Image")
                with mask.open() as handle:
                    source_bytes = os.fstat(handle.fileno()).st_size
                    if source_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
                        raise ValueError("Painter mask exceeds the input byte limit")
                    with image_module.open(handle) as source:
                        check_dimensions(*source.size)
                        # Decode/conversion and retained source pixels coexist with output scratch.
                        peak_bytes += source.width * source.height * 96 + max(
                            mask.size, source_bytes
                        )
                        if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
                            raise ValueError("Painter exceeds the image working-set limit")
                        pixels = numpy.array(source.convert("RGBA")).astype(numpy.float32) / 255.0
                painted = torch.from_numpy(pixels).unsqueeze(0)
            target_height, target_width = batch_target_size(
                [(height, width), tuple(painted.shape[1:3])], if_sizes_differ, "pictures"
            )
            peak_bytes += (
                max(0, target_height * target_width - height * width)
                * 48
                * max(4, base_image.element_size())
            )
            if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
                raise ValueError("Painter exceeds the image working-set limit")
            original_base, original_painted = base_image, painted
            base_image, painted = match_media_sizes(
                match_image_channels([base_image, painted], kind="alpha", node="Painter"),
                if_sizes_differ,
            )
            base_image = base_image.to(painted.device)
            alpha, base_alpha = painted[..., 3:4], base_image[..., 3:4]
            output_alpha = alpha + base_alpha * (1 - alpha)
            premultiplied = painted[..., :3] * alpha + base_image[..., :3] * base_alpha * (
                1 - alpha
            )
            rgb = torch.where(output_alpha > 0, premultiplied / output_alpha.clamp_min(1e-12), 0)
            out_image = composite_output_channels(
                torch.cat((rgb, output_alpha), dim=-1), original_base, original_painted
            )
            mask_tensor = alpha[..., 0]
            height, width = target_height, target_width
        report_preview(render_image_png(out_image), mime="image/png", width=width, height=height)
        return cls.outputs(IMAGE=out_image, MASK=mask_tensor)


__all__ = [
    "Painter",
]
