"""ComfyUI-compatible image file nodes backed by mounted assets."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    COLOR_TYPE,
    IMAGE_TYPE,
    IMAGE_WORKING_SET_LIMIT_BYTES,
    AssetError,
    AssetRef,
    AssetWidget,
    AssetWriter,
    ColorWidget,
    CustomWidgetDescriptor,
    Editor,
    FileReader,
    Input,
    LocalAssetRef,
    MappingSource,
    MountSnapshotWriter,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Record,
    SourceFilenameSpec,
    TypeExpr,
    annotate_image,
    annotate_mask,
    materialize_image,
    media_semantics,
    open_image_components,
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

_IMAGE_MEDIA_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif", "image/tiff")
_MAX_IMAGE_DIMENSION = 16_384
_MAX_IMAGE_FRAMES = 4096
_BATCH_CAPACITY_ERROR = (
    "decoded image batch exceeds the image working-set limit. "
    "Reduce the frame count or image size. For animations, use Load Video and Trim Video "
    "before converting to images."
)


def image_writer() -> AssetWriter:
    snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
    if not snapshot:
        raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
    return AssetWriter(MountSnapshotWriter(snapshot))


def _check_dimensions(width: int, height: int, *, bytes_per_pixel: int = 96) -> None:
    if min(width, height) < 1 or max(width, height) > _MAX_IMAGE_DIMENSION:
        raise ValueError(f"image dimensions must be between 1 and {_MAX_IMAGE_DIMENSION}")
    if width * height * bytes_per_pixel > IMAGE_WORKING_SET_LIMIT_BYTES:
        raise ValueError("decoded image exceeds the image working-set limit")


def check_save_shape(shape: Sequence[int | None], *, png: bool) -> None:
    if len(shape) != 4 or shape[3] not in (1, 3, 4):
        raise ValueError("images must be a [B,H,W,1|3|4] batch")
    count, height, width, _ = shape
    if count is None or height is None or width is None:
        raise ValueError("image batch must have known dimensions and frame count")
    if count > _MAX_IMAGE_FRAMES:
        raise ValueError("image batch exceeds the frame limit")
    # PNG uses one frame, with room for four float32 RGBA planes including
    # conversion and codec scratch. Other codecs retain their larger allowance.
    _check_dimensions(width, height, bytes_per_pixel=64 if png else 96)


def image_batch(images: Any, *, channels: tuple[int, ...] = (1, 3, 4)) -> Any:
    batch = materialize_image(images)
    if batch.ndim != 4 or batch.shape[0] < 1 or batch.shape[3] not in channels:
        raise ValueError(f"images must be a nonempty [B,H,W,{'|'.join(map(str, channels))}] batch")
    if batch.shape[0] > _MAX_IMAGE_FRAMES:
        raise ValueError("image batch exceeds the frame limit")
    _check_dimensions(int(batch.shape[2]), int(batch.shape[1]))
    # Unlike saving, these callers materialize the whole batch for processing.
    peak_bytes = batch.numel() * (4 * max(4, batch.element_size()) + 8)
    if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
        raise ValueError("image batch exceeds the image working-set limit")
    return batch


def load_image(
    asset: object, *, include_mask: bool = True, keep_alpha: bool = False
) -> tuple[Any, Any]:
    if not isinstance(asset, (AssetRef, LocalAssetRef)):
        batch = image_batch(asset)
        metadata = media_semantics(asset)
        preserve_precision = metadata.get("preserve_precision") is not False
        source_color = metadata.get("color")
        if not isinstance(source_color, Mapping):
            source_color = None
        color = cast(Mapping[str, object] | None, source_color)
        torch = importlib.import_module("torch")
        has_alpha = batch.shape[-1] == 4
        pixels = match_image_channels(
            [batch], kind="preserve" if keep_alpha else "color", needs_color=True, node="Load Image"
        )[0]
        image = annotate_image(pixels, color=color, preserve_precision=preserve_precision)
        if not include_mask:
            return image, None
        mask = (
            1.0 - batch[..., 3]
            if has_alpha
            else torch.zeros((batch.shape[0], 64, 64), dtype=batch.dtype, device=batch.device)
        )
        return image, annotate_mask(mask, preserve_precision=preserve_precision)
    if asset.size > IMAGE_WORKING_SET_LIMIT_BYTES:
        raise ValueError("image asset exceeds the input byte limit")
    with asset.open() as handle:
        if os.fstat(handle.fileno()).st_size > IMAGE_WORKING_SET_LIMIT_BYTES:
            raise ValueError("image asset exceeds the input byte limit")
        header = handle.read(12)
        animated_webp = False
        if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            image_module = importlib.import_module("PIL.Image")
            handle.seek(0)
            with image_module.open(handle) as source:
                _check_dimensions(*source.size)
                animated_webp = getattr(source, "n_frames", 1) > 1
    # FFmpeg exposes animated WebP as a zero-dimension stream. Select the
    # fixed-source fallback before decoder admission, without catching refusals.
    if animated_webp:
        return _load_webp(asset, include_mask=include_mask, keep_alpha=keep_alpha)
    torch = importlib.import_module("torch")
    images: list[Any] = []
    masks: list[Any] = []
    decoded_bytes = 0
    preserve_precision = False
    color: Mapping[str, object] | None = None
    # Retained outputs use at most half the budget, leaving the other half
    # for the next shared decoder frame and its conversion scratch.
    with open_image_components(
        asset,
        max_dimension=_MAX_IMAGE_DIMENSION,
        max_source_bytes=IMAGE_WORKING_SET_LIMIT_BYTES,
        max_working_set_bytes=IMAGE_WORKING_SET_LIMIT_BYTES // 2,
    ) as frames:
        for components in frames:
            preserve_precision |= components.preserve_precision
            if images and color != components.color:
                raise ValueError("image frames have different color semantics")
            color = components.color
            if len(images) >= _MAX_IMAGE_FRAMES:
                raise ValueError("image asset exceeds the frame limit")
            # RGB may retain its RGBA backing array; include that alpha storage
            # as well as the separately inverted output mask without copying RGB.
            decoded_bytes += components.pixels.nbytes
            if components.alpha is not None:
                decoded_bytes += components.alpha.nbytes
            if include_mask:
                decoded_bytes += (
                    components.alpha.nbytes if components.alpha is not None else 64 * 64 * 4
                )
            if decoded_bytes > IMAGE_WORKING_SET_LIMIT_BYTES // 2:
                raise ValueError(_BATCH_CAPACITY_ERROR)
            pixels = torch.from_numpy(components.pixels)
            if keep_alpha and components.alpha is not None:
                pixels = torch.cat((pixels, torch.from_numpy(components.alpha)), dim=-1)
            images.append(pixels)
            if include_mask:
                masks.append(
                    1.0 - torch.from_numpy(components.alpha[..., 0])
                    if components.alpha is not None
                    else torch.zeros((64, 64), dtype=torch.float32)
                )
            del components

    # The decoder is closed, so stacking can reuse its half of the budget.
    def batch_frames(values: list[Any]) -> Any:
        return values[0].unsqueeze(0) if len(values) == 1 else torch.stack(values)

    return (
        annotate_image(batch_frames(images), color=color, preserve_precision=preserve_precision),
        annotate_mask(batch_frames(masks), preserve_precision=preserve_precision)
        if include_mask
        else None,
    )


def _load_webp(
    asset: AssetRef | LocalAssetRef, *, include_mask: bool, keep_alpha: bool
) -> tuple[Any, Any]:
    image_module = importlib.import_module("PIL.Image")
    image_ops = importlib.import_module("PIL.ImageOps")
    image_sequence = importlib.import_module("PIL.ImageSequence")
    numpy = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    images: list[Any] = []
    masks: list[Any] = []
    decoded_bytes = 0
    with asset.open() as handle:
        if os.fstat(handle.fileno()).st_size > IMAGE_WORKING_SET_LIMIT_BYTES:
            raise ValueError("image asset exceeds the input byte limit")
        with image_module.open(handle) as source:
            _check_dimensions(*source.size)
            if getattr(source, "n_frames", 1) > _MAX_IMAGE_FRAMES:
                raise ValueError("image asset exceeds the frame limit")
            width = height = None
            for frame in image_sequence.Iterator(source):
                _check_dimensions(*frame.size)
                has_alpha = "A" in frame.getbands()
                frame_pixels = frame.width * frame.height
                channels = 4 if keep_alpha and has_alpha else 3
                frame_bytes = (
                    frame_pixels * channels + (frame_pixels if has_alpha else 64 * 64)
                ) * 4
                peak_bytes = 2 * (decoded_bytes + frame_bytes) + frame_pixels * 64
                if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
                    raise ValueError(_BATCH_CAPACITY_ERROR)
                frame = image_ops.exif_transpose(frame)
                if width is None:
                    width, height = frame.size
                if frame.size != (width, height):
                    continue
                decoded_bytes += frame_bytes
                pixels = frame.convert("RGBA" if channels == 4 else "RGB")
                images.append(torch.from_numpy(numpy.asarray(pixels, dtype=numpy.float32) / 255.0))
                if not include_mask:
                    continue
                if has_alpha:
                    alpha = numpy.asarray(frame.getchannel("A"), dtype=numpy.float32) / 255.0
                    masks.append(1.0 - torch.from_numpy(alpha))
                else:
                    masks.append(torch.zeros((64, 64), dtype=torch.float32))
    if not images:
        raise ValueError("image contains no readable frames")
    return (
        annotate_image(torch.stack(images), preserve_precision=False),
        annotate_mask(torch.stack(masks), preserve_precision=False) if include_mask else None,
    )


def load_image_batch(
    assets: Sequence[AssetRef | LocalAssetRef], *, include_masks: bool, keep_alpha: bool
) -> tuple[Any, Any]:
    """Fill one batch in file/frame order, retaining only decoder scratch beside it."""
    if not assets:
        raise ValueError("No pictures in this folder.")
    torch = importlib.import_module("torch")
    image_module = importlib.import_module("PIL.Image")
    image_ops = importlib.import_module("PIL.ImageOps")
    numpy = importlib.import_module("numpy")
    counts: list[int] = []
    for asset in assets:
        if asset.size > IMAGE_WORKING_SET_LIMIT_BYTES:
            raise ValueError("image asset exceeds the input byte limit")
        if asset.media_type in {"image/x-exr", "image/exr", "image/vnd.radiance"}:
            counts.append(1)
        else:
            with asset.open() as handle, image_module.open(handle) as source:
                # The shared decoder checks still PNGs against their actual pixel format.
                _check_dimensions(
                    *source.size, bytes_per_pixel=64 if source.format == "PNG" else 96
                )
                counts.append(getattr(source, "n_frames", 1))
    count = sum(counts)
    if count > _MAX_IMAGE_FRAMES:
        raise ValueError("image batch exceeds the frame limit")
    result = None
    masks: Any = None
    position = 0
    preserve_precision = False
    color: Mapping[str, object] | None = None
    fitting = Record(
        "resize to the first",
        {"method": "lanczos", "antialias": False, "fit": "fill and crop"},
    )

    def put(image: Any, alpha: Any = None, frame_color: Mapping[str, object] | None = None) -> None:
        nonlocal result, masks, position, color
        if position and color != frame_color:
            raise ValueError("image frames have different color semantics")
        color = frame_color
        if position >= count:
            raise ValueError("image frame count changed while loading")
        if result is None or (alpha is not None and keep_alpha and result.shape[-1] == 3):
            height, width = image.shape[:2] if result is None else result.shape[1:3]
            channels = 4 if keep_alpha and alpha is not None else 3
            # Leave half for decoder scratch, including while promoting an RGB prefix.
            previous = 0 if result is None else result.numel()
            mask_size = (height * width if alpha is not None else 64 * 64) if include_masks else 0
            elements = count * (height * width * channels + mask_size) + previous
            if elements * 4 > IMAGE_WORKING_SET_LIMIT_BYTES // 2:
                raise ValueError(_BATCH_CAPACITY_ERROR)
            output = torch.empty((count, height, width, channels), dtype=torch.float32)
            if result is not None:
                output[:position, ..., :3].copy_(result[:position])
                output[:position, ..., 3].fill_(1)
            result = output
            if include_masks and masks is None:
                size = (height, width) if alpha is not None else (64, 64)
                masks = torch.zeros((count, *size), dtype=torch.float32)
        if image.shape[:2] != result.shape[1:3]:
            # Pillow's RGBA Lanczos filters premultiplied color before alpha is inverted.
            if alpha is not None:
                image = torch.cat((image, alpha.unsqueeze(-1)), dim=-1)
            image = match_media_sizes(
                [image.unsqueeze(0)], fitting, target_size=tuple(result.shape[1:3])
            )[0][0]
            if alpha is not None:
                image, alpha = image[..., :3], image[..., 3]
        result[position, ..., :3].copy_(image)
        if result.shape[-1] == 4:
            result[position, ..., 3] = alpha if alpha is not None else 1.0
        if include_masks and alpha is not None:
            if masks.shape[1:] != result.shape[1:3]:
                if count * result.shape[1] * result.shape[2] * (result.shape[-1] + 1) * 4 > (
                    IMAGE_WORKING_SET_LIMIT_BYTES // 2
                ):
                    raise ValueError(_BATCH_CAPACITY_ERROR)
                # Real alpha needs picture-sized planes; earlier no-alpha frames stay zero.
                masks = torch.zeros(result.shape[:3], dtype=torch.float32)
            mask = 1.0 - alpha
            masks[position].copy_(mask)
        position += 1

    for asset, frames in zip(assets, counts, strict=True):
        if frames > 1:
            # FFmpeg omits TIFF/AVIF pages and cannot decode animated WebP.
            # Seek one page at a time; OpenCV retains TIFF depth and orientation.
            with asset.open() as handle, image_module.open(handle) as source:
                preserve_precision |= source.format not in {"GIF", "WEBP"}
                frame_color = None
                # Floating TIFF pages require the OpenCV path, not FFmpeg conversion.
                if source.format not in {"GIF", "WEBP", "TIFF"}:
                    with open_image_components(
                        asset,
                        max_dimension=_MAX_IMAGE_DIMENSION,
                        max_source_bytes=IMAGE_WORKING_SET_LIMIT_BYTES,
                        max_working_set_bytes=IMAGE_WORKING_SET_LIMIT_BYTES // 2,
                    ) as decoded:
                        first = next(iter(decoded))
                        frame_color = first.color
                        del first
                    del decoded
                output_bytes = (
                    result.numel() * result.element_size()
                    if result is not None
                    else count * source.width * source.height * (16 if keep_alpha else 12)
                )
                encoded_tiff = None
                if source.format == "TIFF":
                    if (
                        asset.size + output_bytes + source.width * source.height * 96
                        > IMAGE_WORKING_SET_LIMIT_BYTES
                    ):
                        raise ValueError(_BATCH_CAPACITY_ERROR)
                    handle.seek(0)
                    encoded_tiff = numpy.frombuffer(handle.read(), dtype=numpy.uint8)
                for index in range(frames):
                    source.seek(index)
                    _check_dimensions(*source.size)
                    if (
                        output_bytes
                        + source.width * source.height * 96
                        + (0 if encoded_tiff is None else encoded_tiff.nbytes)
                        > IMAGE_WORKING_SET_LIMIT_BYTES
                    ):
                        raise ValueError(_BATCH_CAPACITY_ERROR)
                    if encoded_tiff is not None:
                        cv2 = importlib.import_module("cv2")
                        okay, pages = cv2.imdecodemulti(
                            encoded_tiff, cv2.IMREAD_UNCHANGED, range=(index, index + 1)
                        )
                        if not okay or len(pages) != 1:
                            raise ValueError("image contains an unreadable TIFF page")
                        pixels = pages[0]
                        maximum = numpy.iinfo(pixels.dtype).max if pixels.dtype.kind in "ui" else 1
                        pixels = pixels.astype(numpy.float32) / maximum
                        alpha = None
                        if pixels.ndim == 2:
                            pixels = numpy.repeat(pixels[..., None], 3, axis=-1)
                        else:
                            if pixels.shape[-1] == 4:
                                alpha = torch.from_numpy(pixels[..., 3].copy())
                            pixels = pixels[..., 2::-1]
                        put(torch.from_numpy(numpy.ascontiguousarray(pixels)), alpha, frame_color)
                        del pages, pixels
                    else:
                        frame = image_ops.exif_transpose(source)
                        alpha = (
                            torch.from_numpy(
                                numpy.asarray(
                                    frame.convert("RGBA").getchannel("A"), dtype=numpy.float32
                                )
                                / 255.0
                            )
                            if "A" in frame.getbands() or "transparency" in frame.info
                            else None
                        )
                        put(
                            torch.from_numpy(
                                numpy.asarray(frame.convert("RGB"), dtype=numpy.float32) / 255.0
                            ),
                            alpha,
                            frame_color,
                        )
        else:
            with open_image_components(
                asset,
                max_dimension=_MAX_IMAGE_DIMENSION,
                max_source_bytes=IMAGE_WORKING_SET_LIMIT_BYTES,
                max_working_set_bytes=IMAGE_WORKING_SET_LIMIT_BYTES // 2,
            ) as decoded:
                for components in decoded:
                    preserve_precision |= components.preserve_precision
                    put(
                        torch.from_numpy(components.pixels),
                        torch.from_numpy(components.alpha[..., 0])
                        if components.alpha is not None
                        else None,
                        components.color,
                    )
                    del components
    if result is None or position != count:
        raise ValueError("image frame count changed while loading")
    return (
        annotate_image(result, color=color, preserve_precision=preserve_precision),
        annotate_mask(masks, preserve_precision=preserve_precision) if include_masks else None,
    )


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
            _check_dimensions(width, height)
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
                        _check_dimensions(*source.size)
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
