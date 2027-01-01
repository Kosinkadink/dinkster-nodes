"""Bounded folder-image batching, including multi-page TIFF decoding."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    IMAGE_WORKING_SET_LIMIT_BYTES,
    AssetRef,
    LocalAssetRef,
    Record,
    annotate_image,
    annotate_mask,
    open_image_components,
)
from dinkster_pack_helpers.batch_resize import match_media_sizes
from dinkster_pack_helpers.image_file_tools import (
    BATCH_CAPACITY_ERROR,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_FRAMES,
    check_dimensions,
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
                check_dimensions(*source.size, bytes_per_pixel=64 if source.format == "PNG" else 96)
                counts.append(getattr(source, "n_frames", 1))
    count = sum(counts)
    if count > MAX_IMAGE_FRAMES:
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
                raise ValueError(BATCH_CAPACITY_ERROR)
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
                    raise ValueError(BATCH_CAPACITY_ERROR)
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
                        max_dimension=MAX_IMAGE_DIMENSION,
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
                        raise ValueError(BATCH_CAPACITY_ERROR)
                    handle.seek(0)
                    encoded_tiff = numpy.frombuffer(handle.read(), dtype=numpy.uint8)
                for index in range(frames):
                    source.seek(index)
                    check_dimensions(*source.size)
                    if (
                        output_bytes
                        + source.width * source.height * 96
                        + (0 if encoded_tiff is None else encoded_tiff.nbytes)
                        > IMAGE_WORKING_SET_LIMIT_BYTES
                    ):
                        raise ValueError(BATCH_CAPACITY_ERROR)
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
                max_dimension=MAX_IMAGE_DIMENSION,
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
