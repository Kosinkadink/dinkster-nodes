"""Bounded image loading and saving for mounted assets."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping, Sequence
from typing import Any, cast

from dinkster_api.v1 import (
    IMAGE_WORKING_SET_LIMIT_BYTES,
    AssetError,
    AssetRef,
    AssetWriter,
    LocalAssetRef,
    MountSnapshotWriter,
    annotate_image,
    annotate_mask,
    materialize_image,
    media_semantics,
    open_image_components,
)

from dinkster_pack_helpers.batch_resize import match_image_channels

MAX_IMAGE_DIMENSION = 16_384
MAX_IMAGE_FRAMES = 4096
BATCH_CAPACITY_ERROR = (
    "decoded image batch exceeds the image working-set limit. "
    "Reduce the frame count or image size. For animations, use Load Video and Trim Video "
    "before converting to images."
)


def image_writer() -> AssetWriter:
    snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
    if not snapshot:
        raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
    return AssetWriter(MountSnapshotWriter(snapshot))


def check_dimensions(width: int, height: int, *, bytes_per_pixel: int = 96) -> None:
    if min(width, height) < 1 or max(width, height) > MAX_IMAGE_DIMENSION:
        raise ValueError(f"image dimensions must be between 1 and {MAX_IMAGE_DIMENSION}")
    if width * height * bytes_per_pixel > IMAGE_WORKING_SET_LIMIT_BYTES:
        raise ValueError("decoded image exceeds the image working-set limit")


def check_save_shape(shape: Sequence[int | None], *, png: bool) -> None:
    if len(shape) != 4 or shape[3] not in (1, 3, 4):
        raise ValueError("images must be a [B,H,W,1|3|4] batch")
    count, height, width, _ = shape
    if count is None or height is None or width is None:
        raise ValueError("image batch must have known dimensions and frame count")
    if count > MAX_IMAGE_FRAMES:
        raise ValueError("image batch exceeds the frame limit")
    # PNG uses one frame, with room for four float32 RGBA planes including
    # conversion and codec scratch. Other codecs retain their larger allowance.
    check_dimensions(width, height, bytes_per_pixel=64 if png else 96)


def image_batch(images: Any, *, channels: tuple[int, ...] = (1, 3, 4)) -> Any:
    batch = materialize_image(images)
    if batch.ndim != 4 or batch.shape[0] < 1 or batch.shape[3] not in channels:
        raise ValueError(f"images must be a nonempty [B,H,W,{'|'.join(map(str, channels))}] batch")
    if batch.shape[0] > MAX_IMAGE_FRAMES:
        raise ValueError("image batch exceeds the frame limit")
    check_dimensions(int(batch.shape[2]), int(batch.shape[1]))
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
                check_dimensions(*source.size)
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
        max_dimension=MAX_IMAGE_DIMENSION,
        max_source_bytes=IMAGE_WORKING_SET_LIMIT_BYTES,
        max_working_set_bytes=IMAGE_WORKING_SET_LIMIT_BYTES // 2,
    ) as frames:
        for components in frames:
            preserve_precision |= components.preserve_precision
            if images and color != components.color:
                raise ValueError("image frames have different color semantics")
            color = components.color
            if len(images) >= MAX_IMAGE_FRAMES:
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
                raise ValueError(BATCH_CAPACITY_ERROR)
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
            check_dimensions(*source.size)
            if getattr(source, "n_frames", 1) > MAX_IMAGE_FRAMES:
                raise ValueError("image asset exceeds the frame limit")
            width = height = None
            for frame in image_sequence.Iterator(source):
                check_dimensions(*frame.size)
                has_alpha = "A" in frame.getbands()
                frame_pixels = frame.width * frame.height
                channels = 4 if keep_alpha and has_alpha else 3
                frame_bytes = (
                    frame_pixels * channels + (frame_pixels if has_alpha else 64 * 64)
                ) * 4
                peak_bytes = 2 * (decoded_bytes + frame_bytes) + frame_pixels * 64
                if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
                    raise ValueError(BATCH_CAPACITY_ERROR)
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
