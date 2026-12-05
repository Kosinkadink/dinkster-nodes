"""ComfyUI-compatible image file nodes backed by mounted assets."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping, Sequence
from typing import Any, cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    COLOR_TYPE,
    CORE_INT,
    IMAGE_TYPE,
    IMAGE_WORKING_SET_LIMIT_BYTES,
    MASK_TYPE,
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
    MountSnapshotWriter,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    SlotValue,
    SourceFilenameSpec,
    TypeChoice,
    TypeExpr,
    Variant,
    materialize_image,
    open_image_components,
    render_image_png,
    report_preview,
    with_identity_replacement,
)

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)
_INT = TypeExpr.concrete(CORE_INT)
_IMAGE_MEDIA_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif", "image/tiff")
_MAX_IMAGE_DIMENSION = 16_384
_MAX_IMAGE_FRAMES = 4096


def image_writer() -> AssetWriter:
    snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
    if not snapshot:
        raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
    return AssetWriter(MountSnapshotWriter(snapshot))


def _check_dimensions(width: int, height: int) -> None:
    if min(width, height) < 1 or max(width, height) > _MAX_IMAGE_DIMENSION:
        raise ValueError(f"image dimensions must be between 1 and {_MAX_IMAGE_DIMENSION}")
    # Float RGB/mask lists and stack outputs coexist with Pillow and conversion scratch.
    if width * height * 96 > IMAGE_WORKING_SET_LIMIT_BYTES:
        raise ValueError("decoded image exceeds the image working-set limit")


def image_batch(images: Any) -> Any:
    batch = materialize_image(images)
    if batch.ndim != 4 or batch.shape[0] < 1 or batch.shape[3] not in (1, 3, 4):
        raise ValueError("images must be a nonempty [B,H,W,1|3|4] batch")
    if batch.shape[0] > _MAX_IMAGE_FRAMES:
        raise ValueError("image batch exceeds the frame limit")
    _check_dimensions(int(batch.shape[2]), int(batch.shape[1]))
    # Source, clamp/quantization tensors, byte frames and codec scratch can coexist.
    peak_bytes = batch.numel() * (4 * max(4, batch.element_size()) + 8)
    if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
        raise ValueError("image batch exceeds the image working-set limit")
    return batch


def load_image(asset: object, *, include_mask: bool = True) -> tuple[Any, Any]:
    if not isinstance(asset, (AssetRef, LocalAssetRef)):
        batch = image_batch(asset)
        torch = importlib.import_module("torch")
        if not include_mask:
            return batch[..., :3].expand(-1, -1, -1, 3), None
        if batch.shape[-1] == 4:
            return batch[..., :3], 1.0 - batch[..., 3]
        return batch.expand(-1, -1, -1, 3), torch.zeros(
            (batch.shape[0], 64, 64), dtype=batch.dtype, device=batch.device
        )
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
        return _load_webp(asset, include_mask=include_mask)
    torch = importlib.import_module("torch")
    images: list[Any] = []
    masks: list[Any] = []
    decoded_bytes = 0
    # Retained outputs use at most half the budget, leaving the other half
    # for the next shared decoder frame and its conversion scratch.
    with open_image_components(
        asset,
        max_dimension=_MAX_IMAGE_DIMENSION,
        max_source_bytes=IMAGE_WORKING_SET_LIMIT_BYTES,
        max_working_set_bytes=IMAGE_WORKING_SET_LIMIT_BYTES // 2,
    ) as frames:
        for components in frames:
            if len(images) >= _MAX_IMAGE_FRAMES:
                raise ValueError("image asset exceeds the frame limit")
            height, width = components.pixels.shape[:2]
            frame_pixels = width * height
            # RGB may retain its RGBA backing array; include that alpha storage
            # as well as the separately inverted output mask without copying RGB.
            frame_bytes = components.pixels.nbytes + (
                components.alpha.nbytes * 2 if components.alpha is not None else 64 * 64 * 4
            )
            peak_bytes = 2 * (decoded_bytes + frame_bytes) + frame_pixels * 64 + 32_768
            if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
                raise ValueError("decoded image batch exceeds the image working-set limit")
            decoded_bytes += frame_bytes
            images.append(torch.from_numpy(components.pixels))
            if include_mask:
                masks.append(
                    1.0 - torch.from_numpy(components.alpha[..., 0])
                    if components.alpha is not None
                    else torch.zeros((64, 64), dtype=torch.float32)
                )
    return torch.stack(images), torch.stack(masks) if include_mask else None


def _load_webp(asset: AssetRef | LocalAssetRef, *, include_mask: bool = True) -> tuple[Any, Any]:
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
                frame_bytes = frame_pixels * 12 + (frame_pixels if has_alpha else 64 * 64) * 4
                peak_bytes = 2 * (decoded_bytes + frame_bytes) + frame_pixels * 64
                if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
                    raise ValueError("decoded image batch exceeds the image working-set limit")
                frame = image_ops.exif_transpose(frame)
                if width is None:
                    width, height = frame.size
                if frame.size != (width, height):
                    continue
                decoded_bytes += frame_bytes
                rgb = frame.convert("RGB")
                images.append(torch.from_numpy(numpy.asarray(rgb, dtype=numpy.float32) / 255.0))
                if not include_mask:
                    continue
                if has_alpha:
                    alpha = numpy.asarray(frame.getchannel("A"), dtype=numpy.float32) / 255.0
                    masks.append(1.0 - torch.from_numpy(alpha))
                else:
                    masks.append(torch.zeros((64, 64), dtype=torch.float32))
    if not images:
        raise ValueError("image contains no readable frames")
    return torch.stack(images), torch.stack(masks) if include_mask else None


def load_image_batch(
    assets: Sequence[AssetRef | LocalAssetRef], *, include_masks: bool = False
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
                _check_dimensions(*source.size)
                counts.append(getattr(source, "n_frames", 1))
    count = sum(counts)
    if count > _MAX_IMAGE_FRAMES:
        raise ValueError("image batch exceeds the frame limit")
    result = None
    masks: Any = None
    position = 0

    def put(image: Any, alpha: Any = None) -> None:
        nonlocal result, masks, position
        if result is None:
            height, width = image.shape[:2]
            # Half stays available to the current frame's decoder and resize scratch.
            if count * height * width * (4 if include_masks else 3) * 4 > (
                IMAGE_WORKING_SET_LIMIT_BYTES // 2
            ):
                raise ValueError("decoded image batch exceeds the image working-set limit")
            result = torch.empty((count, height, width, 3), dtype=torch.float32)
            if include_masks:
                masks = torch.zeros((count, height, width), dtype=torch.float32)
        if position >= count:
            raise ValueError("image frame count changed while loading")
        if image.shape[:2] != result.shape[1:3]:
            utils = importlib.import_module("dinkster_inference.utils")
            image = utils.common_upscale(
                image.movedim(-1, 0).unsqueeze(0),
                result.shape[2],
                result.shape[1],
                "bilinear",
                "center",
            )[0].movedim(0, -1)
        result[position].copy_(image)
        if include_masks and alpha is not None:
            mask = 1.0 - alpha
            if mask.shape != result.shape[1:3]:
                utils = importlib.import_module("dinkster_inference.utils")
                mask = utils.common_upscale(
                    mask[None, None], result.shape[2], result.shape[1], "bilinear", "center"
                )[0, 0]
            masks[position].copy_(mask)
        position += 1

    for asset, frames in zip(assets, counts, strict=True):
        if frames > 1:
            # FFmpeg omits TIFF/AVIF pages and cannot decode animated WebP.
            # Seek one page at a time; OpenCV retains TIFF depth and orientation.
            with asset.open() as handle, image_module.open(handle) as source:
                output_bytes = (
                    result.numel() * result.element_size()
                    if result is not None
                    else count * source.width * source.height * 12
                )
                encoded_tiff = None
                if source.format == "TIFF":
                    if (
                        asset.size + output_bytes + source.width * source.height * 96
                        > IMAGE_WORKING_SET_LIMIT_BYTES
                    ):
                        raise ValueError("decoded image batch exceeds the image working-set limit")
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
                        raise ValueError("decoded image batch exceeds the image working-set limit")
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
                            if include_masks and pixels.shape[-1] == 4:
                                alpha = torch.from_numpy(pixels[..., 3].copy())
                            pixels = pixels[..., 2::-1]
                        put(torch.from_numpy(numpy.ascontiguousarray(pixels)), alpha)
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
                            if include_masks
                            and ("A" in frame.getbands() or "transparency" in frame.info)
                            else None
                        )
                        put(
                            torch.from_numpy(
                                numpy.asarray(frame.convert("RGB"), dtype=numpy.float32) / 255.0
                            ),
                            alpha,
                        )
        else:
            with open_image_components(
                asset,
                max_dimension=_MAX_IMAGE_DIMENSION,
                max_source_bytes=IMAGE_WORKING_SET_LIMIT_BYTES,
                max_working_set_bytes=IMAGE_WORKING_SET_LIMIT_BYTES // 2,
            ) as decoded:
                for components in decoded:
                    put(
                        torch.from_numpy(components.pixels),
                        torch.from_numpy(components.alpha[..., 0])
                        if include_masks and components.alpha is not None
                        else None,
                    )
    if result is None or position != count:
        raise ValueError("image frame count changed while loading")
    return result, masks


class PreviewImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.preview_image",
            display_name="Preview Image",
            category="image",
            description="Preview the images without saving them to the ComfyUI output directory.",
            body=(
                TypeChoice(
                    "images",
                    variants=(Variant("one", _IMAGE), Variant("many", TypeExpr.list_of(_IMAGE))),
                    type_variable="T",
                    default="one",
                ),
                Output("images", TypeExpr.variable("T"), preview=True),
            ),
            output_node=True,
            search_terms=(
                "preview",
                "preview image",
                "show image",
                "view image",
                "display image",
                "image viewer",
            ),
        )
        return with_identity_replacement(schema, "PreviewImage")

    @classmethod
    def execute(cls, *, images: SlotValue) -> Mapping[str, object]:
        if images.variant == "many":
            for image in cast("list[object]", images.value):
                materialize_image(image)
        else:
            materialize_image(images.value)
        return cls.outputs(images=images.value)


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
                Output("IMAGE", _IMAGE),
                Output("MASK", _MASK),
            ),
            emits_previews=True,
        )
        return with_identity_replacement(schema, "Painter")

    @classmethod
    def execute(
        cls,
        *,
        mask: object = None,
        width: int = 512,
        height: int = 512,
        bg_color: str = "#000000",
        image: object = None,
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        numpy = importlib.import_module("numpy")
        if image is not None:
            base_image = image_batch(image)[:1]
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
            out_image = base_image
            mask_tensor = torch.zeros((1, height, width), dtype=torch.float32)
        elif not isinstance(mask, (AssetRef, LocalAssetRef)):
            painted = image_batch(mask)[:1]
            if peak_bytes + painted.untyped_storage().nbytes() > IMAGE_WORKING_SET_LIMIT_BYTES:
                raise ValueError("Painter exceeds the image working-set limit")
            if painted.shape[1:3] != (height, width):
                painted = torch.nn.functional.interpolate(
                    painted.movedim(-1, 1),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                ).movedim(1, -1)
            alpha = (
                painted[..., 3:4] if painted.shape[-1] == 4 else torch.ones_like(painted[..., :1])
            )
            out_image = painted[..., :3] * alpha + base_image.to(painted.device) * (1 - alpha)
            mask_tensor = alpha[..., 0]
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
                    # Source decode/conversion can coexist with resized target
                    # buffers and the retained base; individual raster caps do not suffice.
                    peak_bytes += source.width * source.height * 96 + max(mask.size, source_bytes)
                    if source.size != (width, height):
                        # Separable RGBA resampling also retains a mixed-size intermediate.
                        peak_bytes += max(width * source.height, source.width * height) * 8
                    if peak_bytes > IMAGE_WORKING_SET_LIMIT_BYTES:
                        raise ValueError("Painter exceeds the image working-set limit")
                    painted = source.convert("RGBA")
                    if painted.size != (width, height):
                        painted = painted.resize((width, height), image_module.Resampling.LANCZOS)
                    pixels = numpy.array(painted).astype(numpy.float32) / 255.0
            alpha = pixels[..., 3:4]
            composited = pixels[..., :3] * alpha + base_image[0].cpu().numpy() * (1.0 - alpha)
            out_image = torch.from_numpy(composited).unsqueeze(0)
            mask_tensor = torch.from_numpy(pixels[..., 3]).unsqueeze(0)
        report_preview(render_image_png(out_image), mime="image/png", width=width, height=height)
        return cls.outputs(IMAGE=out_image, MASK=mask_tensor)


__all__ = [
    "Painter",
    "PreviewImage",
]
