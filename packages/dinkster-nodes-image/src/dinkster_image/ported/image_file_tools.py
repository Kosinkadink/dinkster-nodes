"""ComfyUI-compatible image file nodes backed by mounted assets."""

from __future__ import annotations

import importlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from io import BytesIO
from typing import Any, BinaryIO, Literal, cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    COLOR_TYPE,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    ENCODED_MEDIA_LIMIT_BYTES,
    IMAGE_TYPE,
    IMAGE_WORKING_SET_LIMIT_BYTES,
    MASK_TYPE,
    MOUNT_TYPE,
    AssetError,
    AssetRef,
    AssetWidget,
    AssetWriter,
    ColorWidget,
    ComboWidget,
    CustomWidgetDescriptor,
    Editor,
    FileReader,
    Input,
    LocalAssetRef,
    MountSnapshotWriter,
    MountWidget,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    OutputRepresents,
    Row,
    SaveTargetWidget,
    Section,
    SlotValue,
    SourceFilenameSpec,
    StringWidget,
    TypeChoice,
    TypeExpr,
    Variant,
    attach_saved_artifact,
    current_export_snapshot,
    initialize_inference_process,
    materialize_image,
    open_image_components,
    render_image_png,
    report_preview,
    with_identity_replacement,
)

from .advanced_image_encoding import inject_png_metadata

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)
_COMBO = TypeExpr.concrete(CORE_COMBO)
_BOOLEAN = TypeExpr.concrete(CORE_BOOLEAN)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_INT = TypeExpr.concrete(CORE_INT)
_STRING = TypeExpr.concrete(CORE_STRING)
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


def _load_image(asset: object) -> tuple[Any, Any]:
    if not isinstance(asset, (AssetRef, LocalAssetRef)):
        batch = image_batch(asset)
        torch = importlib.import_module("torch")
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
        return _load_webp(asset)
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
            masks.append(
                1.0 - torch.from_numpy(components.alpha[..., 0])
                if components.alpha is not None
                else torch.zeros((64, 64), dtype=torch.float32)
            )
    return torch.stack(images), torch.stack(masks)


def _load_webp(asset: AssetRef | LocalAssetRef) -> tuple[Any, Any]:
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
                if has_alpha:
                    alpha = numpy.asarray(frame.getchannel("A"), dtype=numpy.float32) / 255.0
                    masks.append(1.0 - torch.from_numpy(alpha))
                else:
                    masks.append(torch.zeros((64, 64), dtype=torch.float32))
    if not images:
        raise ValueError("image contains no readable frames")
    return torch.stack(images), torch.stack(masks)


def _asset_input(category: Literal["input", "output"]) -> Input:
    return Input(
        "image",
        TypeExpr.union(ASSET_TYPE, IMAGE_TYPE),
        widget=AssetWidget(_IMAGE_MEDIA_TYPES, kind="media/image", allow_upload=True),
        source_filename=SourceFilenameSpec("media/image", category),
        file_reader=FileReader("dinkster.image.load_image", "image", "IMAGE"),
    )


def _save_animation(
    images: Any,
    filename_prefix: str,
    mount: str | None,
    format_name: str,
    options: dict[str, object],
) -> None:
    torch = importlib.import_module("torch")
    image_module = importlib.import_module("PIL.Image")
    batch = image_batch(images)
    pixels = torch.floor(torch.clamp(batch, 0, 1) * 255).to(torch.uint8).cpu().numpy()
    frames = [image_module.fromarray(frame) for frame in pixels]
    initialize_inference_process()
    submitted = (
        None
        if importlib.import_module("dinkster_inference.cli_args").args.disable_metadata
        else current_export_snapshot()
    )
    if format_name == "WEBP":
        exif = frames[0].getexif()
        if submitted is not None:
            if submitted.prompt is not None:
                exif[0x0110] = f"prompt:{json.dumps(dict(submitted.prompt))}"
            for index, (key, value) in enumerate((submitted.extra_pnginfo or {}).items()):
                exif[0x010F - index] = f"{key}:{json.dumps(value)}"
        options = {**options, "exif": exif}
    elif submitted is not None:
        metadata = importlib.import_module("PIL.PngImagePlugin").PngInfo()
        if submitted.prompt:
            metadata.add(
                b"comf",
                b"prompt\0" + json.dumps(dict(submitted.prompt)).encode("latin-1", "strict"),
                after_idat=True,
            )
        for key, value in (submitted.extra_pnginfo or {}).items():
            metadata.add(
                b"comf",
                key.encode("latin-1", "strict")
                + b"\0"
                + json.dumps(value).encode("latin-1", "strict"),
                after_idat=True,
            )
        options = {**options, "pnginfo": metadata}
    writer = image_writer()
    suffix, media_type = (".webp", "image/webp") if format_name == "WEBP" else (".png", "image/png")
    with tempfile.TemporaryFile() as buffer:
        frames[0].save(
            buffer, format=format_name, save_all=True, append_images=frames[1:], **options
        )
        ref = writer.save_stream(
            writer.output_target(
                filename_prefix,
                mount=mount,
                image_width=int(batch.shape[2]),
                image_height=int(batch.shape[1]),
            ),
            cast(BinaryIO, buffer),
            suffix=suffix,
            media_type=media_type,
            limit=ENCODED_MEDIA_LIMIT_BYTES,
        )
        attach_saved_artifact(ref.to_wire())


class SaveImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.save_image",
            display_name="Save Image",
            category="image",
            description="Saves the input images to your ComfyUI output directory.",
            body=(
                TypeChoice(
                    "images",
                    variants=(Variant("one", _IMAGE), Variant("many", TypeExpr.list_of(_IMAGE))),
                    type_variable="T",
                    default="one",
                    tooltip="The images to save.",
                ),
                Row(
                    rows=(
                        Input(
                            "filename_prefix",
                            _STRING,
                            default="ComfyUI",
                            tooltip=(
                                "The prefix for the file to save. This may include formatting "
                                "information "
                                "such as %date:yyyy-MM-dd% or %Empty Latent Image.width% to "
                                "include values "
                                "from nodes."
                            ),
                        ),
                        Input(
                            "mount",
                            TypeExpr.union(MOUNT_TYPE, CORE_STRING),
                            required=False,
                            default=None,
                            widget=MountWidget(),
                        ),
                    )
                ),
                Editor(
                    "target",
                    SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                ),
                Output("images", TypeExpr.variable("T")),
            ),
            idempotent=False,
            output_node=True,
            search_terms=(
                "save",
                "save image",
                "export image",
                "output image",
                "write image",
                "download",
            ),
        )
        return with_identity_replacement(schema, "SaveImage")

    @classmethod
    def execute(
        cls, *, images: Any, filename_prefix: str = "ComfyUI", mount: str | None = None
    ) -> Mapping[str, object]:
        if isinstance(images, SlotValue):
            if images.variant == "many":
                for image in cast(list[Any], images.value):
                    cls.execute(images=image, filename_prefix=filename_prefix, mount=mount)
                return cls.outputs(images=images.value)
            images = images.value
        batch = image_batch(images)
        initialize_inference_process()
        submitted = (
            None
            if importlib.import_module("dinkster_inference.cli_args").args.disable_metadata
            else current_export_snapshot()
        )
        writer = image_writer()
        torch = importlib.import_module("torch")
        target = writer.output_target(
            filename_prefix,
            mount=mount,
            image_width=int(batch.shape[2]),
            image_height=int(batch.shape[1]),
        )

        def sources() -> Iterator[BytesIO]:
            for index in range(batch.shape[0]):
                image = torch.floor(torch.clamp(batch[index : index + 1], 0, 1) * 255.0) / 255.0
                encoded = render_image_png(image)
                if submitted is not None:
                    encoded = inject_png_metadata(
                        encoded,
                        dict(submitted.prompt) if submitted.prompt is not None else None,
                        dict(submitted.extra_pnginfo)
                        if submitted.extra_pnginfo is not None
                        else None,
                    )
                if len(encoded) > ENCODED_MEDIA_LIMIT_BYTES:
                    raise ValueError("encoded image exceeds the output byte limit")
                with BytesIO(encoded) as stream:
                    yield stream

        refs = writer.save_stream_batch(
            target,
            sources(),
            suffix="_.png",
            media_type="image/png",
            limit=ENCODED_MEDIA_LIMIT_BYTES,
        )
        for ref in refs:
            attach_saved_artifact(ref.to_wire())
        return cls.outputs(images=images)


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


class SaveAnimatedWEBP(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.save_animated_webp",
            display_name="Save Animated WEBP",
            category="image",
            body=(
                Input("images", _IMAGE),
                Row(
                    rows=(
                        Input(
                            "filename_prefix",
                            _STRING,
                            default="ComfyUI",
                            widget=StringWidget(multiline=False),
                        ),
                        Input(
                            "mount",
                            TypeExpr.union(MOUNT_TYPE, CORE_STRING),
                            required=False,
                            default=None,
                            widget=MountWidget(),
                        ),
                    )
                ),
                Editor(
                    "target",
                    SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                ),
                Input(
                    "fps",
                    _FLOAT,
                    default=6.0,
                    widget=NumberWidget(min=0.01, max=1000.0, step=0.01),
                ),
                Input("lossless", _BOOLEAN, default=True),
                Input("quality", _INT, default=80, widget=NumberWidget(min=0, max=100)),
                Input(
                    "method",
                    _COMBO,
                    widget=ComboWidget(options=("default", "fastest", "slowest")),
                ),
                Output("images", _IMAGE),
            ),
            idempotent=False,
            output_node=True,
        )
        return with_identity_replacement(schema, "SaveAnimatedWEBP")

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        filename_prefix: str,
        fps: float,
        lossless: bool,
        quality: int,
        method: str,
        mount: str | None = None,
    ) -> Mapping[str, object]:
        methods = {"default": 4, "fastest": 0, "slowest": 6}
        if method not in methods:
            raise ValueError("unknown WebP compression method")
        _save_animation(
            images,
            filename_prefix,
            mount,
            "WEBP",
            {
                "duration": int(1000 / fps),
                "lossless": lossless,
                "quality": quality,
                "method": methods[method],
            },
        )
        return cls.outputs(images=images)


class SaveAnimatedPNG(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.save_animated_png",
            display_name="Save Animated PNG",
            category="image",
            body=(
                Input("images", _IMAGE),
                Row(
                    rows=(
                        Input(
                            "filename_prefix",
                            _STRING,
                            default="ComfyUI",
                            widget=StringWidget(multiline=False),
                        ),
                        Input(
                            "mount",
                            TypeExpr.union(MOUNT_TYPE, CORE_STRING),
                            required=False,
                            default=None,
                            widget=MountWidget(),
                        ),
                    )
                ),
                Editor(
                    "target",
                    SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                ),
                Input(
                    "fps",
                    _FLOAT,
                    default=6.0,
                    widget=NumberWidget(min=0.01, max=1000.0, step=0.01),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "compress_level",
                            _INT,
                            default=4,
                            widget=NumberWidget(min=0, max=9),
                        ),
                    ),
                ),
                Output("images", _IMAGE),
            ),
            idempotent=False,
            output_node=True,
        )
        return with_identity_replacement(schema, "SaveAnimatedPNG")

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        filename_prefix: str = "ComfyUI",
        fps: float = 6.0,
        compress_level: int = 4,
        mount: str | None = None,
    ) -> Mapping[str, object]:
        _save_animation(
            images,
            filename_prefix,
            mount,
            "PNG",
            {"duration": int(1000 / fps), "compress_level": compress_level},
        )
        return cls.outputs(images=images)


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
                    file_reader=FileReader("dinkster.image.load_image", "image", "IMAGE"),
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


class LoadImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.load_image",
            display_name="Load Image",
            category="image",
            body=(
                _asset_input("input"),
                Output(
                    "IMAGE",
                    _IMAGE,
                    represents=OutputRepresents(input="image", rendition="decoded-image-rgb"),
                ),
                Output("MASK", _MASK),
            ),
            search_terms=(
                "load image",
                "open image",
                "import image",
                "image input",
                "upload image",
                "read image",
                "image loader",
            ),
        )
        return with_identity_replacement(schema, "LoadImage")

    @classmethod
    def execute(cls, *, image: object) -> Mapping[str, object]:
        images, masks = _load_image(image)
        return cls.outputs(IMAGE=images, MASK=masks)


class LoadImages(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.load_images",
            display_name="Load Images",
            category="image",
            body=(
                Input(
                    "images",
                    TypeExpr.list_of(TypeExpr.union(ASSET_TYPE, IMAGE_TYPE)),
                    widget=AssetWidget(_IMAGE_MEDIA_TYPES, kind="media/image", allow_upload=True),
                    source_filename=SourceFilenameSpec("media/image", "input"),
                    file_reader=FileReader("dinkster.image.load_images", "images", "images"),
                ),
                Output("images", TypeExpr.list_of(_IMAGE)),
            ),
            search_terms=("open images", "import images", "image files", "image list"),
        )

    @classmethod
    def execute(cls, *, images: list[object]) -> Mapping[str, object]:
        if not images:
            raise ValueError("Choose at least one image file")
        return cls.outputs(images=[_load_image(image)[0] for image in images])


class LoadImageMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.load_image_mask",
            display_name="Load Image (as Mask)",
            category="image",
            body=(
                _asset_input("input"),
                Input(
                    "channel",
                    _COMBO,
                    widget=ComboWidget(options=("alpha", "red", "green", "blue")),
                ),
                Output("MASK", _MASK),
            ),
            search_terms=("import mask", "alpha mask", "channel mask"),
        )
        return with_identity_replacement(schema, "LoadImageMask")

    @classmethod
    def execute(cls, *, image: object, channel: str) -> Mapping[str, object]:
        images, alpha = _load_image(image)
        if channel == "alpha":
            return cls.outputs(MASK=alpha)
        channels = {"red": 0, "green": 1, "blue": 2}
        if channel not in channels:
            raise ValueError("channel must be alpha, red, green or blue")
        return cls.outputs(MASK=images[..., channels[channel]].clone())


class LoadImageOutput(LoadImage):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.load_image_output",
            display_name="Load Image (from Outputs)",
            category="image",
            description=(
                "Load an image from the output folder. When the refresh button is clicked, the "
                "node will update the image list and automatically select the first image, "
                "allowing for easy iteration."
            ),
            body=(_asset_input("output"), Output("IMAGE", _IMAGE), Output("MASK", _MASK)),
            search_terms=("output image", "previous generation"),
        )
        return with_identity_replacement(schema, "LoadImageOutput")


__all__ = [
    "LoadImage",
    "LoadImages",
    "LoadImageMask",
    "LoadImageOutput",
    "PreviewImage",
    "SaveAnimatedPNG",
    "SaveAnimatedWEBP",
    "SaveImage",
]
