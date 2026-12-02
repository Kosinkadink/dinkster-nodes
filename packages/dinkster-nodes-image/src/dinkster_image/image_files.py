"""Image files read from places and written to mounted destinations."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any, cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    ENCODED_MEDIA_LIMIT_BYTES,
    IMAGE_TYPE,
    MASK_TYPE,
    MOUNT_TYPE,
    AssetWidget,
    BooleanWidget,
    Choice,
    ComboWidget,
    Editor,
    FileReader,
    Group,
    Input,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Option,
    Output,
    OutputRepresents,
    Record,
    ReplacementCase,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    SaveTargetWidget,
    Section,
    SlotValue,
    SourceFilenameSpec,
    TypeChoice,
    TypeExpr,
    Use,
    Variant,
    attach_saved_artifact,
    current_export_snapshot,
    image_place_files,
)

from .ported import advanced_image_encoding as encoding
from .ported.image_file_tools import image_batch, image_writer, load_image

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)
_STRING = TypeExpr.concrete(CORE_STRING)
_INT = TypeExpr.concrete(CORE_INT)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_BOOL = TypeExpr.concrete(CORE_BOOLEAN)
_COMBO = TypeExpr.concrete(CORE_COMBO)
_IMAGE_TYPES = (
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "image/tiff",
    "image/avif",
    "image/x-exr",
    "image/exr",
    "image/vnd.radiance",
)


def _combo(name: str, options: tuple[str, ...], default: str | None = None) -> Input:
    return Input(name, _COMBO, default=default or options[0], widget=ComboWidget(options=options))


def _integer(name: str, default: int, minimum: int, maximum: int) -> Input:
    return Input(name, _INT, default=default, widget=NumberWidget(min=minimum, max=maximum))


def _target() -> tuple[Row, Editor]:
    return (
        Row(
            rows=(
                Input("filename_prefix", _STRING, default="Dinkster"),
                Input("mount", TypeExpr.concrete(MOUNT_TYPE), required=False, default=None),
            )
        ),
        Editor(
            "target",
            SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
        ),
    )


class LoadImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.image.load_image"
        return NodeSchema(
            target,
            display_name="Load Image",
            category="image",
            body=(
                Input(
                    "image",
                    TypeExpr.union(ASSET_TYPE, IMAGE_TYPE),
                    widget=AssetWidget(_IMAGE_TYPES, kind="media/image", allow_upload=True),
                    source_filename=SourceFilenameSpec("media/image", "input"),
                    file_reader=FileReader(target, "image", "images"),
                ),
                Section(
                    "mask",
                    label="Mask",
                    collapsed=True,
                    rows=(_combo("mask_from", ("alpha", "red", "green", "blue")),),
                ),
                Output(
                    "images",
                    _IMAGE,
                    represents=OutputRepresents(input="image", rendition="decoded-image-rgb"),
                ),
                Output("mask", _MASK),
            ),
            search_terms=(
                "open image",
                "import image",
                "Load Image (as Mask)",
                "Load Image (from Outputs)",
            ),
            replacements=(
                ReplacementRule(
                    from_type="LoadImage",
                    source_body=(
                        Input("image", _STRING, widget=AssetWidget(_IMAGE_TYPES)),
                        Output("IMAGE", _IMAGE),
                        Output("MASK", _MASK),
                    ),
                    cases=(
                        ReplacementCase.build(
                            target,
                            inputs={"image": MappingSource.copy("image")},
                            outputs={"images": "IMAGE", "mask": "MASK"},
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="LoadImageOutput",
                    source_body=(
                        Input("image", _STRING, widget=AssetWidget(_IMAGE_TYPES)),
                        Output("IMAGE", _IMAGE),
                        Output("MASK", _MASK),
                    ),
                    cases=(
                        ReplacementCase.build(
                            target,
                            inputs={"image": MappingSource.copy("image")},
                            outputs={"images": "IMAGE", "mask": "MASK"},
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="LoadImageMask",
                    source_body=(
                        Input("image", _STRING, widget=AssetWidget(_IMAGE_TYPES)),
                        _combo("channel", ("alpha", "red", "green", "blue")),
                        Output("MASK", _MASK),
                    ),
                    cases=(
                        ReplacementCase.build(
                            target,
                            inputs={
                                "image": MappingSource.copy("image"),
                                "mask_from": MappingSource.copy("channel"),
                            },
                            outputs={"mask": "MASK"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, image: object, mask_from: str = "alpha") -> Mapping[str, object]:
        images, mask = load_image(image)
        if mask_from != "alpha":
            channels = {"red": 0, "green": 1, "blue": 2}
            if mask_from not in channels:
                raise ValueError("mask from must be alpha, red, green or blue")
            mask = images[..., channels[mask_from]].clone()
        return cls.outputs(images=images, mask=mask)


class LoadImages(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "dinkster.image.load_images",
            display_name="Load Images",
            category="image",
            body=(
                Input(
                    "place",
                    _STRING,
                    widget=AssetWidget(_IMAGE_TYPES, kind="media/image", place=True),
                ),
                Section(
                    "folder",
                    label="Folder",
                    collapsed=True,
                    rows=(
                        _combo("sort", ("name", "newest", "oldest")),
                        _integer("start", 0, 0, 2**31 - 1),
                        Input(
                            "limit",
                            _INT,
                            default=0,
                            widget=NumberWidget(min=0, max=2**31 - 1, special={0: "all"}),
                        ),
                        Input(
                            "include_subfolders",
                            _BOOL,
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Output("images", TypeExpr.list_of(_IMAGE)),
                Output("file_names", TypeExpr.list_of(_STRING)),
            ),
            idempotent=False,
            search_terms=("image folder", "load directory", "image files"),
        )

    @classmethod
    def execute(
        cls,
        *,
        place: str,
        sort: str = "name",
        start: int = 0,
        limit: int = 0,
        include_subfolders: bool = False,
    ) -> Mapping[str, object]:
        files = image_place_files(
            place, recursive=include_subfolders, sort=sort, start=start, limit=limit
        )
        return cls.outputs(
            images=[load_image(ref)[0] for _, ref in files], file_names=[name for name, _ in files]
        )


class SaveImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "dinkster.image.save_image",
            display_name="Save Image",
            category="image",
            body=(
                TypeChoice(
                    "images",
                    variants=(Variant("one", _IMAGE), Variant("many", TypeExpr.list_of(_IMAGE))),
                    default="one",
                    type_variable="T",
                ),
                *_target(),
                Choice(
                    "format",
                    options=(
                        Option("png", rows=(_integer("compression", 4, 0, 9),)),
                        Option("jpeg", rows=(Use("quality", default=95),)),
                        Option(
                            "webp",
                            rows=(
                                Use("quality"),
                                Input(
                                    "lossless",
                                    _BOOL,
                                    default=False,
                                    widget=BooleanWidget(label_on="on", label_off="off"),
                                ),
                            ),
                        ),
                        Option("avif", rows=(Use("quality"),)),
                        Option(
                            "exr", rows=(_combo("bit_depth", ("16-bit float", "32-bit float")),)
                        ),
                    ),
                    shared=(_integer("quality", 80, 1, 100),),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Section(
                            "naming",
                            label="Naming",
                            collapsed=True,
                            rows=(
                                Input("file_names", TypeExpr.list_of(_STRING), required=False),
                                _combo("counter", ("after the name", "before the name")),
                                _integer("digits", 5, 1, 12),
                            ),
                        ),
                        Section(
                            "metadata",
                            label="Metadata",
                            collapsed=True,
                            rows=(
                                Input(
                                    "workflow",
                                    _BOOL,
                                    default=True,
                                    widget=BooleanWidget(label_on="on", label_off="off"),
                                ),
                                Group(
                                    "extra",
                                    member=(Input("name", _STRING), Input("value", _STRING)),
                                    keys=Numbered("field"),
                                    grows="button",
                                    add_label="add field",
                                ),
                            ),
                        ),
                        Section(
                            "caption_files",
                            label="Caption files",
                            collapsed=True,
                            rows=(
                                Input("captions", TypeExpr.list_of(_STRING), required=False),
                                _combo("file_type", ("txt", "caption")),
                            ),
                        ),
                    ),
                ),
                Output("images", TypeExpr.variable("T")),
            ),
            idempotent=False,
            output_node=True,
            search_terms=("export image", "write image", "Save Image (Advanced)"),
            replacements=(
                ReplacementRule(
                    from_type="SaveImage",
                    source_body=(
                        Input("images", _IMAGE),
                        Input("filename_prefix", _STRING, default="ComfyUI"),
                        Output("images", _IMAGE),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.save_image",
                            inputs={
                                name: MappingSource.copy(name)
                                for name in ("images", "filename_prefix", "mount")
                            },
                            slot_variants={"images": "one", "format": "png"},
                            outputs={"images": "images"},
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="SaveImageAdvanced",
                    source_body=(
                        Input("images", _IMAGE),
                        Input("filename_prefix", _STRING, default="ComfyUI"),
                        Choice(
                            "format",
                            default="png",
                            shared=(
                                _combo("bit_depth", ("8-bit", "16-bit")),
                                _combo("input_color_space", ("sRGB",)),
                            ),
                            options=(
                                Option(
                                    "png",
                                    rows=(
                                        Use("bit_depth"),
                                        Use("input_color_space"),
                                    ),
                                ),
                                Option(
                                    "exr",
                                    rows=(
                                        Use(
                                            "bit_depth",
                                            widget=ComboWidget(
                                                options=("32-bit float", "16-bit float")
                                            ),
                                            default="16-bit float",
                                        ),
                                        Use(
                                            "input_color_space",
                                            widget=ComboWidget(
                                                options=("sRGB", "HDR", "linear", "linear ACEScg")
                                            ),
                                        ),
                                    ),
                                ),
                                Option(
                                    "avif",
                                    rows=(
                                        Use(
                                            "bit_depth",
                                            widget=ComboWidget(
                                                options=("auto", "8-bit YUV420", "10-bit YUV420")
                                            ),
                                            default="auto",
                                        ),
                                        Use(
                                            "input_color_space",
                                            widget=ComboWidget(options=("sRGB", "HDR", "HDR PQ")),
                                        ),
                                        _integer("crf", 18, 1, 63),
                                        Choice(
                                            "save_mode",
                                            default="still images",
                                            options=(
                                                Option("still images"),
                                                Option(
                                                    "animated",
                                                    rows=(
                                                        Input(
                                                            "fps",
                                                            _FLOAT,
                                                            default=6.0,
                                                            widget=NumberWidget(min=0.01, max=1000),
                                                        ),
                                                        _integer("loop_count", 0, 0, 1000),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        Output("images", _IMAGE),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            "dinkster.image.save_image",
                            when=when,
                            warning=warning,
                            inputs={
                                **{
                                    name: MappingSource.copy(name)
                                    for name in ("images", "filename_prefix", "mount")
                                },
                                **(
                                    {"format.bit_depth": MappingSource.copy("format.bit_depth")}
                                    if key == "exr"
                                    else {}
                                ),
                            },
                            slot_variants={"images": "one", "format": key},
                            outputs={"images": "images"},
                        )
                        for key, when, warning in (
                            (
                                "avif",
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.value_equals("format", "avif"),
                                    ReplacementPredicate.value_equals(
                                        "format.save_mode", "animated"
                                    ),
                                ),
                                "Animated AVIF is not offered; "
                                "this saves each frame as a still AVIF.",
                            ),
                            (
                                "png",
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.value_equals("format", "png"),
                                    ReplacementPredicate.value_equals("format.bit_depth", "16-bit"),
                                ),
                                "16-bit PNG is not offered; this saves 8-bit PNG.",
                            ),
                            ("exr", ReplacementPredicate.value_equals("format", "exr"), ""),
                            ("avif", ReplacementPredicate.value_equals("format", "avif"), ""),
                            ("png", None, ""),
                        )
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        format: Record,
        filename_prefix: str = "Dinkster",
        mount: str | None = None,
        file_names: list[str] | None = None,
        counter: str = "after the name",
        digits: int = 5,
        workflow: bool = True,
        extra: Members[Record] = Members(),
        captions: list[str] | None = None,
        file_type: str = "txt",
    ) -> Mapping[str, object]:
        original = images.value if isinstance(images, SlotValue) else images
        items: list[Any] = (
            cast(list[Any], original)
            if isinstance(images, SlotValue) and images.variant == "many"
            else [original]
        )
        if file_names is not None and len(file_names) != len(items):
            raise ValueError("file names must have one name per image")
        if captions is not None and len(captions) != len(items):
            raise ValueError("captions must have one caption per image")
        if file_type not in {"txt", "caption"}:
            raise ValueError("caption file type must be txt or caption")
        metadata = {str(field["name"]): str(field["value"]) for field in extra}
        submitted = current_export_snapshot() if workflow else None
        if submitted is not None:
            if submitted.prompt is not None:
                metadata["prompt"] = json.dumps(dict(submitted.prompt))
            metadata.update(
                {key: json.dumps(value) for key, value in (submitted.extra_pnginfo or {}).items()}
            )
        writer = image_writer()
        pil = importlib.import_module("PIL.Image")
        torch = importlib.import_module("torch")
        for index, source in enumerate(items):
            batch = image_batch(source)
            prefix = filename_prefix
            if file_names is not None:
                name = file_names[index].replace("\\", "/").rsplit("/", 1)[-1]
                if not name or name in {".", ".."}:
                    raise ValueError("file names must contain a filename")
                prefix = str(PurePosixPath(filename_prefix).parent / PurePosixPath(name).stem)
            target = writer.output_target(
                prefix,
                mount=mount,
                image_width=int(batch.shape[2]),
                image_height=int(batch.shape[1]),
            )
            for frame in batch:
                with BytesIO() as stream:
                    if format.key == "exr":
                        encoded = encoding.encode_image(
                            frame,
                            "exr",
                            cast(str, format.get("bit_depth", "16-bit float")),
                            "linear",
                        )
                        encoded = encoding.inject_exr_metadata(encoded, None, metadata, "linear")
                        stream.write(encoded)
                    else:
                        pixels = (frame.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
                        image = pil.fromarray(pixels[..., 0] if pixels.shape[-1] == 1 else pixels)
                        options: dict[str, Any] = {}
                        if format.key == "png":
                            info = importlib.import_module("PIL.PngImagePlugin").PngInfo()
                            for key, value in metadata.items():
                                info.add_text(key, value)
                            options.update(
                                compress_level=format.get("compression", 4), pnginfo=info
                            )
                        elif format.key in {"jpeg", "webp", "avif"}:
                            options["quality"] = format.get("quality", 80)
                            if format.key == "webp":
                                options["lossless"] = format.get("lossless", False)
                            if metadata:
                                exif = image.getexif()
                                exif[0x9286] = json.dumps(metadata).encode("utf-8")
                                options["exif"] = exif
                            if format.key == "jpeg":
                                image = image.convert("RGB")
                        else:
                            raise ValueError("format must be png, jpeg, webp, avif or exr")
                        image.save(stream, format=format.key.upper(), **options)
                    ref = writer.save_stream(
                        target,
                        stream,
                        suffix=f".{format.key}",
                        media_type=f"image/{format.key}",
                        limit=ENCODED_MEDIA_LIMIT_BYTES,
                        counter_position=counter,
                        counter_digits=digits,
                    )
                attach_saved_artifact(ref.to_wire())
                if captions is not None:
                    caption_target = {
                        "mount": target["mount"],
                        "prefix": str(
                            PurePosixPath(ref.virtual_path.split("/", 2)[2]).with_suffix(
                                f".{file_type}"
                            )
                        ),
                    }
                    with BytesIO(captions[index].encode("utf-8")) as stream:
                        writer.save_named_stream(
                            caption_target,
                            stream,
                            media_type="text/plain",
                            limit=ENCODED_MEDIA_LIMIT_BYTES,
                        )
        return cls.outputs(images=original)


class SaveAnimatedImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.image.save_animated_image"
        return NodeSchema(
            target,
            display_name="Save Animated Image",
            category="image",
            body=(
                Input("images", _IMAGE),
                *_target(),
                Choice(
                    "format",
                    options=(
                        Option(
                            "webp",
                            rows=(
                                _integer("quality", 80, 0, 100),
                                Input(
                                    "lossless",
                                    _BOOL,
                                    default=True,
                                    widget=BooleanWidget(label_on="on", label_off="off"),
                                ),
                                _combo("method", ("default", "fastest", "slowest")),
                            ),
                        ),
                        Option("png", rows=(_integer("compression", 4, 0, 9),)),
                        Option(
                            "gif",
                            rows=(
                                _integer("colors", 256, 2, 256),
                                Input(
                                    "dither",
                                    _BOOL,
                                    default=True,
                                    widget=BooleanWidget(label_on="on", label_off="off"),
                                ),
                            ),
                        ),
                    ),
                ),
                Input(
                    "fps", _FLOAT, default=6.0, widget=NumberWidget(min=0.01, max=1000, step=0.01)
                ),
                Input(
                    "loop",
                    _INT,
                    default=0,
                    widget=NumberWidget(min=0, max=65535, special={0: "forever"}),
                ),
                Output("images", _IMAGE),
            ),
            idempotent=False,
            output_node=True,
            search_terms=("animation", "gif", "Save Animated PNG", "Save Animated WEBP"),
            replacements=tuple(
                ReplacementRule(
                    from_type=source,
                    source_body=(
                        Input("images", _IMAGE),
                        Input("filename_prefix", _STRING, default="ComfyUI"),
                        Input("fps", _FLOAT, default=6.0, widget=NumberWidget(min=0.01, max=1000)),
                        *(
                            (
                                Input("lossless", _BOOL, default=True),
                                _integer("quality", 80, 0, 100),
                                _combo("method", ("default", "fastest", "slowest")),
                            )
                            if format_name == "webp"
                            else (_integer("compress_level", 4, 0, 9),)
                        ),
                        Output("images", _IMAGE),
                    ),
                    cases=(
                        ReplacementCase.build(
                            target,
                            inputs={
                                **{
                                    name: MappingSource.copy(name)
                                    for name in ("images", "filename_prefix", "fps", "mount")
                                },
                                **{f"format.{new}": MappingSource.copy(old) for old, new in fields},
                            },
                            outputs={"images": "images"},
                            slot_variants={"format": format_name},
                        ),
                    ),
                )
                for source, format_name, fields in (
                    (
                        "SaveAnimatedWEBP",
                        "webp",
                        (("lossless", "lossless"), ("quality", "quality"), ("method", "method")),
                    ),
                    ("SaveAnimatedPNG", "png", (("compress_level", "compression"),)),
                )
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        format: Record,
        fps: float = 6.0,
        loop: int = 0,
        filename_prefix: str = "Dinkster",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        if fps <= 0 or not 0 <= loop <= 65535:
            raise ValueError("fps must be positive and loop between 0 and 65535")
        batch = image_batch(images)
        pil = importlib.import_module("PIL.Image")
        pixels = (batch.clamp(0, 1) * 255).to(importlib.import_module("torch").uint8).cpu().numpy()
        frames = [
            pil.fromarray(frame[..., 0] if frame.shape[-1] == 1 else frame) for frame in pixels
        ]
        options: dict[str, Any] = {"duration": max(1, round(1000 / fps)), "loop": loop}
        if format.key == "webp":
            options.update(
                quality=format.get("quality", 80),
                lossless=format.get("lossless", True),
                method={"default": 4, "fastest": 0, "slowest": 6}[
                    cast(str, format.get("method", "default"))
                ],
            )
        elif format.key == "png":
            options["compress_level"] = format.get("compression", 4)
        elif format.key == "gif":
            dither = pil.Dither.FLOYDSTEINBERG if format.get("dither", True) else pil.Dither.NONE
            colors = cast(int, format.get("colors", 256))
            frames = [
                frame.convert("RGB").quantize(colors=colors, dither=dither) for frame in frames
            ]
        else:
            raise ValueError("format must be webp, png or gif")
        writer = image_writer()
        with BytesIO() as stream:
            frames[0].save(
                stream,
                format=format.key.upper(),
                save_all=True,
                append_images=frames[1:],
                **options,
            )
            ref = writer.save_stream(
                writer.output_target(
                    filename_prefix,
                    mount=mount,
                    image_width=int(batch.shape[2]),
                    image_height=int(batch.shape[1]),
                ),
                stream,
                suffix=f".{format.key}",
                media_type=f"image/{format.key}",
                limit=ENCODED_MEDIA_LIMIT_BYTES,
            )
        attach_saved_artifact(ref.to_wire())
        return cls.outputs(images=images)
