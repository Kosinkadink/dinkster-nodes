"""Image files read from places and written to mounted destinations."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from dataclasses import replace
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
    Formula,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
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
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    SaveTargetWidget,
    Section,
    SlotValue,
    SourceFilenameSpec,
    StringWidget,
    TypeChoice,
    TypeExpr,
    Use,
    ValueTransform,
    Variant,
    attach_saved_artifact,
    current_export_snapshot,
    image_place_files,
)

from .ported import advanced_image_encoding as encoders
from .ported.image_file_tools import image_batch, image_writer, load_image, load_image_batch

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


_BIT_DEPTHS = {
    "png": ("auto", "8-bit", "16-bit"),
    "avif": ("auto", "8-bit", "10-bit"),
    "exr": ("auto", "16-bit float", "32-bit float"),
}
_COLOR_SPACES = {
    "avif": ("sRGB", "HDR (HLG)", "HDR (PQ)"),
    "exr": ("sRGB", "HDR (HLG)", "linear", "linear ACEScg"),
}
# The names the encoders use for the color space choices.
_ENCODER_COLOR_SPACES = {"HDR (HLG)": "HDR", "HDR (PQ)": "HDR PQ"}


def encoding_rows(leader: str, formats: tuple[str, ...]) -> tuple[Input, ...]:
    """The "color space" and "bit depth" rows of ``formats``, each shown only while
    ``leader`` holds its format. An HDR avif is always 10-bit, so its bit depth
    is not shown. A row's id is its format and name, such as ``avif_bit_depth``."""
    rows: list[Input] = []
    for key in formats:
        chosen = f'{leader} == "{key}"'
        if key in _COLOR_SPACES:
            rows.append(
                Input(
                    f"{key}_color_space",
                    _COMBO,
                    default="sRGB",
                    label="color space",
                    widget=ComboWidget(options=_COLOR_SPACES[key]),
                    visible=Formula(chosen),
                )
            )
        rows.append(
            Input(
                f"{key}_bit_depth",
                _COMBO,
                default="auto",
                label="bit depth",
                widget=ComboWidget(options=_BIT_DEPTHS[key]),
                visible=Formula(
                    f'{chosen} and avif_color_space == "sRGB"' if key == "avif" else chosen
                ),
            )
        )
    return tuple(rows)


def chosen_encoding(file_format: str, rows: Mapping[str, str]) -> tuple[str, str]:
    """The encoder's color space and bit depth from the rows of ``encoding_rows``."""
    color_space = rows.get(f"{file_format}_color_space", "sRGB")
    bit_depth = rows.get(f"{file_format}_bit_depth", "auto")
    if file_format == "avif" and color_space != "sRGB":
        bit_depth = "10-bit"
    if bit_depth == "auto":
        bit_depth = "16-bit float" if file_format == "exr" else "8-bit"
    return _ENCODER_COLOR_SPACES.get(color_space, color_space), bit_depth


def avif_crf(quality: int) -> int:
    """The AV1 crf for a quality: 100 minus it, up to crf's limit of 63.

    Save Image (Advanced) imports its crf as 100 minus crf, so it keeps its crf."""
    return min(63, 100 - quality)


def _avif_import(quality_in: str) -> dict[str, MappingSource]:
    """Save Image (Advanced)'s avif rows: crf becomes quality, its names become ours."""
    return {
        f"{quality_in}.quality": MappingSource.from_value(
            "format.crf", ValueTransform.scale(-1, 100)
        ),
        "avif_color_space": MappingSource.from_value(
            "format.input_color_space",
            ValueTransform.enum_rename({"sRGB": "sRGB", "HDR": "HDR (HLG)", "HDR PQ": "HDR (PQ)"}),
        ),
        "avif_bit_depth": MappingSource.from_value(
            "format.bit_depth",
            ValueTransform.enum_rename(
                {"auto": "auto", "8-bit YUV420": "8-bit", "10-bit YUV420": "10-bit"}
            ),
        ),
    }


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
                ReplacementRule(
                    from_type="VHS_LoadImagePath",
                    migration=ReplacementMigration(
                        ("image", "custom_width", "custom_height", "vae")
                    ),
                    source_body=(
                        Input("image", _STRING),
                        _integer("custom_width", 0, 0, 16384),
                        _integer("custom_height", 0, 0, 16384),
                        Input("vae", TypeExpr.concrete("VAE"), required=False),
                        Output("IMAGE", TypeExpr.union(IMAGE_TYPE, "LATENT")),
                        Output("mask", _MASK),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            target,
                            when=ReplacementPredicate.all_of(
                                *(
                                    (
                                        ReplacementPredicate.value_equals("custom_width", 0),
                                        ReplacementPredicate.value_equals("custom_height", 0),
                                        ReplacementPredicate.not_(
                                            ReplacementPredicate.input_connected("custom_width")
                                        ),
                                        ReplacementPredicate.not_(
                                            ReplacementPredicate.input_connected("custom_height")
                                        ),
                                    )
                                    if not resized
                                    else ()
                                ),
                                *((ReplacementPredicate.input_connected("vae"),) if encode else ()),
                            )
                            if not resized or encode
                            else None,
                            nodes={
                                **(
                                    {"resize": ReplacementNode.build("dinkster.image.resize")}
                                    if resized
                                    else {}
                                ),
                                **(
                                    {"encode": ReplacementNode.build("dinkster.latent.vae_encode")}
                                    if encode
                                    else {}
                                ),
                            },
                            slot_variants={
                                **(
                                    {"resize:to": "size", "resize:to.fit": "fill and crop"}
                                    if resized
                                    else {}
                                ),
                            },
                            inputs={
                                **(
                                    {
                                        "resize:to.width": MappingSource.copy("custom_width"),
                                        "resize:to.height": MappingSource.copy("custom_height"),
                                        "resize:multiple": MappingSource.constant(8),
                                        "resize:method": MappingSource.constant("lanczos"),
                                    }
                                    if resized
                                    else {}
                                ),
                                **(
                                    {
                                        "encode:vae": MappingSource.copy("vae"),
                                        "encode:tiles": MappingSource.constant(False),
                                    }
                                    if encode
                                    else {}
                                ),
                            },
                            links=(
                                *((ReplacementLink("images", "resize:input"),) if resized else ()),
                                *(
                                    (
                                        ReplacementLink(
                                            "resize:output" if resized else "images",
                                            "encode:pixels",
                                        ),
                                    )
                                    if encode
                                    else ()
                                ),
                            ),
                            outputs={
                                "encode:LATENT"
                                if encode
                                else "resize:output"
                                if resized
                                else "images": "IMAGE",
                                "mask": "mask",
                            },
                            discard_inputs=("image",),
                            warning="The file must be chosen again.",
                        )
                        for resized in (False, True)
                        for encode in (True, False)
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


def _vhs_folder_rules() -> tuple[ReplacementRule, ...]:
    rules: list[ReplacementRule] = []
    for source in ("VHS_LoadImages", "VHS_LoadImagesPath"):
        path = source.endswith("Path")
        cases: list[ReplacementCase] = []
        for mode, condition_input, condition_default in (
            ("all", "select_every_nth", 1),
            ("wired cap", "image_load_cap", 0),
            ("every nth", "image_load_cap", 0),
            ("capped", "image_load_cap", 0),
        ):
            picked = mode != "all"
            wired_cap = mode == "wired cap"
            capped = mode in {"capped", "wired cap"}
            image = "cap:batch" if capped else "pick:batch" if picked else "load_as.images"
            warning = "The transparency mask was not kept."
            if path:
                warning = "The folder must be chosen again. " + warning
            if picked:
                warning += (
                    " Every picture is loaded before every nth is picked, which uses more memory."
                )
            cases.append(
                ReplacementCase.build(
                    "dinkster.image.load_images",
                    when=ReplacementPredicate.all_of(
                        ReplacementPredicate.not_(
                            ReplacementPredicate.input_connected(condition_input)
                        ),
                        ReplacementPredicate.any_of(
                            ReplacementPredicate.value_equals(condition_input, condition_default),
                            ReplacementPredicate.not_(
                                ReplacementPredicate.value_present(condition_input)
                            ),
                        ),
                    )
                    if mode in {"all", "every nth"}
                    else ReplacementPredicate.input_connected("image_load_cap")
                    if wired_cap
                    else None,
                    nodes={
                        "info": ReplacementNode.build("dinkster.image.info"),
                        **(
                            {"pick": ReplacementNode.build("dinkster.image.pick_from_batch")}
                            if picked
                            else {}
                        ),
                        **(
                            {"cap": ReplacementNode.build("dinkster.image.pick_from_batch")}
                            if capped
                            else {}
                        ),
                        **(
                            {
                                "selected": ReplacementNode.build("dinkster.image.info"),
                                "count": ReplacementNode.build(
                                    "dinkster.utilities.math_expression"
                                ),
                            }
                            if wired_cap
                            else {}
                        ),
                    },
                    slot_variants={
                        "load_as": "batch",
                        **({"pick:pick": "every nth"} if picked else {}),
                        **({"cap:pick": "range"} if capped else {}),
                    },
                    inputs={
                        "start": MappingSource.copy("skip_first_images"),
                        "limit": MappingSource.constant(0)
                        if picked
                        else MappingSource.copy("image_load_cap"),
                        **(
                            {}
                            if path
                            else {
                                "place": MappingSource.from_value(
                                    "directory", ValueTransform.prefix("mounts/input/")
                                )
                            }
                        ),
                        **(
                            {"pick:pick.nth": MappingSource.copy("select_every_nth")}
                            if picked
                            else {}
                        ),
                        **(
                            {"cap:pick.count": MappingSource.copy("image_load_cap")}
                            if mode == "capped"
                            else {}
                        ),
                        **(
                            {
                                "count:expression": MappingSource.constant(
                                    "max(1, a if a > 0 else b)"
                                )
                            }
                            if wired_cap
                            else {}
                        ),
                    },
                    input_families={
                        "count:values": InputFamilyMapping.from_members(
                            InputFamilyMember.build(
                                "a", inputs={"value": MappingSource.link("image_load_cap")}
                            ),
                            InputFamilyMember.build("b", inputs={}),
                        ),
                    }
                    if wired_cap
                    else {},
                    links=(
                        ReplacementLink(image, "info:image"),
                        *((ReplacementLink("load_as.images", "pick:batch"),) if picked else ()),
                        *((ReplacementLink("pick:batch", "cap:batch"),) if capped else ()),
                        *(
                            (
                                ReplacementLink("pick:batch", "selected:image"),
                                ReplacementLink("selected:count", "count:values.b"),
                                ReplacementLink("count:INT", "cap:pick.count"),
                            )
                            if wired_cap
                            else ()
                        ),
                    ),
                    outputs={image: "IMAGE", "info:count": "frame_count"},
                    warning=warning,
                    discard_inputs=("meta_batch", "directory") if path else ("meta_batch",),
                )
            )
        rules.append(
            ReplacementRule(
                source,
                tuple(cases),
                migration=ReplacementMigration(
                    ("directory", "image_load_cap", "skip_first_images", "select_every_nth")
                ),
                source_body=(
                    Input("directory", _STRING, widget=StringWidget()),
                    _integer("image_load_cap", 0, 0, 2**53 - 1),
                    _integer("skip_first_images", 0, 0, 2**53 - 1),
                    _integer("select_every_nth", 1, 1, 2**53 - 1),
                    Input("meta_batch", TypeExpr.concrete("VHS_BatchManager"), required=False),
                    Output("IMAGE", _IMAGE),
                    Output("MASK", _MASK),
                    Output("frame_count", _INT),
                ),
            )
        )
    return tuple(rules)


class LoadImages(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.load_images",
            version=2,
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
                Choice(
                    "load_as",
                    label="as",
                    default="list",
                    options=(
                        Option("list", rows=(Output("images", TypeExpr.list_of(_IMAGE)),)),
                        Option("batch", rows=(Output("images", _IMAGE),)),
                    ),
                ),
                Output("file_names", TypeExpr.list_of(_STRING)),
            ),
            idempotent=False,
            search_terms=("image folder", "load directory", "image files"),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    from_type=schema.node_type,
                    from_signature="49862e1b1f0ba3483a9c6d9b31a07a91af56a413",
                    note="Keep the image list and its wires under the as choice.",
                    source_body=(
                        *schema.body[:2],
                        Output("images", TypeExpr.list_of(_IMAGE)),
                        Output("file_names", TypeExpr.list_of(_STRING)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"load_as": "list"},
                            inputs={
                                name: MappingSource.copy(name)
                                for name in (
                                    "place",
                                    "sort",
                                    "start",
                                    "limit",
                                    "include_subfolders",
                                )
                            },
                            outputs={"load_as.images": "images", "file_names": "file_names"},
                        ),
                    ),
                ),
                *_vhs_folder_rules(),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        place: str,
        load_as: Record | None = None,
        sort: str = "name",
        start: int = 0,
        limit: int = 0,
        include_subfolders: bool = False,
    ) -> Mapping[str, object]:
        files = image_place_files(
            place, recursive=include_subfolders, sort=sort, start=start, limit=limit
        )
        if load_as is not None and load_as.key == "batch" and not files:
            raise ValueError("input 'place': No pictures in this folder.")
        images = (
            load_image_batch([ref for _, ref in files])
            if load_as is not None and load_as.key == "batch"
            else [load_image(ref)[0] for _, ref in files]
        )
        return cls.outputs(load_as={"images": images}, file_names=[name for name, _ in files])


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
                        Option("exr"),
                    ),
                    shared=(_integer("quality", 80, 1, 100),),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        *encoding_rows("format", ("png", "avif", "exr")),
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
                            slot_variants={"format": "png"},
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
                    cases=(
                        *(
                            ReplacementCase.build(
                                "dinkster.video.save_video",
                                when=ReplacementPredicate.all_of(
                                    ReplacementPredicate.value_equals("format", "avif"),
                                    ReplacementPredicate.value_equals(
                                        "format.save_mode", "animated"
                                    ),
                                    *(
                                        (ReplacementPredicate.input_connected("images"),)
                                        if wired
                                        else ()
                                    ),
                                    *(
                                        (
                                            ReplacementPredicate.value_equals(
                                                "format.save_mode.loop_count", count
                                            ),
                                        )
                                        if count is not None
                                        else ()
                                    ),
                                ),
                                warning=""
                                if count is not None
                                else "A set number of loops is not offered; this plays once.",
                                inputs={
                                    "video": MappingSource.copy("images"),
                                    **(
                                        {"video.fps": MappingSource.copy("format.save_mode.fps")}
                                        if wired
                                        else {}
                                    ),
                                    "filename_prefix": MappingSource.copy("filename_prefix"),
                                    "format.loop": MappingSource.constant(loop),
                                    **_avif_import("format"),
                                },
                                slot_variants={"video": "images", "format": "avif"},
                                outputs={"result": "images"},
                            )
                            # Save Video's fps row exists only while images are wired.
                            for wired in (True, False)
                            for count, loop in ((0, "forever"), (1, "once"), (None, "once"))
                        ),
                        *(
                            ReplacementCase.build(
                                "dinkster.image.save_image",
                                when=None
                                if key == "png"
                                else ReplacementPredicate.value_equals("format", key),
                                inputs={
                                    **{
                                        name: MappingSource.copy(name)
                                        for name in ("images", "filename_prefix", "mount")
                                    },
                                    **imported,
                                },
                                slot_variants={"format": key},
                                outputs={"images": "images"},
                            )
                            for key, imported in (
                                (
                                    "exr",
                                    {
                                        "exr_bit_depth": MappingSource.copy("format.bit_depth"),
                                        "exr_color_space": MappingSource.from_value(
                                            "format.input_color_space",
                                            ValueTransform.enum_rename(
                                                {
                                                    "sRGB": "sRGB",
                                                    "HDR": "HDR (HLG)",
                                                    "linear": "linear",
                                                    "linear ACEScg": "linear ACEScg",
                                                }
                                            ),
                                        ),
                                    },
                                ),
                                ("avif", _avif_import("format")),
                                (
                                    "png",
                                    {"png_bit_depth": MappingSource.copy("format.bit_depth")},
                                ),
                            )
                        ),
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
        png_bit_depth: str = "auto",
        avif_color_space: str = "sRGB",
        avif_bit_depth: str = "auto",
        exr_color_space: str = "sRGB",
        exr_bit_depth: str = "auto",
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
        if format.key not in {"png", "jpeg", "webp", "avif", "exr"}:
            raise ValueError("format must be png, jpeg, webp, avif or exr")
        color_space, bit_depth = chosen_encoding(
            format.key,
            {
                "png_bit_depth": png_bit_depth,
                "avif_color_space": avif_color_space,
                "avif_bit_depth": avif_bit_depth,
                "exr_color_space": exr_color_space,
                "exr_bit_depth": exr_bit_depth,
            },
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
                        encoded = encoders.encode_image(frame, "exr", bit_depth, color_space)
                        stream.write(
                            encoders.inject_exr_metadata(encoded, None, metadata, color_space)
                        )
                    elif format.key == "png" and bit_depth == "16-bit":
                        encoded = encoders.encode_image(
                            frame,
                            "png",
                            "16-bit",
                            "sRGB",
                            compression=cast(int, format.get("compression", 4)),
                        )
                        stream.write(encoders.inject_png_metadata(encoded, metadata))
                    elif format.key == "avif" and bit_depth == "10-bit":
                        stream.write(
                            encoders.encode_avif(
                                frame.unsqueeze(0),
                                "10-bit YUV420",
                                color_space,
                                avif_crf(cast(int, format.get("quality", 80))),
                                metadata=metadata,
                            )
                        )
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
