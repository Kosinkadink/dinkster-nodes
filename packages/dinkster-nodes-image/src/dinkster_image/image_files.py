"""Image files read from places and written to mounted destinations."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import threading
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    ENCODED_MEDIA_LIMIT_BYTES,
    IMAGE_TYPE,
    IMAGE_WORKING_SET_LIMIT_BYTES,
    MOUNT_TYPE,
    AssetRef,
    AssetWidget,
    BooleanWidget,
    Choice,
    ComboOption,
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
    MirrorBinding,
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
    ReplacementNotice,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    Rule,
    SaveTargetWidget,
    Section,
    SlotValue,
    SourceFilenameSpec,
    StringWidget,
    TypeChoice,
    TypeExpr,
    Upstream,
    Use,
    ValueTransform,
    Variant,
    annotate_mask,
    attach_saved_artifact,
    current_export_snapshot,
    is_edited_image,
    materialize_image,
    media_semantics,
    needed_outputs,
    open_media_window,
    pack_logger,
    place_files,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOL
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MASK as _MASK
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.declarations import integer_input as _integer
from dinkster_pack_helpers.media_output import media_output

from .ported import advanced_image_encoding as encoders
from .ported.image_file_tools import check_save_shape, image_writer, load_image, load_image_batch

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


_log = pack_logger("dinkster-image")

# Automatic1111 writes its settings text only into these formats, and
# Civitai's reader reads only these.
_SETTINGS_TEXT_FORMATS = " or ".join(f'format == "{key}"' for key in ("png", "jpeg", "webp"))
_SETTINGS_TEXT_TOOLTIP = (
    "Writes the prompt and settings into the file as plain text that Civitai and image "
    "browsers read. The workflow is saved separately and is not affected."
)


def _settings_rows() -> tuple[Input | Section, ...]:
    """The "settings text" switch and, while it is on, a closed "Settings" group
    whose rows the editor fills from the workflow behind the images."""
    shown = Formula(f"settings_text and ({_SETTINGS_TEXT_FORMATS})")

    def found(
        name: Literal[
            "prompt", "negative_prompt", "seed", "steps", "cfg", "sampler", "scheduler", "model"
        ],
        type: TypeExpr,
        label: str = "",
        widget: StringWidget | AssetWidget | None = None,
    ) -> Input:
        return Input(
            name,
            type,
            required=False,
            label=label,
            widget=widget,
            automatic=Upstream(input="images", setting=name),
        )

    return (
        Input(
            "settings_text",
            _BOOL,
            default=False,
            label="settings text",
            tooltip=_SETTINGS_TEXT_TOOLTIP,
            widget=BooleanWidget(label_on="on", label_off="off"),
            visible=Formula(_SETTINGS_TEXT_FORMATS),
        ),
        Section(
            "settings",
            label="Settings",
            collapsed=True,
            visible=shown,
            rows=(
                found("prompt", _STRING, widget=StringWidget(multiline=True)),
                found("negative_prompt", _STRING, "negative prompt", StringWidget(multiline=True)),
                found("seed", _INT),
                found("steps", _INT),
                found("cfg", _FLOAT),
                found("sampler", _STRING),
                found("scheduler", _STRING),
                # No model kind, so the editor does not count Save Image as using a model.
                found("model", TypeExpr.concrete(ASSET_TYPE), widget=AssetWidget()),
            ),
        ),
    )


def _quote(value: object) -> str:
    """Automatic1111's infotext_utils.quote: a value holding a comma, colon or
    line break is written as a JSON string."""
    text = str(value)
    if "," not in text and "\n" not in text and ":" not in text:
        return text
    return json.dumps(text, ensure_ascii=False)


def automatic1111_text(
    width: int,
    height: int,
    *,
    prompt: str | None,
    negative_prompt: str | None,
    seed: int | None,
    steps: int | None,
    cfg: float | None,
    sampler: str | None,
    scheduler: str | None,
    model: object,
) -> str | None:
    """The settings text as Automatic1111's processing.create_infotext writes it,
    or None when fewer than three settings are known, counting Size: readers
    take the last line as settings only from three "key: value" pairs on."""
    model_name = model_hash = None
    if isinstance(model, AssetRef):
        model_hash = _model_hash(model)
    if model is not None:
        name = str(getattr(model, "name", "")).replace("\\", "/").rsplit("/", 1)[-1]
        model_name = PurePosixPath(name).stem or None
    # Automatic1111 prints the number as it holds it; a whole cfg arrives as 7, not 7.0.
    if cfg is not None and float(cfg).is_integer():
        cfg = int(cfg)
    params = {
        "Steps": steps,
        "Sampler": sampler or None,
        "Schedule type": scheduler or None,
        "CFG scale": cfg,
        "Seed": seed,
        "Size": f"{width}x{height}",
        "Model hash": model_hash,
        "Model": model_name,
    }
    known = {key: value for key, value in params.items() if value is not None and value != ""}
    if len(known) < 3:
        return None
    line = ", ".join(f"{key}: {_quote(value)}" for key, value in known.items())
    negative = f"\nNegative prompt: {negative_prompt}" if negative_prompt else ""
    return f"{prompt or ''}{negative}\n{line}".strip()


# A model's SHA-256 by its digest. Hashing a model takes long, so it is done
# once per file in the background, and kept in a file under the Dinkster home
# so it survives restarts.
_model_sha256: dict[str, str] = {}
_hashing: set[str] = set()
_hashes_lock = threading.Lock()


def _hashes_file() -> Path:
    home = Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
    return home / "model-sha256.json"


def _stored_hashes() -> dict[str, str]:
    try:
        stored = json.loads(_hashes_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(stored, dict):
        return {}
    return {
        str(digest): sha
        for digest, sha in cast(dict[object, object], stored).items()
        if isinstance(sha, str)
    }


def _model_hash(model: AssetRef) -> str | None:
    """Automatic1111's model hash (AutoV2: the first 10 hex characters of the file's
    SHA-256), or None while it is not known yet. An unknown hash starts hashing
    the file in the background; saving never waits for it."""
    with _hashes_lock:
        if model.digest not in _model_sha256:
            _model_sha256.update(_stored_hashes())
        if model.digest in _model_sha256:
            return _model_sha256[model.digest][:10]
        if model.digest in _hashing:
            return None
        _hashing.add(model.digest)
    threading.Thread(target=_hash_model, args=(model,), name="model sha256", daemon=True).start()
    return None


def _hash_model(model: AssetRef) -> None:
    try:
        digest = hashlib.sha256()
        with model.open() as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        sha256 = digest.hexdigest()
    except Exception as error:  # noqa: BLE001 - the text is written without the hash
        # The digest stays marked as hashing, so an unreadable file is not retried
        # on every save in this process.
        _log.warning("could not hash model %s: %s", model.name, error)
        return
    with _hashes_lock:
        _model_sha256[model.digest] = sha256
        _hashing.discard(model.digest)
        path = _hashes_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temporary.write_text(
                json.dumps({**_stored_hashes(), **_model_sha256}, sort_keys=True), encoding="utf-8"
            )
            os.replace(temporary, path)
        except OSError as error:
            # Kept for this process only, as when the home is not writable here.
            _log.debug("could not keep model hashes in %s: %s", path, error)


_KEEP_ALPHA = "Keep source alpha"
_RGB_ONLY = "RGB only"


def _load_channels() -> Input:
    return Input(
        "channels",
        _COMBO,
        label="Alpha",
        default=_KEEP_ALPHA,
        widget=ComboWidget(
            (ComboOption(_KEEP_ALPHA, label="Keep"), ComboOption(_RGB_ONLY, label="Discard"))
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
                _load_channels(),
                Section(
                    "mask",
                    label="Mask",
                    collapsed=True,
                    rows=(_combo("mask_from", ("alpha", "red", "green", "blue")),),
                ),
                Output(
                    "images",
                    _IMAGE,
                    preserve_precision=False,
                    represents=OutputRepresents(
                        input="image",
                        rendition=Formula(
                            f"'decoded-image' if channels == '{_KEEP_ALPHA}' "
                            f"else 'decoded-image-rgb' if channels == '{_RGB_ONLY}' else ''"
                        ),
                    ),
                ),
                Output("mask", _MASK, preserve_precision=False),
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
                            inputs={
                                "image": MappingSource.copy("image"),
                                "channels": MappingSource.constant(_RGB_ONLY),
                            },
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
                            inputs={
                                "image": MappingSource.copy("image"),
                                "channels": MappingSource.constant(_RGB_ONLY),
                            },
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
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.output_connected("mask")
                                ),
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
                                ReplacementPredicate.input_connected("vae")
                                if encode
                                else ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("vae")
                                ),
                            ),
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
                                "image": MappingSource.copy("image"),
                                "channels": MappingSource.constant(_RGB_ONLY),
                                **(
                                    {
                                        "resize:to.width": MappingSource.copy("custom_width"),
                                        "resize:to.height": MappingSource.copy("custom_height"),
                                        "resize:multiple": MappingSource.constant(1),
                                        "resize:method": MappingSource.constant(
                                            "bicubic (ffmpeg, 8-bit)"
                                        ),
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
                        )
                        for resized in (False, True)
                        for encode in (True, False)
                        if not (resized and encode)
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls, *, image: object, channels: str = _KEEP_ALPHA, mask_from: str = "alpha"
    ) -> Mapping[str, object]:
        images, mask = load_image(image, keep_alpha=channels == _KEEP_ALPHA)
        if mask_from != "alpha":
            indices = {"red": 0, "green": 1, "blue": 2}
            if mask_from not in indices:
                raise ValueError("mask from must be alpha, red, green or blue")
            mask = annotate_mask(
                images[..., indices[mask_from]].clone(),
                preserve_precision=media_semantics(images).get("preserve_precision") is not False,
            )
        return cls.outputs(images=images, mask=mask)


def _vhs_folder_rules() -> tuple[ReplacementRule, ...]:
    rules: list[ReplacementRule] = []
    for source in ("VHS_LoadImages", "VHS_LoadImagesPath"):
        path = source.endswith("Path")
        cases: list[ReplacementCase] = []
        for picked in (False, True):
            cases.append(
                ReplacementCase.build(
                    "dinkster.image.load_images",
                    when=ReplacementPredicate.all_of(
                        ReplacementPredicate.not_(
                            ReplacementPredicate.input_connected("select_every_nth")
                        ),
                        ReplacementPredicate.any_of(
                            ReplacementPredicate.value_equals("select_every_nth", 1),
                            ReplacementPredicate.not_(
                                ReplacementPredicate.value_present("select_every_nth")
                            ),
                        ),
                    )
                    if not picked
                    else None,
                    nodes={
                        "info": ReplacementNode.build("dinkster.image.info"),
                    },
                    slot_variants={
                        "load_as": "batch",
                        "pick": "every-nth" if picked else "every-file",
                    },
                    inputs={
                        "channels": MappingSource.constant(_RGB_ONLY),
                        "start": MappingSource.copy("skip_first_images"),
                        "limit": MappingSource.copy("image_load_cap"),
                        **(
                            {}
                            if path
                            else {
                                "place": MappingSource.from_value(
                                    "directory", ValueTransform.prefix("mounts/input/")
                                )
                            }
                        ),
                        **({"pick.nth": MappingSource.copy("select_every_nth")} if picked else {}),
                    },
                    links=(ReplacementLink("load_as.images", "info:image"),),
                    outputs={
                        "load_as.images": "IMAGE",
                        "load_as.masks": "MASK",
                        "info:count": "frame_count",
                    },
                    warning="The folder must be chosen again." if path else "",
                    discard_inputs=("meta_batch", "directory") if path else ("meta_batch",),
                    warning_inputs=("directory",) if path else (),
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
                _load_channels(),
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
                        Choice(
                            "pick",
                            default="every-file",
                            options=(
                                Option("every-file", label="every file"),
                                Option(
                                    "every-nth",
                                    label="every nth",
                                    rows=(
                                        Input(
                                            "nth",
                                            _INT,
                                            default=2,
                                            widget=NumberWidget(min=1, step=1),
                                        ),
                                    ),
                                ),
                            ),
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
                        Option(
                            "list",
                            rows=(
                                Output(
                                    "images", TypeExpr.list_of(_IMAGE), preserve_precision=False
                                ),
                                Output("masks", TypeExpr.list_of(_MASK), preserve_precision=False),
                            ),
                        ),
                        Option(
                            "batch",
                            rows=(
                                Output("images", _IMAGE, preserve_precision=False),
                                Output("masks", _MASK, preserve_precision=False),
                            ),
                        ),
                    ),
                ),
                Output("file_names", TypeExpr.list_of(_STRING)),
            ),
            idempotent=False,
            search_terms=("image folder", "load directory", "image files"),
            validate=(
                Rule(
                    Formula(
                        'load_as != "batch" '
                        "or file_count(place, include_subfolders, start + 1) > start"
                    ),
                    "No pictures in this folder.",
                    severity="warning",
                ),
            ),
        )
        return replace(
            schema,
            replacements=(*_vhs_folder_rules(),),
        )

    @classmethod
    def execute(
        cls,
        *,
        place: str,
        channels: str = _KEEP_ALPHA,
        load_as: Record | None = None,
        sort: str = "name",
        start: int = 0,
        limit: int = 0,
        pick: Record | None = None,
        include_subfolders: bool = False,
    ) -> Mapping[str, object]:
        nth = cast(int, pick.get("nth", 2)) if pick is not None and pick.key == "every-nth" else 1
        if nth < 1:
            raise ValueError("nth must be at least 1")
        files = place_files(
            place,
            accept=_IMAGE_TYPES,
            recursive=include_subfolders,
            sort=sort,
            start=start,
            limit=limit * nth,
        )[::nth]
        if load_as is not None and load_as.key == "batch" and not files:
            raise ValueError("input 'place': No pictures in this folder.")
        needed = needed_outputs()
        want_masks = needed is None or "load_as.masks" in needed
        keep_alpha = channels == _KEEP_ALPHA
        batch = load_as is not None and load_as.key == "batch"
        if not batch:
            loaded = [
                load_image(ref, include_mask=want_masks, keep_alpha=keep_alpha) for _, ref in files
            ]
            result = {"images": [image for image, _ in loaded]}
            if want_masks:
                result["masks"] = [mask for _, mask in loaded]
            return cls.outputs(load_as=result, file_names=[name for name, _ in files])
        images, masks = load_image_batch(
            [ref for _, ref in files], include_masks=want_masks, keep_alpha=keep_alpha
        )
        result = {"images": images}
        if want_masks:
            result["masks"] = masks
        return cls.outputs(load_as=result, file_names=[name for name, _ in files])


@contextmanager
def _save_frames(source: Any, *, png: bool) -> Generator[tuple[Any, Iterator[Any]]]:
    if not hasattr(source, "shape"):
        source = materialize_image(source)
    check_save_shape(source.shape, png=png)
    if is_edited_image(source):
        # The reader can hold raw, stacked, transformed and output frames together.
        with open_media_window(
            source, max_window_bytes=IMAGE_WORKING_SET_LIMIT_BYTES // 4
        ) as reader:
            frames = (
                materialize_image(reader.read(i, 1, normalize=True))[0]
                for i in range(source.shape[0])
            )
            yield source.shape, frames
    else:
        # Slice before converting: read-only arrays need a writable Torch copy.
        yield source.shape, (materialize_image(source[i]) for i in range(source.shape[0]))


def _avif_quality_cases() -> Iterator[tuple[ReplacementPredicate, MappingSource | None]]:
    p = ReplacementPredicate
    yield p.any_of(p.input_connected("quality"), p.input_controlled("quality")), None
    # Group the exact integer conversion by offset from 5/8, the closest
    # eighth to 63/100. Binary-exact scales keep the rule small without
    # relying on floating-point rounding at import (notably quality 50).
    offsets: dict[float, list[ReplacementPredicate]] = {}
    for quality in range(1, 101):
        converted = 100 - max(1, ((100 - quality) * 63 + 50) // 100)
        offsets.setdefault(converted - quality * 5 / 8, []).append(
            p.value_equals("quality", quality)
        )
    for offset, matches in offsets.items():
        yield (
            p.any_of(*matches),
            MappingSource.from_value("quality", ValueTransform.scale(5 / 8, offset)),
        )
    yield p.always(), None


class SaveImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "dinkster.image.save_image",
            display_name="Save Image",
            category="image",
            mirror_bindings={"original": MirrorBinding("images")},
            body=(
                TypeChoice(
                    "images",
                    variants=(Variant("one", _IMAGE), Variant("many", TypeExpr.list_of(_IMAGE))),
                    default="one",
                    type_variable="T",
                    allow_rounding_when={
                        "format": ("png", "jpeg", "webp"),
                        "png_bit_depth": ("auto", "8-bit"),
                    },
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
                                *_settings_rows(),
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
                Output(
                    "images",
                    TypeExpr.variable("T"),
                    preserve_precision=False,
                    mirror=Formula("original"),
                ),
            ),
            idempotent=False,
            output_node=True,
            search_terms=("export image", "write image", "Save Image (Advanced)"),
            replacements=(
                ReplacementRule(
                    "SaveImageKJ",
                    migration=ReplacementMigration(
                        (
                            "images",
                            "filename_prefix",
                            "output_folder",
                            "caption_file_extension",
                            "caption",
                            "format",
                            "quality",
                        )
                    ),
                    source_body=(
                        Input("images", _IMAGE),
                        Input("filename_prefix", _STRING, default="ComfyUI"),
                        Input("output_folder", _STRING, default="output"),
                        Input("caption_file_extension", _STRING, default=".txt", required=False),
                        Input("caption", _STRING, required=False, pin_first=True),
                        _combo("format", ("png", "jpeg (no metadata)", "webp", "avif")),
                        _integer("quality", 90, 1, 100),
                        Output("filename", _STRING),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            "dinkster.image.save_image",
                            when=ReplacementPredicate.all_of(
                                *(
                                    (ReplacementPredicate.value_equals("format", file_format),)
                                    if file_format != "png"
                                    else ()
                                ),
                                *(
                                    (
                                        ReplacementPredicate.input_connected(
                                            "caption_file_extension"
                                        ),
                                    )
                                    if extension == "wired"
                                    else (
                                        ReplacementPredicate.any_of(
                                            ReplacementPredicate.value_equals(
                                                "caption_file_extension", extension
                                            ),
                                            ReplacementPredicate.value_equals(
                                                "caption_file_extension", f".{extension}"
                                            ),
                                        ),
                                    )
                                    if extension != "other"
                                    else ()
                                ),
                                *((quality_guard,) if quality_guard is not None else ()),
                                *(
                                    (
                                        ReplacementPredicate.any_of(
                                            ReplacementPredicate.input_connected("caption"),
                                            ReplacementPredicate.value_present("caption"),
                                        ),
                                    )
                                    if caption_present
                                    else ()
                                ),
                            )
                            if (file_format, extension, caption_present) != ("png", "other", False)
                            else None,
                            slot_variants={
                                "format": "jpeg"
                                if file_format == "jpeg (no metadata)"
                                else file_format
                            },
                            nodes={
                                **(
                                    {
                                        "quality": ReplacementNode(
                                            "dinkster.utilities.primitive_int"
                                        ),
                                        "math": ReplacementNode(
                                            "dinkster.utilities.math_expression"
                                        ),
                                    }
                                    if runtime_quality
                                    else {}
                                ),
                                **(
                                    {"caption": ReplacementNode("dinkster.utilities.create_list")}
                                    if caption_present
                                    else {}
                                ),
                            },
                            inputs={
                                "images": MappingSource.copy("images"),
                                "filename_prefix": MappingSource.copy("filename_prefix"),
                                "file_type": MappingSource.constant(
                                    "caption" if extension == "caption" else "txt"
                                ),
                                **(
                                    {"workflow": MappingSource.constant(False)}
                                    if file_format == "jpeg (no metadata)"
                                    else {}
                                ),
                                **(
                                    {
                                        "quality:value": MappingSource.copy("quality"),
                                        "math:expression": MappingSource.constant(
                                            "100 - max(1, ((100 - a) * 63 + 50) // 100)"
                                        ),
                                    }
                                    if runtime_quality
                                    else {
                                        "format.quality": quality_mapping
                                        or MappingSource.copy("quality")
                                    }
                                    if file_format != "png"
                                    else {}
                                ),
                            },
                            input_families={
                                **(
                                    {
                                        "math:values": InputFamilyMapping.from_members(
                                            InputFamilyMember.build("a", inputs={})
                                        )
                                    }
                                    if runtime_quality
                                    else {}
                                ),
                                **(
                                    {
                                        "caption:inputs": InputFamilyMapping.from_members(
                                            InputFamilyMember.build(
                                                "input0",
                                                inputs={"input": MappingSource.copy("caption")},
                                            )
                                        )
                                    }
                                    if caption_present
                                    else {}
                                ),
                            },
                            links=(
                                *(
                                    (
                                        ReplacementLink("quality:INT", "math:values.a"),
                                        ReplacementLink("math:INT", "format.quality"),
                                    )
                                    if runtime_quality
                                    else ()
                                ),
                                *(
                                    (ReplacementLink("caption:list", "captions"),)
                                    if caption_present
                                    else ()
                                ),
                            ),
                            warning="The output folder is not preserved.",
                            notices=(
                                ReplacementNotice(
                                    ReplacementPredicate.output_connected("filename"),
                                    "The file name output is not kept.",
                                ),
                                *(
                                    (
                                        ReplacementNotice(
                                            ReplacementPredicate.always(),
                                            "The caption file extension is not preserved;"
                                            " captions are saved as .txt.",
                                        ),
                                    )
                                    if caption_present and extension in ("wired", "other")
                                    else ()
                                ),
                            ),
                        )
                        for file_format in ("avif", "jpeg (no metadata)", "webp", "png")
                        for quality_guard, quality_mapping in (
                            _avif_quality_cases() if file_format == "avif" else ((None, None),)
                        )
                        for runtime_quality in (file_format == "avif" and quality_mapping is None,)
                        for extension in ("wired", "caption", "txt", "other")
                        for caption_present in (True, False)
                    ),
                ),
                ReplacementRule(
                    from_type="SaveImageWithAlpha",
                    source_body=(
                        Input("images", _IMAGE),
                        Input("mask", _MASK),
                        Input("filename_prefix", _STRING, default="ComfyUI"),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.save_image",
                            nodes={
                                "alpha": ReplacementNode.build(
                                    "dinkster.image.join_image_with_alpha"
                                ),
                            },
                            inputs={
                                "alpha:image": MappingSource.copy("images"),
                                "alpha:alpha": MappingSource.copy("mask"),
                                "alpha:if_sizes_differ.method": MappingSource.constant(
                                    "lanczos (full precision)"
                                ),
                                "alpha:if_sizes_differ.antialias": MappingSource.constant(False),
                                "alpha:if_sizes_differ.fit": MappingSource.constant("stretch"),
                                "alpha:if_counts_differ": MappingSource.constant(
                                    "stop at the shorter"
                                ),
                                "filename_prefix": MappingSource.copy("filename_prefix"),
                            },
                            slot_variants={
                                "format": "png",
                                "alpha:if_sizes_differ": "resize to the first",
                            },
                            links=(ReplacementLink("alpha:IMAGE", "images"),),
                        ),
                    ),
                ),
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
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected(
                                            "format.save_mode.loop_count"
                                        )
                                    ),
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_controlled(
                                            "format.save_mode.loop_count"
                                        )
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
                                inputs={
                                    "video": MappingSource.copy("images"),
                                    **(
                                        {"video.fps": MappingSource.copy("format.save_mode.fps")}
                                        if wired
                                        else {}
                                    ),
                                    "filename_prefix": MappingSource.copy("filename_prefix"),
                                    "format.loop": MappingSource.constant(loop),
                                    **(
                                        {
                                            "format.plays": MappingSource.copy(
                                                "format.save_mode.loop_count"
                                            )
                                        }
                                        if loop == "set number"
                                        else {}
                                    ),
                                    **_avif_import("format"),
                                },
                                slot_variants={"video": "images", "format": "avif"},
                                outputs={"result": "images"},
                            )
                            # Save Video's fps row exists only while images are wired.
                            for wired in (True, False)
                            for count, loop in ((0, "forever"), (1, "once"), (None, "set number"))
                        ),
                        *(
                            ReplacementCase.build(
                                "dinkster.image.save_image",
                                when=ReplacementPredicate.all_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.all_of(
                                            ReplacementPredicate.value_equals("format", "avif"),
                                            ReplacementPredicate.value_equals(
                                                "format.save_mode", "animated"
                                            ),
                                        )
                                    ),
                                    *(
                                        (ReplacementPredicate.value_equals("format", key),)
                                        if key != "png"
                                        else ()
                                    ),
                                ),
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
        settings_text: bool = False,
        prompt: str | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        sampler: str | None = None,
        scheduler: str | None = None,
        model: object = None,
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
            with _save_frames(source, png=format.key == "png") as (shape, frames):
                prefix = filename_prefix
                if file_names is not None:
                    name = file_names[index].replace("\\", "/").rsplit("/", 1)[-1]
                    if not name or name in {".", ".."}:
                        raise ValueError("file names must contain a filename")
                    prefix = str(PurePosixPath(filename_prefix).parent / PurePosixPath(name).stem)
                target = writer.output_target(
                    prefix,
                    mount=mount,
                    image_width=int(shape[2]),
                    image_height=int(shape[1]),
                )
                text = (
                    automatic1111_text(
                        int(shape[2]),
                        int(shape[1]),
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        seed=seed,
                        steps=steps,
                        cfg=cfg,
                        sampler=sampler,
                        scheduler=scheduler,
                        model=model,
                    )
                    if settings_text and format.key in {"png", "jpeg", "webp"}
                    else None
                )
                for frame in frames:
                    with media_output(ENCODED_MEDIA_LIMIT_BYTES) as stream:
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
                            stream.write(
                                encoders.inject_png_metadata(
                                    encoded,
                                    metadata if text is None else {**metadata, "parameters": text},
                                )
                            )
                            del encoded
                        elif format.key == "avif" and bit_depth == "10-bit":
                            encoders.write_avif(
                                stream,
                                frame.unsqueeze(0),
                                "10-bit YUV420",
                                color_space,
                                avif_crf(cast(int, format.get("quality", 80))),
                                metadata=metadata,
                            )
                        else:
                            pixels = (
                                frame.detach()
                                .clamp(0, 1)
                                .mul_(255)
                                .round_()
                                .to(torch.uint8)
                                .cpu()
                                .numpy()
                            )
                            image = pil.fromarray(
                                pixels[..., 0] if pixels.shape[-1] == 1 else pixels
                            )
                            options: dict[str, Any] = {}
                            if format.key == "png":
                                info = importlib.import_module("PIL.PngImagePlugin").PngInfo()
                                for key, value in metadata.items():
                                    info.add_text(key, value)
                                if text is not None:
                                    # Pillow writes iTXt when the text is not Latin-1.
                                    info.add_text("parameters", text)
                                options.update(
                                    compress_level=format.get("compression", 4), pnginfo=info
                                )
                            elif format.key in {"jpeg", "webp", "avif"}:
                                options["quality"] = format.get("quality", 80)
                                if format.key == "webp":
                                    options["lossless"] = format.get("lossless", False)
                                if text is not None:
                                    # UserComment in the Exif IFD as Automatic1111 writes it
                                    # through piexif, so the metadata moves to where ComfyUI
                                    # writes it for webp: prompt in 0x0110, workflow first
                                    # from 0x010F down.
                                    exif = image.getexif()
                                    exif.get_ifd(0x8769)[0x9286] = b"UNICODE\x00" + text.encode(
                                        "utf-16-be"
                                    )
                                    tag = 0x010F
                                    for key in sorted(metadata, key=lambda key: key != "workflow"):
                                        if key == "prompt":
                                            exif[0x0110] = f"prompt:{metadata[key]}"
                                        else:
                                            exif[tag] = f"{key}:{metadata[key]}"
                                            tag -= 1
                                    options["exif"] = exif
                                elif metadata:
                                    exif = image.getexif()
                                    exif[0x9286] = json.dumps(metadata).encode("utf-8")
                                    options["exif"] = exif
                                if format.key == "jpeg":
                                    image = image.convert("RGB")
                            image.save(stream, format=format.key.upper(), **options)
                            image.close()
                            del pixels
                        del frame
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
