"""Save text content to a mounted output target."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import replace

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_STRING,
    MOUNT_TYPE,
    AssetError,
    AssetWriter,
    ComboWidget,
    Editor,
    Input,
    MappingSource,
    MountSnapshotWriter,
    MountWidget,
    Node,
    NodeSchema,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    SaveTargetWidget,
    StringWidget,
    TypeExpr,
    ValueTransform,
    attach_saved_artifact,
    with_identity_replacement,
)

_FORMATS = ("txt", "csv", "md", "json")


def _writer() -> AssetWriter:
    snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
    if not snapshot:
        raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
    return AssetWriter(MountSnapshotWriter(snapshot))


def _render(text: str, format: str) -> bytes:
    if format not in _FORMATS:
        raise ValueError(f"Unsupported text format: {format!r}")
    if format == "json":
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return text.encode("utf-8")


class SaveText(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.text.save_text",
            display_name="Save Text",
            category="text",
            description="Save text content to a file in the output directory.",
            search_terms=("save text", "write text", "export text"),
            body=(
                Input(
                    "text",
                    TypeExpr.concrete(CORE_STRING),
                    pin_first=True,
                    widget=StringWidget(multiline=False),
                ),
                Input(
                    "filename_prefix",
                    TypeExpr.concrete(CORE_STRING),
                    default="ComfyUI",
                    widget=StringWidget(multiline=False),
                ),
                Input(
                    "format",
                    TypeExpr.concrete(CORE_COMBO),
                    default="txt",
                    widget=ComboWidget(options=_FORMATS),
                ),
                Input(
                    "mount",
                    TypeExpr.concrete(MOUNT_TYPE),
                    required=False,
                    default=None,
                    widget=MountWidget(),
                ),
                Editor(
                    "target",
                    SaveTargetWidget(writes={"mount": "mount", "name": "filename_prefix"}),
                ),
                Output("text", TypeExpr.concrete(CORE_STRING)),
            ),
            idempotent=False,
            output_node=True,
        )
        schema = with_identity_replacement(schema, "SaveText")
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "SaveStringKJ",
                    source_body=(
                        Input("string", TypeExpr.concrete(CORE_STRING), pin_first=True),
                        Input("filename_prefix", TypeExpr.concrete(CORE_STRING), default="text"),
                        Input("output_folder", TypeExpr.concrete(CORE_STRING), default="output"),
                        Input(
                            "file_extension",
                            TypeExpr.concrete(CORE_STRING),
                            default=".txt",
                            required=False,
                        ),
                        Output("filename", TypeExpr.concrete(CORE_STRING)),
                    ),
                    migration=ReplacementMigration(
                        ("string", "filename_prefix", "output_folder", "file_extension")
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                *(
                                    (ReplacementPredicate.input_connected("file_extension"),)
                                    if mode == "wired"
                                    else (
                                        ReplacementPredicate.value_equals(
                                            "file_extension", ".json"
                                        ),
                                    )
                                    if mode == "json"
                                    else ()
                                ),
                                *(
                                    (ReplacementPredicate.output_connected("filename"),)
                                    if filename_connected
                                    else ()
                                ),
                            )
                            if mode != "saved" or filename_connected
                            else None,
                            inputs={
                                "text": MappingSource.copy("string"),
                                "filename_prefix": MappingSource.copy("filename_prefix"),
                                "format": MappingSource.constant("txt")
                                if mode == "wired"
                                else MappingSource.from_value(
                                    "file_extension",
                                    ValueTransform.enum_rename(
                                        {f".{kind}": kind for kind in _FORMATS}
                                    ),
                                ),
                            },
                            warning=(
                                "The output folder is not preserved."
                                + (
                                    " The file name output is not kept."
                                    if filename_connected
                                    else ""
                                )
                                + (
                                    " A wired extension is dropped and the file is saved as txt."
                                    if mode == "wired"
                                    else " Valid JSON is saved pretty-printed."
                                    if mode == "json"
                                    else ""
                                )
                            ),
                        )
                        for mode in ("wired", "json", "saved")
                        for filename_connected in (True, False)
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        text: str,
        filename_prefix: str = "ComfyUI",
        format: str = "txt",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        data = _render(text, format)
        writer = _writer()
        ref = writer.save_bytes(
            writer.output_target(filename_prefix, mount=mount, image_width=1, image_height=1),
            data,
            suffix=f".{format}",
            media_type="application/json" if format == "json" else "text/plain",
        )
        attach_saved_artifact(ref.to_wire())
        return cls.outputs(text=text)


__all__ = ["SaveText"]
