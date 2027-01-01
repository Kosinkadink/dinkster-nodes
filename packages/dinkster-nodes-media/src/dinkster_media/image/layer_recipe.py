"""Compositor delta replay against the input image document."""

from __future__ import annotations

from typing import Any

from dinkster_api.v1 import (
    ImageDocument,
    apply_commands,
    coerce_delta,
    digest_bytes,
    publish_image_document,
)


def prepare_compositor(source: object, obj: object) -> tuple[ImageDocument, str, bool]:
    from .layer_document import migrate_layers

    input_document = migrate_layers(source)
    publish_image_document(input_document.data)
    document, stale = replay_compositor(input_document, obj)
    return document, digest_bytes(input_document.data), stale


def replay_compositor(document: ImageDocument, obj: object) -> tuple[ImageDocument, bool]:
    if obj is None:
        return document, False
    delta = coerce_delta(obj)
    if delta.get("version") == 2:
        if delta["documentDigest"] not in (None, digest_bytes(document.data)):
            return document, True
        return apply_commands(document, delta["commands"]), False
    if "w" in delta.get("canvas", {}):
        record = document.to_record()
        ids = record["rootLayerIds"]
        expected = record.get("extensions", {}).get("comfy", {}).get("inputs")
        if delta.get("inputs") != expected or len(delta.get("layers", [])) != len(ids):
            return document, True
        commands: list[dict[str, Any]] = []
        for identifier, edit in zip(ids, delta["layers"], strict=True):
            base = record["layers"][identifier]["transform"]["components"]
            transform = edit.get("transform", {})
            components = {
                **base,
                **{key: transform.get(key, base[key]) for key in ("x", "y", "rotation")},
                "width": transform.get("w", base["width"]),
                "height": transform.get("h", base["height"]),
                "flipHorizontal": edit.get("flipH", False),
                "flipVertical": edit.get("flipV", False),
            }
            commands.extend(
                [
                    *_placement_commands(record, identifier, components),
                    {
                        "op": "layer",
                        "id": identifier,
                        "changes": {
                            "visible": edit.get("visible", True),
                            "opacity": round(edit.get("opacity", 1) * 65535),
                            "blendMode": edit.get("blend", "normal").replace("-", "_"),
                            "name": edit.get("name", record["layers"][identifier]["name"]),
                        },
                    },
                ]
            )
        order = delta.get("order", list(range(len(ids))))
        if sorted(order) != list(range(len(ids))):
            order = list(range(len(ids)))
        commands.append({"op": "reorder", "ids": [ids[index] for index in order]})
        record["canvas"].update(width=delta["canvas"]["w"], height=delta["canvas"]["h"])
        background = delta.get("background", {})
        record["canvas"]["background"] = _background(
            background.get("color", "#000000"),
            background.get("opacity", 1) if background.get("visible", False) else 0,
        )
        return apply_commands(ImageDocument.from_record(record, document.bind), commands), False
    raise ValueError("compositor delta must be version 2 or a ComfyUI layer edit")


def _placement_commands(
    record: dict[str, Any], identifier: str, components: dict[str, Any]
) -> list[dict[str, Any]]:
    # Legacy source masks share the source layer's placement.
    return [
        {"op": "transform", "id": identifier, "components": components},
        *(
            {"op": "transform", "kind": "mask", "id": mask_id, "components": components}
            for mask_id in record["layers"][identifier]["maskIds"]
        ),
    ]


def _background(color: str, opacity: float) -> list[int]:
    return [int(color[index : index + 2], 16) * 257 for index in (1, 3, 5)] + [
        round(opacity * 65535)
    ]
