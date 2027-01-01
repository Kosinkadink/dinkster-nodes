"""Layer value migration to the shared image document."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import ImageDocument, from_comfy_layers, materialize_latent

from .compositor_types import LayerStack, source_layer_fingerprint
from .types import Region as Region


def migrate_layers(obj: object) -> ImageDocument:
    if isinstance(obj, ImageDocument):
        return obj
    if isinstance(obj, Mapping):
        return from_comfy_layers(materialize_latent(cast(Mapping[str, Any], obj)))
    elif isinstance(obj, LayerStack):
        sources = obj.expanded()
        width = obj.canvas_width or max(
            1, math.ceil(max(source.x + source.width for source in sources))
        )
        height = obj.canvas_height or max(
            1, math.ceil(max(source.y + source.height for source in sources))
        )
        layers: list[dict[str, Any]] = [
            dict(
                image=s.image,
                mask=s.mask,
                name=s.name,
                x=s.x,
                y=s.y,
                w=s.width,
                h=s.height,
                rotation=s.rotation,
                opacity=s.opacity,
                blend_mode=s.blend_mode,
                visible=s.visible,
                flip_h=s.flip_horizontal,
                flip_v=s.flip_vertical,
            )
            for s in sources
        ]
    else:
        raise TypeError("LAYERS expects an ImageDocument or legacy layer document")
    migrated = from_comfy_layers({"version": 1, "canvas": (width, height), "layers": layers})
    record = migrated.to_record()
    record["canvas"]["compositing"] = "premultiplied-alpha"
    record["extensions"]["legacyLayerInputs"] = [source_layer_fingerprint(s) for s in sources]
    return ImageDocument.from_record(record, migrated.bind)
