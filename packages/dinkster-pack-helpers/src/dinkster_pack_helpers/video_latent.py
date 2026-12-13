"""Video latent schema and tensor creation helpers shared by node packs."""

from __future__ import annotations

import importlib

from dinkster_api.v1 import (
    CORE_INT,
    LATENT_TYPE,
    Formula,
    Input,
    NodeSchema,
    Note,
    NumberWidget,
    Output,
    TypeExpr,
)

from .latent_description import LatentDescription

__all__ = ["video_latent_schema", "empty_video_latent", "video_length_note"]

_LATENT = TypeExpr.concrete(LATENT_TYPE)


def video_length_note(temporal_ratio: int) -> Note:
    frames = f"((length - 1) // {temporal_ratio}) * {temporal_ratio} + 1"
    return Note(
        "made_frames",
        Formula(f"'Makes ' + str({frames}) + ' frames, not ' + str(length) + '.'"),
        visible=Formula(f"known(length) and length != ({frames})"),
        tooltip=(
            f"This model makes videos of 1, {1 + temporal_ratio}, "
            f"{1 + 2 * temporal_ratio} frames and so on."
        ),
        role="result",
    )


def _integer(name: str, default: int, minimum: int, maximum: int, step: int | None = None) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_INT),
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def _schema(
    node_type: str,
    display_name: str,
    category: str,
    *,
    width: int,
    height: int,
    length: int,
    maximum: int = 16384,
    temporal_maximum: int | None = None,
    batch_maximum: int = 4096,
    spatial_minimum: int = 16,
    spatial_step: int = 16,
    temporal_step: int = 1,
    temporal_ratio: int = 4,
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        body=(
            _integer("width", width, spatial_minimum, maximum, spatial_step),
            _integer("height", height, spatial_minimum, maximum, spatial_step),
            _integer("length", length, 1, temporal_maximum or maximum, temporal_step),
            video_length_note(temporal_ratio),
            _integer("batch_size", 1, 1, batch_maximum),
            Output("LATENT", _LATENT, declared_facts={"latent_kind": Formula('"video"')}),
        ),
    )


def _empty_video_latent(
    batch_size: int,
    channels: int,
    length: int,
    temporal_ratio: int,
    height: int,
    width: int,
    spatial_ratio: int,
    downscale_ratio_spacial: int | None = None,
    *,
    reference_cells: int = 0,
) -> dict[str, object]:
    torch = importlib.import_module("torch")
    management = importlib.import_module("dinkster_inference.model_management")
    cells = ((length - 1) // temporal_ratio) + 1
    latent: dict[str, object] = {
        "samples": torch.zeros(
            [
                batch_size,
                channels,
                cells + reference_cells,
                height // spatial_ratio,
                width // spatial_ratio,
            ],
            device=management.intermediate_device(),
        )
    }
    latent["downscale_ratio_spacial"] = (
        spatial_ratio if downscale_ratio_spacial is None else downscale_ratio_spacial
    )
    description: LatentDescription = {
        "kind": "video",
        "temporal": {"axis": 2, "first": 1, "stride": temporal_ratio},
    }
    if reference_cells:
        description["temporal"] = {
            "axis": 2,
            "sizes": [0] * reference_cells + [1] + [temporal_ratio] * (cells - 1),
        }
    latent["description"] = description
    latent["picture_frames"] = 1 + (cells - 1) * temporal_ratio
    latent["frame_count_latent"] = cells + reference_cells
    return latent


video_latent_schema = _schema
empty_video_latent = _empty_video_latent
