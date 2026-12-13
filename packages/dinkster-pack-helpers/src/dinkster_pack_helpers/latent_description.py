"""JSON-safe descriptions shared by latent producers and file boundaries."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal, NotRequired, TypedDict

from dinkster_api.v1 import Formula, Rule

PICTURE_ONLY_ERROR = "Latent Operation Sharpen takes picture latents only."


def latent_kind_facts(source: str) -> dict[str, Formula]:
    return {
        fact: Formula(f'declared({source}, "{fact}")')
        for fact in ("latent_kind", "latent_container", "video_latent_kind", "audio_latent_kind")
    }


def latent_operation_facts(*sources: str) -> dict[str, Formula]:
    facts: dict[str, Formula] = {}
    for fact in ("latent_kind_requirement", "latent_kind_error"):
        expression = f'declared({sources[-1]}, "{fact}")'
        for source in reversed(sources[:-1]):
            requirement = f'declared({source}, "latent_kind_requirement")'
            expression = (
                f'declared({source}, "{fact}") if known({requirement}) '
                f'and {requirement} == "picture" else ({expression})'
            )
        facts[fact] = Formula(expression)
    return facts


def latent_operation_rule(samples: str, operation: str) -> Rule:
    return Rule(
        Formula(
            f'declared({operation}, "latent_kind_requirement") != "picture" '
            f'or declared({samples}, "latent_kind") != "video"'
        ),
        Formula(
            f'declared({operation}, "latent_kind_error")',
            fallback="This operation takes picture latents only.",
        ),
    )


class TemporalPacking(TypedDict):
    """Cell sizes in picture frames or waveform samples: first/stride or explicit sizes."""

    axis: int
    first: NotRequired[int]
    stride: NotRequired[int]
    sizes: NotRequired[list[int]]


class LatentDescription(TypedDict):
    kind: Literal["picture", "video", "audio", "volume", "layers"]
    temporal: NotRequired[TemporalPacking]
    frame_rate: NotRequired[float]
    sample_rate: NotRequired[int]


_METADATA_FIELDS = (
    "description",
    "stream_metadata",
    "type",
    "downscale_ratio_spacial",
    "downscale_ratio_temporal",
    "picture_frames",
    "frame_count_latent",
    "sample_rate",
    "batch_index",
)


def latent_metadata(latent: Mapping[str, Any]) -> dict[str, Any]:
    return {key: latent[key] for key in _METADATA_FIELDS if key in latent}


def select_temporal_description(
    latent: Mapping[str, Any],
    result: dict[str, Any],
    axis: int,
    indices: Iterable[int] | slice,
) -> None:
    description = latent.get("description", {})
    temporal = description.get("temporal")
    if description.get("kind") != "video" or temporal is None or temporal["axis"] != axis:
        return
    count = latent["samples"].shape[axis]
    sizes: list[int] = (
        temporal["sizes"]
        if "sizes" in temporal
        else [temporal["first"]] + [temporal["stride"]] * (count - 1)
        if count
        else []
    )
    selected = sizes[indices] if isinstance(indices, slice) else [sizes[index] for index in indices]
    result["description"] = {
        **description,
        "temporal": {"axis": axis, "sizes": selected},
    }
    if "picture_frames" in result:
        result["picture_frames"] = sum(selected)
    if "frame_count_latent" in result:
        result["frame_count_latent"] = len(selected)


def validate_latent_operation(latent: Mapping[str, Any], operation: Any) -> None:
    """Honor an operation's picture-only refusal without guessing unknown kinds."""
    message = getattr(operation, "picture_only_error", None)
    if message is None:
        return
    descriptions = [
        latent.get("description", {}),
        *(
            metadata.get("description", {})
            for metadata in latent.get("stream_metadata", {}).values()
        ),
    ]
    if any(description.get("kind") == "video" for description in descriptions):
        raise ValueError(message)
