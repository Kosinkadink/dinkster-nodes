"""ComfyUI image and latent rebatching nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Record,
    TypeExpr,
    materialize_image,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    match_batch_counts,
    match_image_channels,
    resize_spatial,
)
from dinkster_pack_helpers.latent_description import latent_metadata

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)


_LATENT = TypeExpr.concrete(LATENT_TYPE)


_IMAGES = TypeExpr.list_of(_IMAGE)


_LATENTS = TypeExpr.list_of(_LATENT)


_INT = TypeExpr.concrete(CORE_INT)


def _batch_size() -> Input:
    return Input("batch_size", _INT, default=1, widget=NumberWidget(min=1, max=4096))


class RebatchLatents(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.rebatch_latents",
                display_name="Rebatch Latents",
                category="model/latent/batch",
                body=(
                    Input("latents", _LATENTS),
                    _batch_size(),
                    Output("LATENT", _LATENTS),
                ),
            ),
            "RebatchLatents",
        )

    @staticmethod
    def _batch(
        latents: list[dict[str, Any]], index: int, offset: int
    ) -> tuple[Any, Any, list[int]]:
        samples = latents[index]["samples"]
        shape = samples.shape
        torch = importlib.import_module("torch")
        mask = (
            latents[index]["noise_mask"]
            if "noise_mask" in latents[index]
            else torch.ones((shape[0], 1, *shape[2:]), device=samples.device)
        )
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if samples.ndim == 5 and mask.ndim == 4:
            mask = mask.unsqueeze(2).expand(-1, -1, shape[2], -1, -1)
        mask = resize_spatial(
            mask,
            (shape[-2], shape[-1]),
            Record(
                "resize to the first", {"method": "bilinear", "fit": "stretch", "antialias": False}
            ),
            mask=True,
        )
        mask = match_batch_counts([mask], count=shape[0])[0]
        batch_indices = latents[index].get(
            "batch_index", [value + offset for value in range(shape[0])]
        )
        return samples, mask, batch_indices

    @staticmethod
    def _slices(indexable: Any, count: int, batch_size: int) -> tuple[list[Any], Any | None]:
        slices = [
            indexable[index * batch_size : (index + 1) * batch_size] for index in range(count)
        ]
        return slices, indexable[count * batch_size :] if count * batch_size < len(
            indexable
        ) else None

    @staticmethod
    def _metadata(latent: dict[str, Any]) -> tuple[dict[str, Any], list[int]]:
        metadata = latent_metadata(latent)
        metadata.pop("batch_index", None)
        temporal = metadata["description"].get("temporal")
        if temporal is None or temporal["axis"] != 0:
            return metadata, []
        count = latent["samples"].shape[0]
        sizes = (
            list(temporal["sizes"])
            if "sizes" in temporal
            else [temporal["first"]] + [temporal["stride"]] * (count - 1)
            if count
            else []
        )
        metadata["description"] = {**metadata["description"], "temporal": {"axis": 0}}
        metadata.pop("picture_frames", None)
        metadata.pop("frame_count_latent", None)
        return metadata, sizes

    @staticmethod
    def _output(batch: tuple[Any, ...], metadata: dict[str, Any]) -> dict[str, Any]:
        samples, mask, indices, sizes = batch
        result = {**metadata, "samples": samples, "noise_mask": mask, "batch_index": indices}
        temporal = metadata.get("description", {}).get("temporal")
        if temporal is not None and temporal["axis"] == 0:
            result["description"] = {
                **metadata["description"],
                "temporal": {"axis": 0, "sizes": sizes},
            }
        return result

    @classmethod
    def execute(cls, *, latents: Any, batch_size: int) -> Mapping[str, object]:
        size = batch_size
        torch = importlib.import_module("torch")
        latents = [materialize_latent(latent) for latent in latents]
        # One producer's description cannot establish an undescribed input's meaning.
        described = all("description" in latent for latent in latents)
        output_list: list[dict[str, Any]] = []
        current: tuple[Any, ...] = (None, None, None, None)
        metadata: dict[str, Any] = {}
        processed = 0
        for index in range(len(latents)):
            next_metadata, spans = cls._metadata(latents[index]) if described else ({}, [])
            next_batch = (*cls._batch(latents, index, processed), spans)
            processed += len(next_batch[2])
            if current[0] is None:
                current = next_batch
                metadata = next_metadata
            elif (
                next_batch[0].shape[-1] != current[0].shape[-1]
                or next_batch[0].shape[-2] != current[0].shape[-2]
                or next_metadata != metadata
            ):
                output_list.append(cls._output(current, metadata))
                current = next_batch
                metadata = next_metadata
            else:
                current = tuple(
                    torch.cat((left, right)) if torch.is_tensor(left) else left + right
                    for left, right in zip(current, next_batch, strict=True)
                )
            if current[0].shape[0] > size:
                count = current[0].shape[0] // size
                sample_slices, sample_remainder = cls._slices(current[0], count, size)
                mask_slices, mask_remainder = cls._slices(current[1], count, size)
                index_slices, index_remainder = cls._slices(current[2], count, size)
                span_slices, span_remainder = cls._slices(current[3], count, size)
                output_list.extend(
                    cls._output(
                        (
                            sample_slices[item],
                            mask_slices[item],
                            index_slices[item],
                            span_slices[item],
                        ),
                        metadata,
                    )
                    for item in range(count)
                )
                current = (
                    sample_remainder,
                    mask_remainder,
                    index_remainder,
                    span_remainder or [],
                )
        if current[0] is not None:
            output_list.append(cls._output(current, metadata))
        for latent in output_list:
            if latent["noise_mask"].mean() == 1.0:
                del latent["noise_mask"]
        return cls.outputs(LATENT=output_list)


class RebatchImages(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.rebatch_images",
                display_name="Rebatch Images",
                category="image/batch",
                body=(
                    Input("images", _IMAGES),
                    _batch_size(),
                    Output("IMAGE", _IMAGES),
                ),
            ),
            "RebatchImages",
        )

    @classmethod
    def execute(cls, *, images: Any, batch_size: int) -> Mapping[str, object]:
        size = batch_size
        torch = importlib.import_module("torch")
        frames = [
            image[index : index + 1]
            for value in images
            for image in [materialize_image(value)]
            for index in range(image.shape[0])
        ]
        return cls.outputs(
            IMAGE=[
                torch.cat(
                    match_image_channels(
                        frames[index : index + size], kind="join", node="Rebatch Images"
                    ),
                    dim=0,
                )
                for index in range(0, len(frames), size)
            ]
        )
