"""ComfyUI image and latent rebatching nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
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
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.sampling_seed import merge_sampling_noise_seed

_IMAGES = TypeExpr.list_of(_IMAGE)


_LATENTS = TypeExpr.list_of(_LATENT)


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

    @classmethod
    def execute(cls, *, latents: Any, batch_size: int) -> Mapping[str, object]:
        size = batch_size
        torch = importlib.import_module("torch")
        latents = [materialize_latent(latent) for latent in latents]
        output_list: list[dict[str, Any]] = []
        current: tuple[Any, ...] = (None, None, None)
        processed = 0
        for index in range(len(latents)):
            next_batch = cls._batch(latents, index, processed)
            processed += len(next_batch[2])
            if current[0] is None:
                current = next_batch
            elif (
                next_batch[0].shape[-1] != current[0].shape[-1]
                or next_batch[0].shape[-2] != current[0].shape[-2]
            ):
                samples, _ = cls._slices(current[0], 1, size)
                masks, _ = cls._slices(current[1], 1, size)
                indices, _ = cls._slices(current[2], 1, size)
                output_list.append(
                    {"samples": samples[0], "noise_mask": masks[0], "batch_index": indices[0]}
                )
                current = next_batch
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
                output_list.extend(
                    {
                        "samples": sample_slices[item],
                        "noise_mask": mask_slices[item],
                        "batch_index": index_slices[item],
                    }
                    for item in range(count)
                )
                current = (sample_remainder, mask_remainder, index_remainder)
        if current[0] is not None:
            samples, _ = cls._slices(current[0], 1, size)
            masks, _ = cls._slices(current[1], 1, size)
            indices, _ = cls._slices(current[2], 1, size)
            output_list.append(
                {"samples": samples[0], "noise_mask": masks[0], "batch_index": indices[0]}
            )
        for latent in output_list:
            if latent["noise_mask"].mean() == 1.0:
                del latent["noise_mask"]
            merge_sampling_noise_seed(latent, latents)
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
