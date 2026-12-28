from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    CLIP_VISION_OUTPUT_TYPE,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_clip_vision_output,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import POINTS as _POINTS
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.video_latent import empty_video_latent

from .wan_move_tracks import points_tensors


def _positions(
    tracks: Any, visibility: Any, ratios: list[int], height: int, width: int, generator: Any
) -> Any:
    torch = importlib.import_module("torch")
    frames, count, _ = tracks.shape
    time, down_height, down_width = ratios
    positions = -torch.ones(count, (frames - 1) // time + 1, 2, dtype=torch.long)
    indices = torch.randperm(count, generator=generator)
    tracks, visibility = tracks[:, indices], visibility[:, indices]
    for frame in range(0, frames, time):
        current, visible = tracks[frame], visibility[frame]
        for track in range(count):
            if (
                not visible[track]
                or current[track][0] < 0
                or current[track][1] < 0
                or current[track][0] >= width
                or current[track][1] >= height
            ):
                continue
            x, y = current[track]
            positions[track, frame // time] = torch.stack((y // down_height, x // down_width))
    return positions


def _replace(feature: Any, positions: Any, strength: float, generator: Any) -> Any:
    torch = importlib.import_module("torch")
    batch, _, _, _, _ = feature.shape
    assert batch == positions.shape[0], "Batch size mismatch."
    positions = positions[:, torch.randperm(positions.shape[1], generator=generator)]
    current = positions[:, :, 1:]
    indices = ((current[..., 0] >= 0) & (current[..., 1] >= 0)).nonzero(as_tuple=False)
    if indices.shape[0] == 0:
        return feature
    batch_index, track_index, relative_time = indices[:, 0], indices[:, 1], indices[:, 2]
    target_time = relative_time + 1
    target_height = current[batch_index, track_index, relative_time, 0].long()
    target_width = current[batch_index, track_index, relative_time, 1].long()
    source_height = positions[batch_index, track_index, 0, 0].long()
    source_width = positions[batch_index, track_index, 0, 1].long()
    source = feature[batch_index, :, 0, source_height, source_width]
    destination = feature[batch_index, :, target_time, target_height, target_width]
    feature[batch_index, :, target_time, target_height, target_width] = (
        destination + (source - destination) * strength
    )
    return feature


class WanMoveTrackToVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.wan_move_track_to_video",
            category="model/conditioning/wan/move",
            body=(
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input("vae", _VAE),
                Input("tracks", _POINTS, required=False, label="points"),
                Input(
                    "strength",
                    _FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=100.0, step=0.01),
                ),
                Input("width", _INT, default=832, widget=NumberWidget(min=16, max=16384, step=16)),
                Input("height", _INT, default=480, widget=NumberWidget(min=16, max=16384, step=16)),
                Input("length", _INT, default=81, widget=NumberWidget(min=1, max=16384, step=4)),
                Input("batch_size", _INT, default=1, widget=NumberWidget(min=1, max=4096)),
                Input("start_image", _IMAGE),
                Input(
                    "clip_vision_output", TypeExpr.concrete(CLIP_VISION_OUTPUT_TYPE), required=False
                ),
                Output("positive", _CONDITIONING),
                Output("negative", _CONDITIONING),
                Output("latent", _LATENT),
            ),
            occupies=("gpu",),
            display_name="WanMove Track to Video",
        )
        return with_identity_replacement(schema, "WanMoveTrackToVideo")

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        vae: Any,
        width: int,
        height: int,
        length: int,
        batch_size: int,
        strength: float,
        tracks: object | None = None,
        start_image: object | None = None,
        clip_vision_output: object | None = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        latent = empty_video_latent(batch_size, 16, length, 4, height, width, 8)
        if start_image is not None:
            utils = importlib.import_module("dinkster_inference.utils")
            image = utils.common_upscale(
                materialize_image(start_image)[:length].movedim(-1, 1),
                width,
                height,
                "bilinear",
                "center",
            ).movedim(1, -1)
            full = (
                torch.ones(
                    (length, height, width, image.shape[-1]), device=image.device, dtype=image.dtype
                )
                * 0.5
            )
            full[: image.shape[0]] = image
            encoded = vae.encode(full[:, :, :, :3])
            mask = torch.ones(
                (1, 1, latent["frame_count_latent"], encoded.shape[-2], encoded.shape[-1]),
                device=image.device,
                dtype=image.dtype,
            )
            mask[:, :, : ((image.shape[0] - 1) // 4) + 1] = 0.0
            positioned = encoded
            if tracks is not None and strength > 0.0:
                path, visible = points_tensors(
                    tracks, width=width, height=height, length=length, torch=torch
                )
                # The node has no seed: the track order is shuffled the same way on every run.
                generator = torch.Generator().manual_seed(0)
                position = _positions(path, visible, [4, 8, 8], height, width, generator)
                position = utils.resize_to_batch_size(position.unsqueeze(0), batch_size)
                positioned = _replace(encoded, position, strength, generator)
            positive = conditioning_set_values(
                positive, {"concat_latent_image": positioned, "concat_mask": mask}
            )
            negative = conditioning_set_values(
                negative, {"concat_latent_image": encoded, "concat_mask": mask}
            )
        if clip_vision_output is not None:
            values = {"clip_vision_output": materialize_clip_vision_output(clip_vision_output)}
            positive, negative = (
                conditioning_set_values(positive, values),
                conditioning_set_values(negative, values),
            )
        return cls.outputs(positive=positive, negative=negative, latent=latent)
