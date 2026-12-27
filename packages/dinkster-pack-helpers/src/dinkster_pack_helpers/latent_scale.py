"""Pixel and picture-frame metadata shared by latent and video nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any


def latent_scale(
    latent: Mapping[str, Any], vae: Any = None, *, pixels: bool = False
) -> tuple[int | None, int | None]:
    samples = latent.get("samples")
    frames = samples.shape[-3] if samples is not None and samples.ndim == 5 else 1
    picture_frames = None
    spatial = (
        int(vae.spacial_compression_decode())
        if vae is not None
        else latent.get("downscale_ratio_spacial")
    )
    description = latent.get("description", {})
    temporal = description.get("temporal")
    if description.get("kind") == "video" and temporal is not None and samples is not None:
        count = samples.shape[temporal["axis"]]
        if "sizes" in temporal:
            picture_frames = sum(temporal["sizes"])
        else:
            picture_frames = temporal["first"] + (count - 1) * temporal["stride"] if count else 0
    elif description.get("kind") == "picture":
        picture_frames = 1
    elif vae is not None:
        picture_frames = (
            int(vae.upscale_ratio[0](frames)) if samples is not None and samples.ndim == 5 else 1
        )
    else:
        if samples is not None and samples.ndim == 4:
            picture_frames = 1
        elif latent.get("frame_count_latent") == frames:
            picture_frames = latent.get("picture_frames")
    if pixels and spatial is None:
        raise ValueError("Connect a VAE to use pixel dimensions; this latent has no pixel scale.")
    return spatial, picture_frames


def encoded_latent(samples: Any, vae: Any) -> dict[str, Any]:
    spatial, picture_frames = latent_scale({"samples": samples}, vae)
    result = {"samples": samples, "downscale_ratio_spacial": spatial}
    if samples.ndim == 5:
        result["picture_frames"] = picture_frames
        result["frame_count_latent"] = samples.shape[-3]
    if getattr(vae, "latent_dim", None) == 3:
        if vae.not_video:
            result["description"] = {"kind": "picture"}
        else:
            shape = list(samples.shape)
            count = shape[2]
            # A single cell still needs a stride for subsequent latent edits.
            shape[2] = max(2, count)
            frame_spans = getattr(vae, "video_frame_spans", None)
            if frame_spans is not None:
                sizes = frame_spans(shape)
            elif isinstance(
                vae.first_stage_model,
                importlib.import_module("dinkster_inference.ldm.minimax.vae").MiniMaxH3VideoVAE,
            ):
                model = importlib.import_module("dinkster_inference.ldm.minimax.model")
                # Older encoder-only VAEs have neither spans nor a decoder.
                spans = model.FRAME_PER_TOKEN
                sizes = [int(spans[index % len(spans)]) for index in range(shape[2])]
            else:
                output_shape = getattr(vae.first_stage_model, "decode_output_shape", None)
                ends = [0]
                for cells in range(1, shape[2] + 1):
                    shape[2] = cells
                    ends.append(
                        int(output_shape(shape)[2])
                        if output_shape is not None
                        else int(vae.upscale_ratio[0](cells))
                    )
                sizes = [end - start for start, end in zip(ends, ends[1:], strict=False)]
            temporal: dict[str, Any] = {"axis": 2}
            if len(set(sizes[1:])) == 1:
                temporal.update(first=sizes[0], stride=sizes[1])
            else:
                temporal["sizes"] = sizes[:count]
            result["description"] = {"kind": "video", "temporal": temporal}
            result["picture_frames"] = sum(sizes[:count])
    return result
