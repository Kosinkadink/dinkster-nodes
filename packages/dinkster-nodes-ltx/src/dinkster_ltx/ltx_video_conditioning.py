from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    BooleanWidget,
    Formula,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.latent_description import latent_kind_facts
from dinkster_pack_helpers.video_latent import empty_video_latent, video_length_note

_BOOLEAN = TypeExpr.concrete(CORE_BOOLEAN)

_CONDITIONING = TypeExpr.concrete(CONDITIONING_TYPE)

_FLOAT = TypeExpr.concrete(CORE_FLOAT)

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)

_INT = TypeExpr.concrete(CORE_INT)

_LATENT = TypeExpr.concrete(LATENT_TYPE)

_VAE = TypeExpr.concrete(VAE_TYPE)

_CATEGORY = "model/conditioning/ltxv"


def _integer(name: str, default: int, minimum: int, maximum: int, step: int | None = None) -> Input:
    return Input(
        name,
        _INT,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def video_vae_downscale_factors(vae: Any) -> Any:
    factors = getattr(vae, "downscale_index_formula", None)
    if factors is None:
        raise ValueError(
            "This node needs a video VAE, such as the LTXV VAE. "
            "The connected VAE does not encode video."
        )
    return factors


def get_noise_mask(latent: Mapping[str, Any], torch: Any) -> Any:
    noise_mask = latent.get("noise_mask")
    if noise_mask is not None:
        return noise_mask.clone()
    samples = latent["samples"]
    return torch.ones(
        (samples.shape[0], 1, samples.shape[2], 1, 1),
        dtype=torch.float32,
        device=samples.device,
    )


def latent_with_guide_samples(
    source: Mapping[str, Any], samples: Any, noise_mask: Any
) -> dict[str, Any]:
    result = {**source, "samples": samples, "noise_mask": noise_mask}
    description = source.get("description", {})
    temporal = description.get("temporal", {})
    old_count, count = source["samples"].shape[2], samples.shape[2]
    if count == old_count or description.get("kind") != "video" or temporal.get("axis") != 2:
        return result
    sizes = temporal.get("sizes")
    if sizes is None:
        if "first" not in temporal or "stride" not in temporal:
            return result
        sizes = [temporal["first"]] + [temporal["stride"]] * (old_count - 1)
    # Appended guide cells condition the clip but add no output frames.
    sizes = list(sizes[:count]) + [0] * max(0, count - old_count)
    result["description"] = {**description, "temporal": {"axis": 2, "sizes": sizes}}
    result["frame_count_latent"] = count
    result["picture_frames"] = sum(sizes)
    return result


class LTXVImgToVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_img_to_video",
            category=_CATEGORY,
            body=(
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input("vae", _VAE),
                Input("image", _IMAGE),
                _integer("width", 768, 64, 16384, 32),
                _integer("height", 512, 64, 16384, 32),
                Input(
                    "length",
                    _INT,
                    default=97,
                    widget=NumberWidget(min=9, max=16384, step=8),
                    value_note=video_length_note(8),
                ),
                _integer("batch_size", 1, 1, 4096),
                Input("strength", _FLOAT, default=1.0, widget=NumberWidget(min=0.0, max=1.0)),
                Output("positive", _CONDITIONING, label="positive"),
                Output("negative", _CONDITIONING, label="negative"),
                Output(
                    "latent",
                    _LATENT,
                    label="latent",
                    declared_facts={"latent_kind": Formula('"video"')},
                ),
            ),
        )
        return with_identity_replacement(schema, "LTXVImgToVideo")

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        image: object,
        vae: Any,
        width: int,
        height: int,
        length: int,
        batch_size: int,
        strength: float,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        pixels = materialize_image(image)
        upscale = importlib.import_module("dinkster_inference.utils").common_upscale
        pixels = upscale(pixels.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        encoded = vae.encode(pixels[:, :, :, :3])
        latent = empty_video_latent(batch_size, 128, length, 8, height, width, 32)
        samples: Any = latent["samples"]
        samples[:, :, : encoded.shape[2]] = encoded
        noise_mask = torch.ones(
            (batch_size, 1, samples.shape[2], 1, 1), dtype=torch.float32, device=samples.device
        )
        noise_mask[:, :, : encoded.shape[2]] = 1.0 - strength
        return cls.outputs(
            positive=positive,
            negative=negative,
            latent={**latent, "noise_mask": noise_mask},
        )


class LTXVImgToVideoInplace(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_img_to_video_inplace",
            category=_CATEGORY,
            body=(
                Input("vae", _VAE),
                Input("image", _IMAGE),
                Input("latent", _LATENT),
                Input("strength", _FLOAT, default=1.0, widget=NumberWidget(min=0.0, max=1.0)),
                Input(
                    "bypass",
                    _BOOLEAN,
                    default=False,
                    tooltip="Bypass the conditioning.",
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Output(
                    "latent", _LATENT, label="latent", declared_facts=latent_kind_facts("latent")
                ),
            ),
        )
        return with_identity_replacement(schema, "LTXVImgToVideoInplace")

    @classmethod
    def execute(
        cls, *, vae: Any, image: object, latent: object, strength: float, bypass: bool = False
    ) -> Mapping[str, object]:
        if bypass:
            return cls.outputs(latent=latent)
        source = materialize_latent(latent)
        samples = source["samples"].clone()
        _, height_scale, width_scale = video_vae_downscale_factors(vae)
        height, width = samples.shape[-2] * height_scale, samples.shape[-1] * width_scale
        pixels = materialize_image(image)
        if pixels.shape[1] != height or pixels.shape[2] != width:
            upscale = importlib.import_module("dinkster_inference.utils").common_upscale
            pixels = upscale(pixels.movedim(-1, 1), width, height, "bilinear", "center").movedim(
                1, -1
            )
        encoded = vae.encode(pixels[:, :, :, :3])
        samples[:, :, : encoded.shape[2]] = encoded
        torch = importlib.import_module("torch")
        noise_mask = get_noise_mask(source, torch)
        noise_mask[:, :, : encoded.shape[2]] = 1.0 - strength
        return cls.outputs(latent={**source, "samples": samples, "noise_mask": noise_mask})


class LTXVConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_conditioning",
            category=_CATEGORY,
            body=(
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input(
                    "frame_rate",
                    _FLOAT,
                    default=25.0,
                    widget=NumberWidget(min=0.0, max=1000.0, step=0.01),
                ),
                Output("positive", _CONDITIONING, label="positive"),
                Output("negative", _CONDITIONING, label="negative"),
            ),
        )
        return with_identity_replacement(schema, "LTXVConditioning")

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        frame_rate: float,
    ) -> Mapping[str, object]:
        return cls.outputs(
            positive=conditioning_set_values(positive, {"frame_rate": frame_rate}),
            negative=conditioning_set_values(negative, {"frame_rate": frame_rate}),
        )


class LTXVCropGuides(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_crop_guides",
            category=_CATEGORY,
            body=(
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input("latent", _LATENT),
                Output("positive", _CONDITIONING, label="positive"),
                Output("negative", _CONDITIONING, label="negative"),
                Output(
                    "latent", _LATENT, label="latent", declared_facts=latent_kind_facts("latent")
                ),
            ),
        )
        return with_identity_replacement(schema, "LTXVCropGuides")

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        latent: object,
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        source = materialize_latent(latent)
        samples = source["samples"].clone()
        noise_mask = get_noise_mask(source, torch)
        indices = next(
            (entry[1]["keyframe_idxs"] for entry in positive if "keyframe_idxs" in entry[1]), None
        )
        count = 0
        if indices is not None:
            if samples.ndim == 5:
                count = indices.shape[2] // (samples.shape[-2] * samples.shape[-1])
            else:
                entries = next(
                    (
                        entry[1]["guide_attention_entries"]
                        for entry in positive
                        if "guide_attention_entries" in entry[1]
                    ),
                    None,
                )
                count = (
                    sum(entry["latent_shape"][0] for entry in entries)
                    if entries
                    else torch.unique(indices[:, 0, :, 0]).shape[0]
                )
        if count:
            samples = samples[:, :, :-count]
            noise_mask = noise_mask[:, :, :-count]
            cleared = {"keyframe_idxs": None, "guide_attention_entries": None}
            positive = conditioning_set_values(positive, cleared)
            negative = conditioning_set_values(negative, cleared)
        return cls.outputs(
            positive=positive,
            negative=negative,
            latent=latent_with_guide_samples(source, samples, noise_mask),
        )
