from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    AUDIO_TYPE,
    CLIP_TYPE,
    CONDITIONING_TYPE,
    CORE_COMBO,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    AssetWidget,
    ComboWidget,
    Group,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_audio,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.declaration_types import ASSET
from dinkster_pack_helpers.prompt_widget import EMBEDDING_PROMPT
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent, image_input

from .minimax_h3_latent import empty_av_latent
from .native import Asset, NativeClip, guide_pixels, reference_prompt


def _image_size(w: int, h: int, width: int, height: int, mode: str) -> tuple[int, int]:
    scale = (
        min(1.0, math.sqrt(width * height / (w * h)))
        if mode == "match"
        else min(1.0, 2048 / min(w, h))
    )
    return max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32)


def _resize(image: Any, width: int, height: int) -> Any:
    utils = importlib.import_module("dinkster_inference.utils")
    return utils.common_upscale(
        image[..., :3].movedim(-1, 1), width, height, "lanczos", "disabled"
    ).movedim(1, -1)


def _encode_audio(vae: Any, audio: object) -> tuple[Any, int]:
    source = materialize_audio(audio)
    waveform = cast("Any", source["waveform"])
    sample_rate = source["sample_rate"]
    vae_rate = getattr(vae, "audio_sample_rate", 32000)
    if sample_rate != vae_rate:
        waveform = importlib.import_module("dinkster_inference.audio").resample(
            waveform, sample_rate, vae_rate
        )
    latent = vae.encode(waveform[:1].movedim(1, -1))
    return latent, latent.shape[-1]


class MiniMaxH3ReferenceToVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.minimax.mini_max_h3_reference_to_video",
            display_name="MiniMax H3 Reference to Video",
            description=(
                "<Picture i> / <Video k> / <Audio j> reference conditioning for MiniMax H3. "
                "Use the same tags when prompting."
            ),
            category="model/conditioning/minimax",
            body=(
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                Input("vae", TypeExpr.concrete(VAE_TYPE), required=False),
                Input(
                    "native_vae",
                    ASSET,
                    required=False,
                    widget=AssetWidget(kind="model/vae", accept=(".safetensors",)),
                    tooltip="MiniMax video VAE checkpoint for native image references.",
                ),
                Input("audio_vae", TypeExpr.concrete(VAE_TYPE), required=False),
                Input(
                    "audio_latent",
                    TypeExpr.concrete(LATENT_TYPE),
                    required=False,
                    tooltip="Use audio from a previous native MiniMax H3 sample as <Audio 1>.",
                ),
                Input(
                    "prompt",
                    TypeExpr.concrete(CORE_STRING),
                    widget=EMBEDDING_PROMPT,
                ),
                Input(
                    "width",
                    TypeExpr.concrete(CORE_INT),
                    default=1344,
                    widget=NumberWidget(min=32, max=16384, step=32),
                ),
                Input(
                    "height",
                    TypeExpr.concrete(CORE_INT),
                    default=768,
                    widget=NumberWidget(min=32, max=16384, step=32),
                ),
                Input(
                    "length",
                    TypeExpr.concrete(CORE_INT),
                    default=124,
                    widget=NumberWidget(min=5, max=3600, step=17),
                ),
                Input(
                    "ref_image_size",
                    TypeExpr.concrete(CORE_COMBO),
                    default="match",
                    widget=ComboWidget(("match", "max")),
                ),
                *tuple(
                    Group(
                        family,
                        value=Input(member, TypeExpr.concrete(kind), required=False),
                        min_members=0,
                        max_members=limit,
                        keys=Numbered(member + "_", start=0),
                    )
                    for family, member, kind, limit in (
                        ("ref_images", "ref_image", IMAGE_TYPE, 9),
                        ("ref_videos", "ref_video", IMAGE_TYPE, 3),
                        ("ref_video_audios", "ref_video_audio", AUDIO_TYPE, 3),
                        ("ref_audios", "ref_audio", AUDIO_TYPE, 3),
                    )
                ),
                Output("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
                Output("LATENT", TypeExpr.concrete(LATENT_TYPE)),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "MiniMaxH3ReferenceToVideo")

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        prompt: str,
        width: int,
        height: int,
        length: int,
        ref_image_size: str = "match",
        vae: Any = None,
        native_vae: Asset | None = None,
        audio_vae: Any = None,
        audio_latent: Mapping[str, object] | None = None,
        ref_images: Members[Item],
        ref_videos: Members[Item],
        ref_video_audios: Members[Item],
        ref_audios: Members[Item],
    ) -> Mapping[str, object]:
        latent, frame_count = empty_av_latent(width, height, length)
        if native_vae is not None or audio_latent is not None or isinstance(clip, NativeClip):
            if (
                not isinstance(clip, NativeClip)
                or (native_vae is None and audio_latent is None)
                or vae is not None
                or audio_vae is not None
            ):
                raise ValueError("Use the native MiniMax encoder with native_vae or audio_latent")
            if any(
                m.value is not None
                for group in (ref_videos, ref_video_audios, ref_audios)
                for m in group
            ):
                raise ValueError("Native MiniMax references support images and encoded audio only")
            audio = None
            if audio_latent is not None:
                samples = audio_latent.get("samples")
                audio = (
                    dict(samples.streams).get("audio")
                    if isinstance(samples, EncodedMultiStreamLatent)
                    else samples
                )
                if (
                    not isinstance(audio, EncodedLatentTensor)
                    or audio.dtype != "float32"
                    or len(audio.shape) != 4
                    or audio.shape[:3] != (1, 32, 2)
                    or audio.shape[3] <= 0
                    or len(audio.data) != math.prod(audio.shape) * 4
                ):
                    raise ValueError("Expected a MiniMax H3 stereo audio latent")
            pictures: list[Any] = []
            for member in ref_images:
                if member.value is not None:
                    pixels: Any = image_input(member.value)
                    h, w = pixels.shape[1:3]
                    tw, th = _image_size(w, h, width, height, ref_image_size)
                    pictures.append(guide_pixels(pixels[:1], th, tw, center=False))
            positive = reference_prompt(clip, native_vae, prompt, pictures, audio)
            return cls.outputs(positive=positive, LATENT=latent)
        initialize_inference_process()
        items: list[dict[str, Any]] = []
        blocks: list[dict[str, Any]] = []
        for member in ref_images:
            image = member.value
            if image is None:
                continue
            pixels = materialize_image(image)
            h, w = pixels.shape[1:3]
            tw, th = _image_size(w, h, width, height, ref_image_size)
            resized = _resize(pixels[:1], tw, th)
            items.append({"type": "image", "data": resized})
            if vae is not None:
                blocks.append(
                    {
                        "kind": "image",
                        "latent_h": th // 16,
                        "latent_w": tw // 16,
                        "latent": vae.encode(resized),
                    }
                )
        for position, member in enumerate(ref_videos):
            frames = member.value
            if frames is None:
                continue
            # A video pairs with the soundtrack at the same position.
            soundtrack = (
                ref_video_audios[position].value if position < len(ref_video_audios) else None
            )
            pixels = materialize_image(frames)
            vh, vw = pixels.shape[1:3]
            ratio = vw / vh
            cw, ch = (768 * ratio, 768) if ratio >= 1 else (768, 768 / ratio)
            if cw * ch > 768 * 1344:
                scale = math.sqrt(768 * 1344 / (cw * ch))
                cw, ch = cw * scale, ch * scale
            cw, ch = max(32, round(cw / 32) * 32), max(32, round(ch / 32) * 32)
            if vw * vh < cw * ch:
                cw, ch = max(32, round(vw / 32) * 32), max(32, round(vh / 32) * 32)
            pixels = _resize(pixels, cw, ch)[:frame_count]
            count = pixels.shape[0]
            if count < 5:
                raise ValueError(
                    "MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)"
                )
            count -= (count - 5) % 17
            pixels = pixels[:count]
            if soundtrack is not None:
                items.append({"type": "audio"})
            indices = list(range(0, count, 12))
            items.append(
                {
                    "type": "video",
                    "data": pixels[indices],
                    "timestamps": [i / 2.0 for i in range(len(indices))],
                }
            )
            if vae is None:
                continue
            video_latent = vae.encode(pixels)
            audio_latent, audio_count = (
                _encode_audio(audio_vae, soundtrack)
                if soundtrack is not None and audio_vae is not None
                else (None, 0)
            )
            blocks.append(
                {
                    "kind": "video_audio" if audio_count else "video",
                    "latent_t": video_latent.shape[2],
                    "latent_h": ch // 16,
                    "latent_w": cw // 16,
                    "ref_audio_t": audio_count,
                    "latent": video_latent,
                    "audio_latent": audio_latent,
                }
            )
        for member in ref_audios:
            audio = member.value
            if audio is None:
                continue
            items.append({"type": "audio"})
            if audio_vae is not None:
                audio_latent, audio_count = _encode_audio(audio_vae, audio)
                blocks.append(
                    {"kind": "audio", "ref_audio_t": audio_count, "audio_latent": audio_latent}
                )
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, minimax_ref_items=items))
        if blocks:
            positive = conditioning_set_values(positive, {"minimax_refs": blocks})
        return cls.outputs(positive=positive, LATENT=latent)
