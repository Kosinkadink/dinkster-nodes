"""Asset-backed MiniMax H3 text and empty AV sampling with the native runtime."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any, Literal

from dinkster_api.v1 import (
    AssetRef,
    AssetWidget,
    Input,
    InvocationView,
    LocalAssetRef,
    Node,
    NodeSchema,
    Output,
    ReservationRequest,
    current_execution_context,
    default_pool,
    obtain_resident,
)
from dinkster_inference_wire.conditioning import (
    ConditioningChannel,
    ConditioningRecord,
    ConditioningSet,
    PayloadDescriptor,
    PayloadReference,
)
from dinkster_inference_wire.conditioning_wire import (
    ConditioningCarrier,
    PayloadBinding,
    make_conditioning_carrier,
)
from dinkster_pack_helpers.declaration_types import ASSET, CLIP, MODEL
from dinkster_pack_helpers.declarations import integer_input
from dinkster_pack_helpers.native_memory import native_pool, staging_budget
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent, image_input

type Asset = AssetRef | LocalAssetRef
_SPACE = "minimax_h3.qwen3_vl"
_GUIDES = "dinkster-minimax/keyframes"
_VISION = "dinkster-minimax/vision-spans"
_FRAME_SPACE = "minimax_h3.video"


def _key(purpose: str, asset: Asset, devices: int = 1) -> str:
    identity = (
        ("verified", asset.digest) if isinstance(asset, AssetRef) else ("local", asset.binding)
    )
    return json.dumps(["minimax_h3", purpose, identity, os.getenv("DK_BACKEND"), devices])


def _engine(
    asset: Asset,
    purpose: Literal["encoder", "diffusion", "frame"],
    *,
    devices: int = 1,
    active: int = 1,
) -> Any:
    asset.local_path()
    key = _key(purpose, asset, devices)
    runtime = import_module("dinkster_runtime")

    def backend_for(ordinal: int) -> Any:
        limit = native_pool.device_budget(ordinal)

        def create() -> Any:
            backend = runtime.DinksterBackend(
                budget_gib=(runtime.cuda_device_capacity(ordinal) if limit is None else limit)
                / (1 << 30),
                device_ordinal=ordinal,
            )
            backend.set_host_reclaimer(native_pool.peer_reclaimer(ordinal))
            return backend

        backend = obtain_resident(
            json.dumps(["native_backend", os.getenv("DK_BACKEND"), ordinal]),
            create,
            ram_bytes=lambda _: 0,
        )
        if limit is not None:
            backend.resize_budget(limit)
            backend.set_host_staging(*staging_budget())
        native_pool.track(backend, shared=True)
        return backend

    # A cached engine still has to obey the current invocation's grant.
    backends = tuple(backend_for(i) for i in range(active))

    def load() -> Any:
        if purpose == "frame":
            return runtime.DinksterMiniMaxFrameEncoder(backends[0], asset.local_path())
        if purpose == "encoder":
            return runtime.DinksterQwen3VlEncoder(backends[0], asset.local_path())
        return runtime.DinksterDiffusionSampler(asset.local_path(), backends=backends)

    # The physical pools charge weights. The resident owns only their lifetime.
    engine = obtain_resident(key, load, ram_bytes=lambda _: 0)
    native_pool.track_model(key, engine)
    if purpose == "diffusion":
        engine.ensure_backends(backends)
    return engine


def _text_record(binding: PayloadBinding) -> ConditioningSet:
    descriptor = PayloadDescriptor(
        PayloadReference(binding.reference_id), binding.shape, "F32", _SPACE
    )
    return ConditioningSet((ConditioningRecord(((ConditioningChannel.TEXT, descriptor),)),))


def _tags(rows: int, spans: tuple[Any, ...]) -> bytes:
    if not spans:
        return b""
    tags = bytearray(b"\x01" * rows)
    previous = 0
    for span in spans:
        match span:
            case (int(start), int(end)) if previous <= start < end <= rows:
                tags[start:end] = bytes(end - start)
                previous = end
            case _:
                raise ValueError("Invalid MiniMax vision span")
    return bytes(tags)


def _conditioning(
    value: object, video_shape: tuple[int, ...]
) -> tuple[memoryview[float], tuple[tuple[int, memoryview[float]], ...], bytes]:
    if not isinstance(value, ConditioningCarrier) or len(value.conditioning.records) != 1:
        raise ValueError("Expected one MiniMax H3 text conditioning")
    record = value.conditioning.records[0]
    bindings = {b.reference_id: b for b in value.bindings}
    binding = bindings.get(record.channels[0][1].reference.id)
    if (
        not isinstance(binding, PayloadBinding)
        or binding.dtype != "F32"
        or binding.space != _SPACE
        or len(binding.shape) != 3
        or binding.shape[0] != 1
        or replace(record, extension_metadata=()) != _text_record(binding).records[0]
    ):
        raise ValueError("Expected MiniMax H3 text without masks or schedules")
    metadata = dict(record.extension_metadata)
    guides = metadata.get(_GUIDES, ())
    spans = metadata.get(_VISION, ())
    if (
        metadata.keys() - {_GUIDES, _VISION}
        or not isinstance(guides, tuple)
        or not isinstance(spans, tuple)
    ):
        raise ValueError("Unsupported MiniMax H3 conditioning metadata")
    frames: list[tuple[int, memoryview[float]]] = []
    for guide in guides:
        match guide:
            case (int(index), PayloadReference(id=ref)) if type(index) is int:
                frame = bindings.get(ref)
            case _:
                raise ValueError("Invalid MiniMax H3 frame guide")
        if (
            not isinstance(frame, PayloadBinding)
            or frame.space != _FRAME_SPACE
            or frame.dtype != "F32"
            or frame.shape != (1, 24, 1, *video_shape[-2:])
        ):
            raise ValueError("MiniMax H3 frame guide must match the target resolution")
        frames.append((index, memoryview(frame.data).cast("f", frame.shape)))
    return (
        memoryview(binding.data).cast("f", binding.shape[1:]),
        tuple(frames),
        _tags(binding.shape[1], spans),
    )


def plan_reservations(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    image_prompt = invocation.node_type == "dinkster.minimax.mini_max_h3_image_to_video"
    if not image_prompt and invocation.node_type != "dinkster.minimax.mini_max_h3_add_guide":
        return ()
    if "native_vae" not in invocation.inputs:
        return ()
    asset = invocation.inputs["native_vae"].resolve()
    if not isinstance(asset, (AssetRef, LocalAssetRef)):
        raise ValueError("Expected a native MiniMax video VAE asset")
    runtime = import_module("dinkster_runtime")
    size, block = runtime.DinksterMiniMaxFrameEncoder.host_capacities(asset.local_path())
    key = _key("frame", asset)
    if not image_prompt:
        return native_pool.requests(key, size, 1, 0, None, 0, block, block, False)
    clip = invocation.inputs["clip"].resolve()
    if not isinstance(clip, NativeClip):
        raise ValueError("Expected a native MiniMax H3 encoder")
    extra = (
        0
        if default_pool().pin_for_invocation(_key("tokenizer", clip.tokenizer))
        else clip.tokenizer.size
    )
    if not {"first_frame", "last_frame"}.intersection(invocation.inputs):
        return native_pool.requests(
            _key("encoder", clip.weights),
            clip.host_bytes,
            1,
            extra,
            None,
            0,
            clip.blocks,
            clip.scratch,
            False,
        )
    vision, blocks, scratch = runtime.DinksterQwen3VlEncoder.vision_capacities(
        clip.weights.local_path()
    )
    # The encoder and VAE load in sequence. The encoder already includes
    # the shared checkpoint read buffers, so only add the VAE weight block.
    return native_pool.requests(
        key,
        block + clip.host_bytes + vision,
        1,
        extra,
        None,
        0,
        block + clip.blocks + blocks,
        max(block, clip.scratch, scratch),
        False,
        vision_key=_key("encoder", clip.weights),
    )


def _guide_pixels(image: object, height: int, width: int, *, center: bool) -> Any:
    import numpy as np
    from PIL import Image

    pixels: Any = image_input(image)
    if hasattr(pixels, "detach"):
        pixels = pixels.detach().cpu().numpy()
    if pixels.ndim != 4 or not 1 <= pixels.shape[0] < 5 or pixels.shape[3] < 3:
        raise ValueError("Native MiniMax guides support one RGB frame, not video clips")
    h, w = pixels.shape[1:3]
    # Match common_upscale's symmetric center crop and byte conversion before Lanczos.
    x = max(0, round((w - w * ((width / height) / (w / h))) / 2))
    y = max(0, round((h - h * ((w / h) / (width / height))) / 2))
    crop = pixels[0, y : h - y, x : w - x, :3] if center else pixels[0, :, :, :3]
    rgb = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8))
    resized = rgb.resize((width, height), Image.Resampling.LANCZOS)
    frame = np.ascontiguousarray(np.asarray(resized, dtype=np.float32).transpose(2, 0, 1))
    frame /= 255.0
    frame *= 2.0
    frame -= 1.0
    return frame


def _encode_guide(asset: Asset, frame: Any) -> EncodedLatentTensor:
    encoded = _engine(asset, "frame").encode_buffer(memoryview(frame))
    return EncodedLatentTensor("float32", encoded.shape, encoded.tobytes())


def add_frame_guide(
    positive: object,
    samples: object,
    guide: EncodedLatentTensor | None,
    index: int,
    *,
    native_vae: Asset | None = None,
    image: object = None,
) -> ConditioningCarrier:
    if not isinstance(positive, ConditioningCarrier) or len(positive.conditioning.records) != 1:
        raise ValueError("Encoded guides require one native MiniMax H3 conditioning record")
    if not isinstance(samples, EncodedMultiStreamLatent) or samples.roles != ("video", "audio"):
        raise ValueError("Expected a MiniMax H3 AV target")
    video = samples.streams[0][1]
    if not isinstance(video, EncodedLatentTensor) or len(video.shape) != 5:
        raise ValueError("Expected an encoded MiniMax H3 video target")
    count = sum(1 if i % 5 == 0 else 4 for i in range(video.shape[2]))
    if not -count <= index < count:
        raise ValueError(f"frame_idx {index} is outside the video's {count} frames")
    if native_vae is not None:
        pixels = _guide_pixels(image, video.shape[3] * 16, video.shape[4] * 16, center=True)
        with native_pool.use_devices(1):
            guide = _encode_guide(native_vae, pixels)
    if guide is None or guide.dtype != "float32" or guide.shape != (1, 24, 1, *video.shape[-2:]):
        raise ValueError("Expected a float32 single-frame guide matching the target resolution")
    (record,) = positive.conditioning.records
    metadata = dict(record.extension_metadata)
    previous = metadata.get(_GUIDES, ())
    if not isinstance(previous, tuple):
        raise ValueError("Invalid MiniMax H3 frame guides")
    binding = PayloadBinding("guide", guide.shape, "F32", _FRAME_SPACE, guide.data)
    metadata[_GUIDES] = (*previous, (index % count, PayloadReference(binding.reference_id)))
    updated = replace(record, extension_metadata=tuple(metadata.items()))
    return make_conditioning_carrier(ConditioningSet((updated,)), (*positive.bindings, binding))


def _empty_stream(value: object, prefix: tuple[int, ...], rank: int) -> EncodedLatentTensor:
    if (
        not isinstance(value, EncodedLatentTensor)
        or value.dtype != "float32"
        or len(value.shape) != rank
        or value.shape[: len(prefix)] != prefix
        or min(value.shape) < 1
        or len(value.data) != 4 * math.prod(value.shape)
        or value.data.count(0) != len(value.data)
    ):
        raise ValueError("Native MiniMax H3 sampling requires empty float32 AV latents")
    return value


@dataclass(frozen=True)
class NativeClip:
    weights: Asset
    tokenizer: Asset
    host_bytes: int
    blocks: int
    scratch: int

    @property
    def _dinkster_reservation_plan(self) -> tuple[str, int, int, int, str, int, int, int]:
        return (
            _key("encoder", self.weights),
            self.host_bytes,
            1,
            self.tokenizer.size,
            _key("tokenizer", self.tokenizer),
            0,
            self.blocks,
            self.scratch,
        )

    def tokenize(self, prompt: str) -> list[int]:
        self.tokenizer.local_path()
        tokenizer = obtain_resident(
            _key("tokenizer", self.tokenizer),
            lambda: import_module("tokenizers").Tokenizer.from_buffer(self.tokenizer.read_bytes()),
            ram_bytes=lambda _: self.tokenizer.size,
        )
        return tokenizer.encode(prompt, add_special_tokens=False).ids or [151643]

    def encode_from_tokens_scheduled(self, tokens: list[int]) -> ConditioningCarrier:
        with native_pool.use_devices(1):
            encoded = _engine(self.weights, "encoder").encode_buffer(tokens)
        binding = PayloadBinding("text", (1, *encoded.shape), "F32", _SPACE, encoded.tobytes())
        return make_conditioning_carrier(_text_record(binding), (binding,))


def _vision_patches(frame: Any) -> tuple[int, int, memoryview[float]]:
    import numpy as np

    # Qwen merges 2x2 groups of 16-pixel patches. Resize with half-pixel
    # bilinear coordinates, without the antialias filter used by Pillow.
    _, h, w = frame.shape
    height, width = round(h / 32) * 32, round(w / 32) * 32
    if height * width > 12845056:
        scale = math.sqrt(h * w / 12845056)
        height, width = (max(32, math.floor(n / scale / 32) * 32) for n in (h, w))
    elif height * width < 3136:
        scale = math.sqrt(3136 / (h * w))
        height, width = (math.ceil(n * scale / 32) * 32 for n in (h, w))
    for axis, src, dst in ((2, w, width), (1, h, height)):
        if src == dst:
            continue
        pos = np.maximum((np.arange(dst, dtype=np.float32) + 0.5) * (src / dst) - 0.5, 0)
        lo = pos.astype(np.intp)
        frac = (pos - lo.astype(np.float32)).reshape((1, dst, 1) if axis == 1 else (1, 1, dst))
        frame = (
            np.take(frame, lo, axis=axis) * (1 - frac)
            + np.take(frame, np.minimum(lo + 1, src - 1), axis=axis) * frac
        )
    patches = frame.reshape(3, height // 32, 2, 16, width // 32, 2, 16).transpose(
        1, 4, 2, 5, 0, 3, 6
    )
    paired = np.repeat(patches[..., None, :, :], 2, axis=-3)
    return height // 16, width // 16, memoryview(paired.reshape(-1, 1536))


def image_prompt(
    clip: NativeClip,
    vae: Asset,
    prompt: str,
    samples: object,
    width: int,
    height: int,
    first: object,
    last: object,
) -> ConditioningCarrier:
    if first is None and last is None:
        return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    tokens: list[int] = []
    images: list[tuple[int, int, int, memoryview[float]]] = []
    spans: list[tuple[int, int]] = []
    frames: list[tuple[int, Any]] = []
    for index, image in ((0, first), (-1, last)):
        if image is None:
            continue
        frame = _guide_pixels(image, height, width, center=index == -1)
        frames.append((index, frame))
        h, w, patches = _vision_patches(frame)
        tokens.extend(clip.tokenize(f"<Picture {len(frames)}>: "))
        start = len(tokens)
        images.append((start + 1, h, w, patches))
        tokens.extend([151652, *([151643] * (h * w // 4)), 151653])
        # The DiT treats both vision delimiters as part of the picture.
        spans.append((start, len(tokens)))
    if prompt:
        tokens.extend(clip.tokenize(prompt))
    with native_pool.use_devices(1):
        encoded = _engine(clip.weights, "encoder").encode_images_buffer(
            tokens, list(_tags(len(tokens), tuple(spans))), images
        )
        images.clear()
        guides = [(index, _encode_guide(vae, frame)) for index, frame in frames]
    binding = PayloadBinding("text", (1, *encoded.shape), "F32", _SPACE, encoded.tobytes())
    record = replace(
        _text_record(binding).records[0], extension_metadata=((_VISION, tuple(spans)),)
    )
    positive = make_conditioning_carrier(ConditioningSet((record,)), (binding,))
    for index, guide in guides:
        positive = add_frame_guide(positive, samples, guide, index)
    return positive


@dataclass(frozen=True)
class _Model:
    weights: Asset
    devices: int
    host_bytes: int
    projection_bytes: int
    largest_projection: int
    blocks: int
    scratch: int
    windows: dict[str, object] | None = None

    @property
    def _dinkster_reservation_plan(
        self,
    ) -> tuple[str, int, int, int, dict[str, object], int, int, int]:
        return (
            _key("diffusion", self.weights, self.devices),
            self.host_bytes,
            self.devices,
            self.projection_bytes,
            self.windows or {},
            self.largest_projection,
            self.blocks,
            self.scratch,
        )

    def with_native_context(
        self, *, sequential_steps: int, sequential_carry: int, **temporal: object
    ) -> _Model:
        return replace(
            self,
            windows={
                "temporal": temporal,
                "sequential_steps": sequential_steps,
                "sequential_carry": sequential_carry,
            },
        )

    def sample_native(
        self,
        *,
        latent: Mapping[str, Any],
        positive: ConditioningCarrier,
        negative: ConditioningCarrier,
        seed: int,
        steps: int,
        cfg: float,
        sampler: str,
    ) -> Mapping[str, object]:
        samples = latent["samples"]
        if (
            not isinstance(samples, EncodedMultiStreamLatent)
            or samples.roles != ("video", "audio")
            or latent.keys() - {"samples", "stream_metadata"}
        ):
            raise ValueError(
                "Expected empty MiniMax H3 video and audio without masks or batch indices"
            )
        video = _empty_stream(samples.streams[0][1], (1, 24), 5)
        audio = _empty_stream(samples.streams[1][1], (1, 32, 2), 4)
        pos, guides, pos_tags = _conditioning(positive, video.shape)
        neg, negative_guides, neg_tags = _conditioning(negative, video.shape)
        if negative_guides:
            raise ValueError("MiniMax H3 frame guides require positive conditioning")
        active = import_module("dinkster_runtime").DinksterDiffusionSampler.sampling_ranks(
            self.devices, steps, cfg, self.windows, video.shape, audio.shape
        )
        with native_pool.use_devices(active):
            engine = _engine(self.weights, "diffusion", devices=self.devices, active=active)
            context = current_execution_context()
            outputs = engine.sample_empty_av(
                pos,
                neg if cfg != 1 else None,
                frames=video.shape[2],
                height=video.shape[3],
                width=video.shape[4],
                audio_frames=audio.shape[3],
                seed=seed,
                steps=steps,
                cfg=cfg,
                sampler=sampler,
                windows=self.windows,
                keyframes=guides,
                positive_tags=pos_tags,
                negative_tags=neg_tags if cfg != 1 else b"",
                cancelled=context.cancelled if context is not None else None,
            )
        streams = tuple(
            (role, EncodedLatentTensor("float32", view.shape, view.tobytes()))
            for role, view in zip(samples.roles, outputs, strict=True)
        )
        return {**latent, "samples": EncodedMultiStreamLatent(streams)}


class LoadNativeMiniMaxH3(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.minimax.load_native_h3",
            display_name="Load Native MiniMax H3",
            category="model/loaders",
            description="Use an empty AV latent, simple schedule and full denoise.",
            body=(
                Input(
                    "model",
                    ASSET,
                    widget=AssetWidget(kind="model/diffusion", accept=(".safetensors",)),
                ),
                Input(
                    "encoder",
                    ASSET,
                    widget=AssetWidget(kind="model/text-encoder", accept=(".safetensors",)),
                ),
                Input("tokenizer", ASSET, widget=AssetWidget(accept=(".json",))),
                integer_input("devices", 1, 1, 2),
                Output("MODEL", MODEL),
                Output("CLIP", CLIP),
            ),
        )

    @classmethod
    def execute(
        cls, *, model: Asset, encoder: Asset, tokenizer: Asset, devices: int = 1
    ) -> Mapping[str, object]:
        if devices not in (1, 2):
            raise ValueError("Expected one or two assigned CUDA devices")
        model_path, encoder_path = model.local_path(), encoder.local_path()
        tokenizer.local_path()
        sampler = import_module("dinkster_runtime").DinksterDiffusionSampler
        base, projections, largest, blocks, scratch = sampler.host_capacities(
            model_path, encoder=False
        )
        text, _, _, text_blocks, text_scratch = sampler.host_capacities(encoder_path, encoder=True)
        return cls.outputs(
            MODEL=_Model(model, devices, base, projections, largest, blocks, scratch),
            CLIP=NativeClip(encoder, tokenizer, text, text_blocks, text_scratch),
        )
