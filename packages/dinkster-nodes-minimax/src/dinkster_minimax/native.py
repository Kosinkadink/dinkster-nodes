"""Asset-backed MiniMax H3 conditioning and AV sampling with the native runtime."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
from typing import Any, Literal, cast

from dinkster_api.v1 import (
    AssetRef,
    AssetWidget,
    Formula,
    Input,
    InvocationView,
    LocalAssetRef,
    MultiStreamLatent,
    Node,
    NodeSchema,
    Note,
    NumberWidget,
    Output,
    ReservationRequest,
    current_execution_context,
    default_pool,
    initialize_inference_process,
    obtain_resident,
    report_log,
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
from dinkster_models.device_routing import apply_model_preferences
from dinkster_pack_helpers.conditioning import single_text_conditioning
from dinkster_pack_helpers.declaration_types import (
    ASSET,
    AUDIO,
    CLIP,
    CONDITIONING,
    FLOAT,
    IMAGE,
    LATENT,
    MODEL,
)
from dinkster_pack_helpers.declarations import integer_input
from dinkster_pack_helpers.model_file_loaders import local_model_revision
from dinkster_pack_helpers.native_memory import HostPlan, native_pool, planned_device_count
from dinkster_pack_helpers.native_runtime import (
    NativeHandle,
    UnsupportedNativeCapability,
    route_required,
    selection,
)
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent, image_input

type Asset = AssetRef | LocalAssetRef
type Adapters = tuple[tuple[Asset, float], ...]
_SPACE = "minimax_h3.qwen3_vl"
_GUIDES = "dinkster-minimax/keyframes"
_CONTROLS = "dinkster-minimax/control-hints"
_REFERENCES = "dinkster-minimax/references"
_PRUNE = "dinkster-minimax/video-prune-ratio"
_AUDIO_SPACE = "minimax_h3.audio"
_VISION = "dinkster-minimax/vision-spans"
_FRAME_SPACE = "minimax_h3.video"

ROUTE = "minimax-h3"
# The installed catalog, not the presence of a library, owns workflow signatures. The
# ordinary catalog has the same identities with and without the Rust runtime.
NATIVE_WORKER = find_spec(f"{__package__}.native_catalog") is not None


# What only the Rust route samples, and what a Python graph uses in its place. A node shows
# the second text on one line of its own width, so it stays short.
_RUST_ONLY = {
    "audio_latent": (
        "An encoded reference sound (audio_latent)",
        "Connect ref_audios and the audio VAE instead.",
    ),
    "guide_latent": (
        "An encoded frame guide (guide_latent)",
        "Connect an image and the video VAE instead.",
    ),
    "control_latent": (
        "Apply MiniMax H3 Fun Control Latent",
        "Use Apply MiniMax H3 Fun ControlNet instead.",
    ),
}


def route_listed() -> bool:
    """Whether this install has the Rust route at all, whatever a given worker can run."""
    chosen = selection()
    return NATIVE_WORKER or (chosen is not None and ROUTE in chosen.routes)


def _unlisted(name: str) -> UnsupportedNativeCapability:
    capability, instead = _RUST_ONLY[name]
    return route_required(ROUTE, capability, f"This install does not list that route. {instead}")


def route_notes(name: str, visible: bool | Formula = True) -> tuple[Note, Note]:
    """Why a node or input cannot run on an install without the route, and the Python way."""
    return (
        Note(f"{name}_route", "Needs the Rust runtime, which this install lacks.", visible=visible),
        Note(f"{name}_instead", _RUST_ONLY[name][1], visible=visible),
    )


def native_vae_inputs(*extra: Input, required: bool = False) -> tuple[Input | Note, ...]:
    # Encoded inputs keep their identity in every catalog, so a graph that wires one keeps
    # its values and links on any install. Only the isolated catalog selects a VAE file here.
    if NATIVE_WORKER:
        return (
            Input(
                "native_vae",
                ASSET,
                required=required,
                widget=AssetWidget(kind="model/vae", accept=(".safetensors",)),
                tooltip="MiniMax video VAE checkpoint for the native encoder.",
            ),
            *extra,
        )
    if route_listed():
        return extra
    # An install without the route offers no new use: the pin shows only where a graph
    # already wired it, beside the reason and the Python way. Layout only, not identity.
    rows: list[Input | Note] = []
    for item in extra:
        wired = Formula(f"linked({item.id})")
        rows += (replace(item, visible=wired), *route_notes(item.id, wired))
    return tuple(rows)


def rust_only(name: str) -> None:
    """Refuse data only the Rust route samples on an install that never runs that route."""
    if not route_listed():
        raise _unlisted(name)


def _grant(asset: Asset) -> tuple[str, str]:
    # Graph handles retain their resolver. Only physical weights can cross grants.
    return ("verified", asset.digest) if isinstance(asset, AssetRef) else ("local", asset.binding)


def _key(purpose: str, asset: Asset, adapters: Adapters = ()) -> str:
    def identity(item: Asset) -> tuple[str, str]:
        if isinstance(item, AssetRef):
            return _grant(item)
        return "local", local_model_revision(item)[1]

    stack = [(identity(item), strength) for item, strength in adapters]
    return json.dumps(["minimax_h3", purpose, identity(asset), os.getenv("DK_BACKEND"), stack])


def _checkpoint(asset: Asset) -> str | None:
    # A digest can resolve to another path, which does not share packed weights.
    return _key("diffusion", asset) if isinstance(asset, LocalAssetRef) else None


def _runtime_takes_video_references() -> bool:
    # The runtime gained video reference latents and their pruning together, so the
    # sampler's pruning argument marks both.
    sampler = import_module("dinkster_runtime").DinksterDiffusionSampler
    return "positive_prune_ratio" in signature(sampler.sample_av).parameters


def _engine(
    asset: Asset,
    purpose: Literal["encoder", "diffusion", "frame", "video", "audio"],
    *,
    active: int = 1,
    adapters: Adapters = (),
) -> Any:
    path = asset.local_path()
    files = tuple((item.local_path(), strength) for item, strength in adapters)
    key = _key(purpose, asset, adapters)
    runtime = import_module("dinkster_runtime")
    backends, managed = native_pool.backends(active)

    def load() -> Any:
        if purpose == "video":
            return runtime.DinksterMiniMaxVideoVaeDecoder(backends[0], path)
        if purpose == "audio":
            return runtime.DinksterMiniMaxAudioVaeDecoder(backends[0], path)
        if purpose == "frame":
            return runtime.DinksterMiniMaxFrameEncoder(backends[0], path)
        if purpose == "encoder":
            return runtime.DinksterQwen3VlEncoder(backends[0], path)
        # A managed load packs one block at a time. The primary packs first, so the
        # replicas copy what it kept on the host and never pack the same block again.
        return runtime.DinksterDiffusionSampler(
            path, backends=backends[:1] if managed else backends, adapters=files
        )

    # The physical pools charge weights. The resident owns only their lifetime.
    engine = obtain_resident(key, load, ram_bytes=lambda _: 0)
    native_pool.track_model(
        key, engine, checkpoint=_checkpoint(asset) if purpose == "diffusion" else None
    )
    if purpose == "diffusion":
        engine.ensure_backends(backends)
    native_pool.model_loaded(engine)
    role = {
        "diffusion": "Diffusion",
        "encoder": "Text encoder",
        "frame": "Frame encoder",
        "video": "Video VAE",
        "audio": "Audio VAE",
    }[purpose]
    native_pool.label_model(engine, f"{role}: {asset.name}")
    return engine


def _text_record(binding: PayloadBinding) -> ConditioningSet:
    descriptor = PayloadDescriptor(
        PayloadReference(binding.reference_id), binding.shape, "F32", _SPACE
    )
    return ConditioningSet((ConditioningRecord(((ConditioningChannel.TEXT, descriptor),)),))


def _native_text(value: object) -> ConditioningCarrier:
    if isinstance(value, ConditioningCarrier):
        return value
    text, metadata = single_text_conditioning(value)
    if metadata.keys() - {"pooled_output", "minimax_token_tags"}:
        raise ValueError(
            "Native sampling requires plain MiniMax H3 text without masks or schedules"
        )
    if text.ndim != 3 or text.shape[0] != 1 or text.shape[2] != 5120:
        raise ValueError("Expected MiniMax H3 Qwen3-VL text embeddings")
    tags = metadata.get("minimax_token_tags")
    if tags is not None and (tuple(tags.shape) != (text.shape[1],) or not (tags == 1).all()):
        raise ValueError("Expected text-only MiniMax H3 token tags")
    data = text.detach().cpu().float().numpy().tobytes()
    binding = PayloadBinding("text", tuple(text.shape), "F32", _SPACE, data)
    return make_conditioning_carrier(_text_record(binding), (binding,))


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
    value: object, video_shape: tuple[int, ...], controls: tuple[_Control, ...] = ()
) -> tuple[
    memoryview[float],
    tuple[tuple[int, memoryview[float]], ...],
    bytes,
    tuple[memoryview[float], ...],
    tuple[memoryview[float], ...],
    float,
]:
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
    references = metadata.get(_REFERENCES, ())
    spans = metadata.get(_VISION, ())
    if (
        metadata.keys() - {_GUIDES, _VISION, _REFERENCES, _CONTROLS, _PRUNE}
        or not isinstance(references, tuple)
        or not isinstance(guides, tuple)
        or not isinstance(spans, tuple)
    ):
        raise ValueError("Unsupported MiniMax H3 conditioning metadata")
    if metadata.get(_CONTROLS, ()) != tuple(c.reference for c in controls):
        raise ValueError("Connect both MiniMax control outputs to the same sampler")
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
    images: list[memoryview[float]] = []
    audio: list[memoryview[float]] = []
    for reference in references:
        item = bindings.get(reference.id) if isinstance(reference, PayloadReference) else None
        if not isinstance(item, PayloadBinding) or item.dtype != "F32":
            raise ValueError("Invalid MiniMax H3 reference")
        if (
            item.space == _FRAME_SPACE
            and len(item.shape) == 5
            and item.shape[:2] == (1, 24)
            and item.shape[2] > 0
            and not audio
        ):
            images.append(memoryview(item.data).cast("f", item.shape))
        elif item.space == _AUDIO_SPACE and len(item.shape) == 4 and item.shape[:3] == (1, 32, 2):
            audio.append(memoryview(item.data).cast("f", item.shape))
        else:
            raise ValueError("Expected MiniMax H3 visual references followed by stereo audio")
    prune = metadata.get(_PRUNE, 0.0)
    if not isinstance(prune, float) or not 0 <= prune <= 0.95:
        raise ValueError("Invalid MiniMax H3 video prune ratio")
    return (
        memoryview(binding.data).cast("f", binding.shape[1:]),
        tuple(frames),
        _tags(binding.shape[1], spans),
        tuple(images),
        tuple(audio),
        prune,
    )


def video_asset(vae: object, native_vae: Asset | None) -> Asset | None:
    if native_vae is not None and vae is not None:
        raise ValueError("Choose one MiniMax video VAE")
    return vae.asset if isinstance(vae, NativeVAE) else native_vae


def plan_reservations(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    if invocation.node_type in (_VIDEO_DECODE, _AUDIO_DECODE):
        asset = invocation.inputs["native_vae"].resolve()
        if not isinstance(asset, (AssetRef, LocalAssetRef)):
            raise ValueError("Expected a MiniMax H3 VAE asset")
        role = "video" if invocation.node_type == _VIDEO_DECODE else "audio"
        return NativeVAE(asset).plan_native_decode(invocation, role)
    reference = invocation.node_type == "dinkster.minimax.mini_max_h3_reference_to_video"
    image_prompt = (
        reference or invocation.node_type == "dinkster.minimax.mini_max_h3_image_to_video"
    )
    if not image_prompt and invocation.node_type != "dinkster.minimax.mini_max_h3_add_guide":
        return ()
    vae = invocation.inputs["vae"].resolve() if "vae" in invocation.inputs else None
    direct = (
        invocation.inputs["native_vae"].resolve() if "native_vae" in invocation.inputs else None
    )
    if direct is not None and not isinstance(direct, (AssetRef, LocalAssetRef)):
        raise ValueError("Expected a MiniMax video VAE asset")
    asset = video_asset(vae, direct)
    if asset is None and not reference:
        return ()
    clip = invocation.inputs["clip"].resolve() if image_prompt else None
    if asset is None and not isinstance(clip, NativeClip):
        # Nothing here is a Rust value. The node names the route its encoded sound needs.
        return ()
    pictures = not image_prompt or any(
        name.startswith(("ref_images.", "ref_videos."))
        if reference
        else name in ("first_frame", "last_frame")
        for name in invocation.inputs
    )
    if asset is None and pictures and "audio_latent" not in invocation.inputs:
        # The node names the VAE its pictures and videos need.
        return ()
    frame = None
    if pictures:
        if asset is None:
            raise ValueError("MiniMax image references require a video VAE")
        frame = {"kind": "minimax_h3.frame_encoder", "path": asset.local_path()}
        if not image_prompt:
            return native_pool.requests(_key("frame", asset), [frame])
    if not isinstance(clip, NativeClip):
        raise ValueError("Expected a native MiniMax H3 encoder")
    extra = 0 if default_pool().pin_for_invocation(clip.tokenizer_key) else clip.tokenizer_size
    encoder = {"kind": "qwen3_vl.text", "path": clip.weights.local_path()}
    if frame is None or asset is None:
        return native_pool.requests(_key("encoder", clip.weights), [encoder], extra_ram=extra)
    # The encoder, its vision tower and the VAE load in sequence.
    vision = {"kind": "qwen3_vl.vision", "path": clip.weights.local_path()}
    return native_pool.requests(
        _key("frame", asset),
        [frame, encoder, vision],
        extra_ram=extra,
        vision_key=_key("encoder", clip.weights),
    )


def resized_rgb(pixels: Any, height: int, width: int, *, center: bool) -> Any:
    import numpy as np
    from PIL import Image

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
    return np.asarray(rgb.resize((width, height), Image.Resampling.LANCZOS))


def _guide_values(rgb: Any) -> Any:
    import numpy as np

    frame = np.ascontiguousarray(np.moveaxis(rgb, -1, -3), dtype=np.float32)
    frame /= 255.0
    frame *= 2.0
    frame -= 1.0
    return frame


def guide_pixels(pixels: Any, height: int, width: int, *, center: bool) -> Any:
    return _guide_values(resized_rgb(pixels, height, width, center=center))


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
    positive = _native_text(positive)
    if len(positive.conditioning.records) != 1:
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
        pixels = guide_pixels(
            image_input(image), video.shape[3] * 16, video.shape[4] * 16, center=True
        )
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


# The tokens the released H3 tokenizer adds after Qwen's vocabulary, in id order.
_H3_TOKENS = (
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
)


def _bundled_tokenizer_root() -> Path:
    from importlib.resources import files

    return Path(str(files("dinkster_inference") / "text_encoders" / "qwen25_tokenizer"))


def _bundled_tokenizer() -> Any:
    """The vocabulary and H3 tokens of the managed Python loader, built without Torch.

    A native prompt uses no Torch model, so it must not start Torch's device
    management beside the runtime's only to read a vocabulary.
    """
    try:
        qwen = import_module("dinkster_inference.text_encoders.tokenizer").Qwen2Tokenizer
    except (ImportError, AttributeError):
        # An inference release without the standalone tokenizer builds it with its encoder.
        initialize_inference_process()
        module = import_module("dinkster_inference.text_encoders.minimax")
        return module.MiniMaxQwenSDTokenizer(
            embedding_size=5120, embedding_key="qwen3vl_32b"
        ).tokenizer
    tokenizer = qwen.from_pretrained(str(_bundled_tokenizer_root()))
    tokenizer.add_special_tokens({"additional_special_tokens": list(_H3_TOKENS)})
    return tokenizer


@dataclass(frozen=True)
class NativeClip(NativeHandle):
    native_route = ROUTE

    weights: Asset
    tokenizer: Asset | None

    @property
    def tokenizer_key(self) -> str:
        return _key("tokenizer", self.tokenizer) if self.tokenizer else "minimax_h3:bundled_qwen"

    @property
    def tokenizer_size(self) -> int:
        if self.tokenizer is not None:
            return self.tokenizer.size
        root = _bundled_tokenizer_root()
        return sum(
            (root / name).stat().st_size
            for name in ("vocab.json", "merges.txt", "tokenizer_config.json")
        )

    # Tells the engine that this handle plans its own invocations.
    _dinkster_reservation_plan = "native"

    def native_host_plan(self) -> HostPlan:
        return HostPlan(
            _key("encoder", self.weights),
            ({"kind": "qwen3_vl.text", "path": self.weights.local_path()},),
            companion=(self.tokenizer_key, self.tokenizer_size),
        )

    def tokenize(self, prompt: str) -> list[int]:
        if self.tokenizer is not None:
            self.tokenizer.local_path()

        def load() -> Any:
            if self.tokenizer is not None:
                return import_module("tokenizers").Tokenizer.from_buffer(
                    self.tokenizer.read_bytes()
                )
            return _bundled_tokenizer()

        tokenizer = obtain_resident(
            self.tokenizer_key,
            load,
            ram_bytes=lambda _: self.tokenizer_size,
        )
        encoded = tokenizer.encode(prompt, add_special_tokens=False)
        return (encoded.ids if self.tokenizer is not None else encoded) or [151643]

    def encode_from_tokens_scheduled(self, tokens: list[int]) -> ConditioningCarrier | list[Any]:
        with native_pool.use_devices(1):
            encoded = _engine(self.weights, "encoder").encode_buffer(tokens)
        if not NATIVE_WORKER:
            # Ordinary conditioning nodes and Python samplers consume tensor pairs.
            torch = import_module("torch")
            text = torch.frombuffer(bytearray(encoded), dtype=torch.float32)
            return [[text.view(1, *encoded.shape), {"pooled_output": None}]]
        binding = PayloadBinding("text", (1, *encoded.shape), "F32", _SPACE, encoded.tobytes())
        return make_conditioning_carrier(_text_record(binding), (binding,))


def _vision_patches(frame: Any) -> tuple[int, int, memoryview[float]]:
    import numpy as np

    # Qwen merges 2x2 groups of 16-pixel patches. Resize with half-pixel
    # bilinear coordinates, without the antialias filter used by Pillow.
    h, w = frame.shape[-2:]
    height, width = round(h / 32) * 32, round(w / 32) * 32
    if height * width > 12845056:
        scale = math.sqrt(h * w / 12845056)
        height, width = (max(32, math.floor(n / scale / 32) * 32) for n in (h, w))
    elif height * width < 3136:
        scale = math.sqrt(3136 / (h * w))
        height, width = (math.ceil(n * scale / 32) * 32 for n in (h, w))
    for axis, src, dst in ((-1, w, width), (-2, h, height)):
        if src == dst:
            continue
        pos = np.maximum((np.arange(dst, dtype=np.float32) + 0.5) * (src / dst) - 0.5, 0)
        lo = pos.astype(np.intp)
        frac = (pos - lo.astype(np.float32)).reshape((1, dst, 1) if axis == -2 else (1, 1, dst))
        frame = (
            np.take(frame, lo, axis=axis) * (1 - frac)
            + np.take(frame, np.minimum(lo + 1, src - 1), axis=axis) * frac
        )
    paired = (
        np.broadcast_to(frame, (2, 3, height, width))
        .reshape(2, 3, height // 32, 2, 16, width // 32, 2, 16)
        .transpose(2, 5, 3, 6, 1, 0, 4, 7)
    )
    return height // 16, width // 16, memoryview(np.ascontiguousarray(paired.reshape(-1, 1536)))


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
    frames = [
        (index, guide_pixels(image_input(image), height, width, center=index == -1))
        for index, image in ((0, first), (-1, last))
        if image is not None
    ]
    positive, guides = _encode_pictures(clip, vae, prompt, [frame for _, frame in frames])
    for (index, _), guide in zip(frames, guides, strict=True):
        positive = add_frame_guide(positive, samples, guide, index)
    return positive


def reference_prompt(
    clip: NativeClip,
    vae: Asset | None,
    prompt: str,
    frames: list[Any],
    audio: EncodedLatentTensor | None,
    prune_ratio: float = 0.0,
) -> ConditioningCarrier:
    # Only video references are pruned, so a ratio without one asks nothing of the runtime.
    if not any(f.ndim == 4 for f in frames):
        prune_ratio = 0.0
    elif not _runtime_takes_video_references():
        # An older runtime fails before any encoding instead of sampling every reference row.
        if prune_ratio:
            raise ValueError("The installed dinkster-runtime cannot prune MiniMax H3 references")
        raise ValueError("The installed dinkster-runtime cannot encode MiniMax H3 video references")
    positive, guides = _encode_pictures(clip, vae, prompt, frames, audio is not None)
    if not guides and audio is None:
        return positive
    bindings = tuple(
        PayloadBinding(f"image-{index}", guide.shape, "F32", _FRAME_SPACE, guide.data)
        for index, guide in enumerate(guides)
    )
    if audio is not None:
        bindings += (PayloadBinding("audio", audio.shape, "F32", _AUDIO_SPACE, audio.data),)
    refs = tuple(PayloadReference(b.reference_id) for b in bindings)
    (record,) = positive.conditioning.records
    metadata = (*record.extension_metadata, (_REFERENCES, refs))
    if prune_ratio:
        metadata = (*metadata, (_PRUNE, prune_ratio))
    updated = replace(record, extension_metadata=metadata)
    return make_conditioning_carrier(ConditioningSet((updated,)), (*positive.bindings, *bindings))


def _encode_pictures(
    clip: NativeClip, vae: Asset | None, prompt: str, frames: list[Any], has_audio: bool = False
) -> tuple[ConditioningCarrier, list[EncodedLatentTensor]]:
    if frames and vae is None:
        raise ValueError("MiniMax image references require a video VAE")
    tokens: list[int] = []
    images: list[tuple[int, int, int, memoryview[float]]] = []
    spans: list[tuple[int, int]] = []

    def vision(frame: Any) -> None:
        h, w, patches = _vision_patches(frame)
        start = len(tokens)
        images.append((start + 1, h, w, patches))
        tokens.extend([151652, *([151643] * (h * w // 4)), 151653])
        # The DiT treats both vision delimiters as part of the picture.
        spans.append((start, len(tokens)))

    videos = 0
    for number, frame in enumerate(frames, 1):
        if frame.ndim == 3:
            tokens.extend(clip.tokenize(f"<Picture {number}>: "))
            vision(frame)
            continue
        videos += 1
        tokens.extend(clip.tokenize(f"<Video {videos}>: "))
        # Qwen pairs samples at 2 fps from H3's 24 fps timeline.
        samples = frame[::12]
        for i in range(0, len(samples), 2):
            j = min(i + 1, len(samples) - 1)
            tokens.extend(clip.tokenize(f"<{(i + j) / 4:.1f} seconds>"))
            vision(_guide_values(samples[[i, j]]))
    if has_audio:
        tokens.extend(clip.tokenize("<Audio 1>: "))
    if prompt or not tokens:
        tokens.extend(clip.tokenize(prompt))
    if not frames:
        return _native_text(clip.encode_from_tokens_scheduled(tokens)), []
    assert vae is not None
    with native_pool.use_devices(1):
        encoded = _engine(clip.weights, "encoder").encode_images_buffer(
            tokens, list(_tags(len(tokens), tuple(spans))), images
        )
        images.clear()
        # Keep video references in RGB bytes until each VAE call.
        guides = [_encode_guide(vae, _guide_values(f) if f.ndim == 4 else f) for f in frames]
    binding = PayloadBinding("text", (1, *encoded.shape), "F32", _SPACE, encoded.tobytes())
    record = replace(
        _text_record(binding).records[0], extension_metadata=((_VISION, tuple(spans)),)
    )
    positive = make_conditioning_carrier(ConditioningSet((record,)), (binding,))
    return positive, guides


@dataclass(frozen=True)
class _Control:
    patch: Asset
    reference: PayloadReference
    strength: float
    start: float
    end: float
    # Frames, height and width of the sampled video latent the hint matches.
    latent: tuple[int, int, int]


@dataclass(frozen=True)
class _Model(NativeHandle):
    native_route = ROUTE

    weights: Asset
    devices: int
    # A curve-pruned base carries its timestep table instead of projection weights.
    curve_pruned: bool
    windows: dict[str, object] | None = None
    adapters: Adapters = ()
    controls: tuple[_Control, ...] = ()
    attention: str = "auto_exact"
    strategy: str = "auto"

    def with_execution_preferences(
        self, *, max_gpus: int | None, attention: str | None, strategy: str | None
    ) -> _Model:
        automatic_count = strategy is not None and max_gpus is None
        if strategy is None:
            strategy = self.strategy
        policy = self.attention
        if attention is not None:
            policy = "ck_int8" if attention == "comfy_kitchen_int8" else "auto_exact"
        # Resolve once so the reservation plan and sampler see the same ceiling.
        devices = self.devices if max_gpus is None and not automatic_count else 1
        if automatic_count or (max_gpus is not None and max_gpus > 1):
            visible = import_module("dinkster_runtime").cuda_visible_device_count()
            if visible >= 2:
                devices = visible if max_gpus is None else min(visible, max_gpus)
            elif not automatic_count:
                report_log(
                    "info", "Ignoring GPU split: the worker has fewer than two CUDA devices."
                )
        if devices == self.devices and policy == self.attention and strategy == self.strategy:
            return self
        return replace(self, devices=devices, attention=policy, strategy=strategy)

    def with_native_lora(self, asset: Asset, strength: float) -> _Model:
        if not math.isfinite(strength):
            raise ValueError("Expected a finite LoRA strength")
        patched = replace(self, adapters=(*self.adapters, (asset, strength)))
        # Reject a file the denoiser cannot use here, not when the sampler loads it.
        import_module("dinkster_runtime").host_demand(patched.host_weights())
        return patched

    def host_weights(self) -> tuple[dict[str, object], ...]:
        return (
            {
                "kind": "minimax_h3.diffusion",
                "path": self.weights.local_path(),
                "adapters": [asset.local_path() for asset, _ in self.adapters],
                "controls": [
                    {"path": c.patch.local_path(), "latent": c.latent} for c in self.controls
                ],
                "windowed": bool(self.windows),
            },
        )

    # Tells the engine that this handle plans its own invocations.
    _dinkster_reservation_plan = "native"

    def native_host_plan(self) -> HostPlan:
        return HostPlan(
            _key("diffusion", self.weights, self.adapters),
            self.host_weights(),
            devices=self.devices,
            checkpoint=_checkpoint(self.weights),
            sampling={
                "windows": self.windows,
                "strategy": self.strategy,
                "controlled": bool(self.controls),
            },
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
        positive: object,
        negative: object,
        seed: int,
        steps: int,
        cfg: float,
        sampler: str,
        progress: Callable[[int, int], None] | None = None,
    ) -> Mapping[str, object]:
        from .continuation import av_streams, prefix_lengths

        samples = latent["samples"]
        if latent.keys() - {"samples", "stream_metadata", "noise_mask"}:
            raise ValueError("Unsupported MiniMax H3 latent metadata")
        video, audio = av_streams(samples)
        prefix = None
        if "noise_mask" in latent:
            import numpy as np

            nv, na = prefix_lengths(latent["noise_mask"], video, audio)
            v = np.frombuffer(video.data, "f").reshape(video.shape)
            a = np.frombuffer(audio.data, "f").reshape(audio.shape)
            if v[:, :, nv:].any() or a[..., na:].any():
                raise ValueError("Expected an empty body after the MiniMax H3 prefix")
            prefix = (memoryview(v[:, :, :nv].copy()), memoryview(a[..., :na].copy()))
        elif any(x.data.count(0) != len(x.data) for x in (video, audio)):
            raise ValueError("Native MiniMax H3 sampling requires empty latents or a masked prefix")
        positive = _native_text(positive)
        pos, guides, pos_tags, pos_images, pos_audio, pos_prune = _conditioning(
            positive, video.shape, self.controls
        )
        if negative is None:
            if cfg != 1:
                raise ValueError("MiniMax H3 requires negative conditioning for CFG")
            neg, neg_tags, neg_images, neg_audio, neg_prune = None, b"", (), (), 0.0
        else:
            neg, negative_guides, neg_tags, neg_images, neg_audio, neg_prune = _conditioning(
                _native_text(negative), video.shape
            )
            if negative_guides:
                raise ValueError("MiniMax H3 frame guides require positive conditioning")
        if cfg == 1:
            neg_prune = 0.0
        # Unpruned requests omit the ratios, which keeps them valid on an older runtime.
        prune: dict[str, float] = {}
        if pos_prune or neg_prune:
            if not _runtime_takes_video_references():
                raise ValueError(
                    "The installed dinkster-runtime cannot prune MiniMax H3 references"
                )
            prune = {"positive_prune_ratio": pos_prune, "negative_prune_ratio": neg_prune}
        hints = {b.reference_id: b for b in positive.bindings if isinstance(b, PayloadBinding)}
        controls: list[tuple[Path, memoryview[float], float, float, float]] = []
        for control in self.controls:
            hint = hints[control.reference.id]
            if hint.shape != video.shape:
                raise ValueError("MiniMax control latents must match the sampled video shape")
            controls.append(
                (
                    control.patch.local_path(),
                    memoryview(hint.data).cast("f", hint.shape),
                    control.strength,
                    control.start,
                    control.end,
                )
            )
        active = planned_device_count()
        if active is None:
            active = import_module("dinkster_runtime").DinksterDiffusionSampler.sampling_ranks(
                self.devices,
                steps,
                cfg,
                self.windows,
                video.shape,
                audio.shape,
                strategy=self.strategy,
                controlled=bool(self.controls),
            )
        with native_pool.use_devices(active):
            engine = _engine(
                self.weights,
                "diffusion",
                active=active,
                adapters=self.adapters,
            )
            context = current_execution_context()

            def dispatched(count: int, split: str) -> None:
                label = {
                    "single": "single GPU",
                    "window": "context windows",
                    "guidance": "split CFG",
                    "sequence": "Ulysses",
                    "ring": "Ring attention (BF16 transfer)",
                    "ring_fp8": "Ring attention (FP8 transfer)",
                }[split]
                preference = ""
                if self.strategy in ("sequence", "ring", "ring_fp8") and split != self.strategy:
                    if self.windows:
                        reason = "context windows take precedence"
                    elif self.controls:
                        reason = "sequence splitting does not support control latents"
                    elif self.devices < 2:
                        reason = "only one GPU is available to this model"
                    elif active == 1:
                        reason = "no pair with bidirectional CUDA peer access was selected"
                    else:
                        reason = "CUDA peer access could not be enabled on the selected GPUs"
                    preference = f" (requested {self.strategy}: {reason})"
                elif self.strategy not in ("auto", split):
                    preference = f" (requested {self.strategy})"
                report_log(
                    "info",
                    f"Rust MiniMax H3: {sampler}, {count} of {self.devices} allowed GPUs, "
                    f"{label}{preference}, CFG {cfg:g}, attention policy {self.attention}.",
                    data={
                        "deviceOrdinals": list(range(count)),
                        "attentionPolicy": self.attention,
                        "preferredSplit": self.strategy,
                        "actualSplit": split,
                    },
                )

            outputs = engine.sample_av(
                pos,
                neg if cfg != 1 else None,
                granted_devices=active,
                attention=self.attention,
                strategy=self.strategy,
                prefix=prefix,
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
                controls=controls,
                positive_tags=pos_tags,
                negative_tags=neg_tags if cfg != 1 else b"",
                positive_images=pos_images,
                negative_images=neg_images if cfg != 1 else (),
                **prune,
                positive_audio=pos_audio,
                negative_audio=neg_audio if cfg != 1 else (),
                progress=progress,
                dispatch=dispatched,
                cancelled=context.cancelled if context is not None else None,
            )
        streams = tuple(
            (role, EncodedLatentTensor("float32", view.shape, view.tobytes()))
            for role, view in zip(samples.roles, outputs, strict=True)
        )
        return {**latent, "samples": EncodedMultiStreamLatent(streams)}


class ApplyMiniMaxH3ControlLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        listed = route_listed()
        return NodeSchema(
            node_type="dinkster.minimax.apply_h3_control_latent",
            display_name="Apply MiniMax H3 Fun Control Latent",
            category="model/conditioning/minimax",
            description="Guide with a MiniMax AV latent. Connect both outputs to KSampler.",
            # An install without the route keeps the node a graph already holds, says why
            # it cannot run there, and stops offering it for new graphs.
            search_visibility="normal" if listed else "hidden",
            body=(
                *(() if listed else route_notes("control_latent")),
                Input("model", MODEL),
                Input("positive", CONDITIONING),
                Input(
                    "patch", ASSET, widget=AssetWidget(kind="model/patch", accept=(".safetensors",))
                ),
                Input("hint", LATENT),
                Input(
                    "strength",
                    FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=10.0, step=0.01),
                ),
                Input(
                    "start_percent",
                    FLOAT,
                    default=0.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                ),
                Input(
                    "end_percent",
                    FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                ),
                Output("MODEL", MODEL),
                Output("positive", CONDITIONING),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        model: object,
        positive: object,
        patch: Asset,
        hint: Mapping[str, Any],
        strength: float = 1.0,
        start_percent: float = 0.0,
        end_percent: float = 1.0,
    ) -> Mapping[str, object]:
        from .continuation import av_streams

        if not isinstance(model, _Model):
            capability, instead = _RUST_ONLY["control_latent"]
            raise route_required(ROUTE, capability, f"This model was loaded in Python. {instead}")
        if not (0 <= strength <= 10 and 0 <= start_percent <= end_percent <= 1):
            raise ValueError("Invalid MiniMax control strength or interval")
        if strength == 0:
            return cls.outputs(MODEL=model, positive=positive)
        if not model.curve_pruned:
            raise ValueError("MiniMax Fun control requires a curve-pruned base with adaln_t_table")
        video, _ = av_streams(hint["samples"])
        positive = _native_text(positive)
        _conditioning(positive, video.shape, model.controls)
        # The graph owns the hint bytes. The resident model keeps only an asset
        # and the content reference, so removing a control releases its data.
        binding = PayloadBinding("control", video.shape, "F32", _FRAME_SPACE, video.data)
        (record,) = positive.conditioning.records
        metadata = dict(record.extension_metadata)
        metadata[_CONTROLS] = (*[c.reference for c in model.controls], PayloadReference("control"))
        updated = replace(record, extension_metadata=tuple(metadata.items()))
        result = make_conditioning_carrier(
            ConditioningSet((updated,)), (*positive.bindings, binding)
        )
        refs = dict(result.conditioning.records[0].extension_metadata)[_CONTROLS]
        assert isinstance(refs, tuple) and isinstance(refs[-1], PayloadReference)
        _, _, frames, height, width = video.shape
        control = _Control(
            patch, refs[-1], strength, start_percent, end_percent, (frames, height, width)
        )
        patched = replace(model, controls=(*model.controls, control))
        # Reject a patch the denoiser cannot use here, not when the sampler loads it.
        import_module("dinkster_runtime").host_demand(patched.host_weights())
        return cls.outputs(MODEL=patched, positive=result)


_VIDEO_DECODE = "dinkster.minimax.decode_h3_video"
_AUDIO_DECODE = "dinkster.minimax.decode_h3_audio"


def _decode_schema(video: bool) -> NodeSchema:
    return NodeSchema(
        node_type=_VIDEO_DECODE if video else _AUDIO_DECODE,
        display_name="Decode MiniMax H3 Video" if video else "Decode MiniMax H3 Audio",
        category="model/latent",
        body=(
            Input("samples", LATENT),
            Input(
                "native_vae", ASSET, widget=AssetWidget(kind="model/vae", accept=(".safetensors",))
            ),
            Output("IMAGE", IMAGE) if video else Output("AUDIO", AUDIO),
        ),
        occupies=("gpu",),
    )


@dataclass(frozen=True)
class NativeVAE(NativeHandle):
    native_route = ROUTE

    asset: Asset

    def plan_native_decode(
        self, invocation: InvocationView, role: Literal["video", "audio"]
    ) -> tuple[ReservationRequest, ...]:
        shapes = invocation.inputs["samples"].meta.get("stream_shapes")
        if not isinstance(shapes, Mapping) or role not in shapes:
            raise ValueError("Expected MiniMax H3 latent stream shapes")
        shape = cast("Mapping[str, list[int]]", shapes)[role]
        video = role == "video"
        if (
            len(shape) != (5 if video else 4)
            or any(type(n) is not int or n <= 0 for n in shape)
            or (tuple(shape[:2]) != (1, 24) if video else tuple(shape[:3]) != (1, 32, 2))
        ):
            raise ValueError("Invalid MiniMax H3 decoder latent shape")
        path = self.asset.local_path()
        weights: dict[str, object] = (
            {"kind": "minimax_h3.video_decoder", "path": path, "latent": shape[2:]}
            if video
            else {"kind": "minimax_h3.audio_decoder", "path": path, "steps": shape[3]}
        )
        return native_pool.requests(_key(role, self.asset), [weights])

    def decode_native(self, samples: Mapping[str, Any], role: Literal["video", "audio"]) -> Any:
        import numpy as np

        from .continuation import av_streams

        streams = samples["samples"]
        if isinstance(streams, MultiStreamLatent):
            # A sampler in the same worker can return live tensors. Transfer only
            # the requested stream, without serializing the entire AV latent.
            tensor = cast("MultiStreamLatent[Any]", streams).by_role(role)
            if hasattr(tensor, "detach"):
                tensor = tensor.detach().cpu().float().numpy()
            view = memoryview(np.ascontiguousarray(tensor, dtype=np.float32))
        else:
            video, audio = av_streams(streams)
            latent = video if role == "video" else audio
            view = memoryview(latent.data).cast("f", latent.shape)
        with native_pool.use_devices(1):
            engine = _engine(self.asset, role)
            data = np.asarray(engine.decode_buffer(view))
        if role == "video":
            return data[0]
        waveform = data.transpose(0, 2, 1)
        waveform /= max(1.0, 5.0 * waveform.std(ddof=1))
        return {"waveform": waveform, "sample_rate": samples.get("sample_rate", 32000)}


class DecodeMiniMaxH3Video(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _decode_schema(True)

    @classmethod
    def execute(cls, *, samples: Mapping[str, Any], native_vae: Asset) -> Mapping[str, object]:
        return cls.outputs(IMAGE=NativeVAE(native_vae).decode_native(samples, "video"))


class DecodeMiniMaxH3Audio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _decode_schema(False)

    @classmethod
    def execute(cls, *, samples: Mapping[str, Any], native_vae: Asset) -> Mapping[str, object]:
        return cls.outputs(AUDIO=NativeVAE(native_vae).decode_native(samples, "audio"))


def _load_model(model: Asset) -> _Model:
    path = model.local_path()

    def load() -> _Model:
        # Reading the layout also rejects a file that is not an H3 denoiser.
        layout = import_module("dinkster_runtime").host_demand(
            [{"kind": "minimax_h3.diffusion", "path": path}]
        )
        return _Model(model, 1, curve_pruned=not layout["schedule_total"])

    key = json.dumps(["minimax_h3", "model_handle", _grant(model)])
    return obtain_resident(key, load, ram_bytes=lambda _: 0)


def _load_clip(encoder: Asset, tokenizer: Asset | None) -> NativeClip:
    path = encoder.local_path()
    if tokenizer is not None:
        tokenizer.local_path()

    def load() -> NativeClip:
        # Reading the layout rejects a file that is not a Qwen3-VL encoder.
        import_module("dinkster_runtime").host_demand([{"kind": "qwen3_vl.text", "path": path}])
        return NativeClip(encoder, tokenizer)

    key = json.dumps(
        ["minimax_h3", "clip_handle", _grant(encoder), _grant(tokenizer) if tokenizer else None]
    )
    return obtain_resident(key, load, ram_bytes=lambda _: 0)


def load_h3(kind: str, asset: Asset) -> object | None:
    if kind not in ("vae", "diffusion", "text-encoder/minimax"):
        return None
    path = asset.local_path()
    if path.suffix.lower() != ".safetensors":
        return None
    with import_module("safetensors").safe_open(path, framework="numpy") as weights:
        keys = set(weights.keys())

        def matches(name: str, shape: list[int]) -> bool:
            return name in keys and weights.get_slice(name).get_shape() == shape

        if kind == "vae" and (
            matches("pre_block.attn.zero_k_bias", [2048])
            or (
                "decoder.transformer_blocks.0.scale1" in keys
                and matches("decoder.x_embedder.weight", [2048, 24])
            )
        ):
            return NativeVAE(asset)
        if (
            kind == "diffusion"
            and matches("video_patch_proj.weight", [5376, 96])
            and matches("audio_patch_proj.weight", [5376, 32])
        ):
            return _load_model(asset)
        if (
            kind == "text-encoder/minimax"
            and matches("model.layers.49.input_layernorm.weight", [5120])
            and "model.layers.50.input_layernorm.weight" not in keys
            and "visual.blocks.0.attn.proj.weight" in keys
        ):
            return _load_clip(asset, None)
    return None


class LoadNativeMiniMaxH3(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.minimax.load_native_h3",
            display_name="Load Native MiniMax H3",
            category="model/loaders",
            description="Use empty AV or a continuation, simple schedule and full denoise.",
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
        return cls.outputs(
            MODEL=apply_model_preferences(_load_model(model), max_gpus=devices),
            CLIP=_load_clip(encoder, tokenizer),
        )
