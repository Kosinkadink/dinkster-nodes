"""MiniMax H3 temporal cuts start on a 17-frame boundary and end five frames later."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_INT,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
)
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.sampling_seed import merge_sampling_noise_seed
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent
from dinkster_values.latent_codec import tensor_record

from .minimax_h3_latent import av_latent, video_latent_frames


def _records(value: object) -> object:
    # The Torch sampler returns live tensors. Native sampling and stored latents use records.
    if type(value) is not MultiStreamLatent:
        return value
    live = cast("MultiStreamLatent[object]", value)
    return EncodedMultiStreamLatent(
        tuple((stream.role, tensor_record(stream.payload)) for stream in live.streams)
    )


def _av_payloads(value: object) -> tuple[Any, Any]:
    if not isinstance(value, (MultiStreamLatent, EncodedMultiStreamLatent)) or value.roles != (
        "video",
        "audio",
    ):
        raise ValueError("Expected MiniMax H3 video and audio")
    if isinstance(value, MultiStreamLatent):
        video, audio = (stream.payload for stream in cast(MultiStreamLatent[Any], value).streams)
    else:
        video, audio = value.streams[0][1], value.streams[1][1]
    video, audio = cast(Any, video), cast(Any, audio)
    if (
        any(not hasattr(x, "shape") or not hasattr(x, "dtype") for x in (video, audio))
        or len(video.shape) != 5
        or tuple(video.shape[:2]) != (1, 24)
        or len(audio.shape) != 4
        or tuple(audio.shape[:3]) != (1, 32, 2)
        or any(
            str(x.dtype).removeprefix("torch.") != "float32"
            or min(x.shape) < 1
            or (isinstance(x, EncodedLatentTensor) and len(x.data) != math.prod(x.shape) * 4)
            for x in (video, audio)
        )
    ):
        raise ValueError("Expected float32 MiniMax H3 video and stereo audio")
    return video, audio


def av_streams(value: object) -> tuple[EncodedLatentTensor, EncodedLatentTensor]:
    video, audio = _av_payloads(value)
    v, a = tensor_record(video), tensor_record(audio)
    if v is None or a is None:
        raise ValueError("Expected float32 MiniMax H3 video and stereo audio")
    return v, a


def _frames(video: Any) -> int:
    blocks, tail = divmod(video.shape[2], 5)
    if tail != 2:
        raise ValueError("Expected a complete MiniMax H3 clip")
    return blocks * 17 + 5


def _ticks(frames: int) -> int:
    return round(frames * 40 / 24)


def _video_facts(clip: Mapping[str, object]) -> Mapping[str, object]:
    metadata = cast(Mapping[str, object], clip.get("stream_metadata", {}))
    return cast(Mapping[str, object], metadata.get("video", {}))


def _endpoint(clip: Mapping[str, object], frames: int) -> int:
    end = _video_facts(clip).get("continuation_end", frames)
    if type(end) is not int or end < frames or (end - frames) % 17:
        raise ValueError("Invalid MiniMax continuation endpoint")
    return end


def _source(video: Any, audio: Any) -> str:
    """Name the frames and ticks a continuation locks.

    The Torch sampler returns a locked prefix about one float32 rounding step away from the
    values it was given; the native sampler returns it bit for bit. Sampled values therefore
    cannot name the prefix, and Join takes the overlap from the previous clip, never from
    the sampler's copy of it.
    """
    import numpy as np

    digest = hashlib.sha256()
    for part in (video, audio):
        digest.update(np.ascontiguousarray(part))
    return digest.hexdigest()


def _mask(shape: tuple[int, ...], count: int) -> EncodedLatentTensor:
    import numpy as np

    return EncodedLatentTensor(
        "float32", shape, (np.arange(math.prod(shape)) >= count).astype("f").tobytes()
    )


def prefix_lengths(mask: object, video: Any, audio: Any) -> tuple[int, int]:
    mask = _records(mask)
    if not isinstance(mask, EncodedMultiStreamLatent) or mask.roles != ("video", "audio"):
        raise ValueError("Expected MiniMax H3 continuation masks")
    counts: list[int] = []
    for (_, item), shape in zip(
        mask.streams, ((1, 1, video.shape[2], 1, 1), (1, 1, 1, audio.shape[3])), strict=True
    ):
        if (
            not isinstance(item, EncodedLatentTensor)
            or item.shape != shape
            or item.dtype != "float32"
        ):
            raise ValueError("Expected temporal prefix masks")
        count = next((i for i, x in enumerate(memoryview(item.data).cast("f")) if x), 0)
        if not count or item != _mask(shape, count):
            raise ValueError("Expected a locked prefix followed by an unlocked body")
        counts.append(count)
    return counts[0], counts[1]


class MiniMaxH3Continue(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.minimax.continue_h3",
            display_name="Continue MiniMax H3",
            category="model/latent/minimax",
            description="Start KSampler from a previous clip. Length includes the overlap.",
            body=(
                Input("previous", _LATENT),
                Input(
                    "length",
                    TypeExpr.concrete(CORE_INT),
                    default=124,
                    widget=NumberWidget(min=22, max=3600, step=17),
                ),
                Input(
                    "overlap",
                    TypeExpr.concrete(CORE_INT),
                    default=39,
                    widget=NumberWidget(min=5, max=3600, step=17),
                ),
                Output("LATENT", _LATENT),
            ),
        )

    @classmethod
    def execute(
        cls, *, previous: Mapping[str, object], length: int, overlap: int
    ) -> Mapping[str, object]:
        import numpy as np

        v, a = _av_payloads(previous["samples"])
        old = _frames(v)
        end = _endpoint(previous, old)
        if "noise_mask" in previous:
            pv, pa = prefix_lengths(previous["noise_mask"], v, a)
            start = end - old + (pv // 5 * 17 + 5)
            expected = _ticks(end) - _ticks(start) + pa
        else:
            expected = _ticks(old)
        if (
            a.shape[3] != expected
            or overlap < 5
            or overlap % 17 != 5
            or overlap > old
            or overlap >= length
        ):
            raise ValueError(
                "Use an aligned overlap fitting the previous clip and leaving new frames"
            )
        h, w = v.shape[3:]
        length += (5 - length) % 17
        nv = video_latent_frames(overlap)
        # A carried clip can have one tick more or less than a standalone clip.
        na = a.shape[3] if overlap == old else _ticks(overlap)
        # Round the joined endpoint once. Rounding each clip independently drifts by ticks.
        next_end = end + length - overlap
        vt, at = video_latent_frames(length), _ticks(next_end) - _ticks(end) + na
        video = np.zeros((1, 24, vt, h, w), dtype="f")
        audio = np.zeros((1, 32, 2, at), dtype="f")
        # Slice live tensors before moving to CPU and freezing their bytes.
        for source, target, tail in (
            (v, video[:, :, :nv], (slice(None), slice(None), slice(-nv, None))),
            (a, audio[..., :na], (Ellipsis, slice(-na, None))),
        ):
            if isinstance(source, EncodedLatentTensor):
                part = np.frombuffer(source.data, "f").reshape(source.shape)[tail]
            else:
                record = tensor_record(source[tail])
                if record is None:
                    raise ValueError("Expected float32 MiniMax H3 video and stereo audio")
                part = np.frombuffer(record.data, "f").reshape(record.shape)
            target[...] = part
        streams = EncodedMultiStreamLatent(
            tuple(
                (role, EncodedLatentTensor("float32", x.shape, x.tobytes()))
                for role, x in (("video", video), ("audio", audio))
            )
        )
        latent = av_latent(streams, length)
        facts = cast(dict[str, dict[str, object]], latent["stream_metadata"])["video"]
        facts["continuation_end"] = next_end
        facts["continuation_source"] = _source(video[:, :, :nv], audio[..., :na])
        latent["noise_mask"] = EncodedMultiStreamLatent(
            (("video", _mask((1, 1, vt, 1, 1), nv)), ("audio", _mask((1, 1, 1, at), na)))
        )
        return cls.outputs(LATENT=latent)


class MiniMaxH3Join(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.minimax.join_h3",
            display_name="Join MiniMax H3",
            category="model/latent/minimax",
            description="Append a sampled clip without repeating the video and audio overlap.",
            body=(
                Input("previous", _LATENT),
                Input("continuation", _LATENT, required=False),
                Input(
                    "continuations",
                    TypeExpr.list_of(_LATENT),
                    required=False,
                    tooltip="Gather KSampler outputs from Repeat. Set previous to the source.",
                ),
                Output("LATENT", _LATENT),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        previous: Mapping[str, object],
        continuation: Mapping[str, object] | None = None,
        continuations: Sequence[Mapping[str, object]] | None = None,
    ) -> Mapping[str, object]:
        import numpy as np

        if (continuation is None) == (continuations is None):
            raise ValueError("Connect one continuation or a list of continuations")
        clips = [continuation] if continuation is not None else continuations
        if not clips:
            return cls.outputs(LATENT=previous)
        v, a = av_streams(previous["samples"])
        length = _frames(v)
        if a.shape[3] != _ticks(length):
            raise ValueError("Start the join with the original video and audio")

        def array(x: EncodedLatentTensor) -> Any:
            return np.frombuffer(x.data, "f").reshape(x.shape)

        videos, audios = [array(v)], [array(a)]
        last_v, last_a = videos[0], audios[0]
        for clip in clips:
            cv, ca = av_streams(clip["samples"])
            nv, na = prefix_lengths(clip.get("noise_mask"), cv, ca)
            overlap = nv // 5 * 17 + 5
            end = length + _frames(cv) - overlap
            if (
                nv % 5 != 2
                or na != (last_a.shape[3] if nv == last_v.shape[2] else _ticks(overlap))
                or _ticks(length) + ca.shape[3] - na != _ticks(end)
                or v.shape[3:] != cv.shape[3:]
            ):
                raise ValueError("Continuation does not match the source clock or resolution")
            if _video_facts(clip).get("continuation_source") != _source(
                last_v[:, :, -nv:], last_a[..., -na:]
            ):
                raise ValueError("Continuation does not start from the previous clip")
            video, audio = array(cv), array(ca)
            videos.append(video[:, :, nv:])
            audios.append(audio[..., na:])
            last_v, last_a = video, audio
            length = end
        streams: list[tuple[str, EncodedLatentTensor]] = []
        for role, parts, axis in (("video", videos, 2), ("audio", audios, 3)):
            # Each channel has contiguous time spans. Freeze them directly in C order.
            shape = list(parts[0].shape)
            shape[axis] = sum(part.shape[axis] for part in parts)
            data = b"".join(
                memoryview(part[index]) for index in np.ndindex(*shape[:axis]) for part in parts
            )
            streams.append((role, EncodedLatentTensor("float32", tuple(shape), data)))
        latent = av_latent(EncodedMultiStreamLatent(tuple(streams)), length)
        merge_sampling_noise_seed(latent, (previous, *clips))
        return cls.outputs(LATENT=latent)
