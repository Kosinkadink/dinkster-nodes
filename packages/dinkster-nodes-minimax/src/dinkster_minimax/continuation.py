"""MiniMax H3 temporal cuts start on a 17-frame boundary and end five frames later."""

from __future__ import annotations

import math
from collections.abc import Mapping

from dinkster_api.v1 import (
    CORE_INT,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
)
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent

from .minimax_h3_latent import av_latent, video_latent_frames


def av_streams(value: object) -> tuple[EncodedLatentTensor, EncodedLatentTensor]:
    if not isinstance(value, EncodedMultiStreamLatent) or value.roles != ("video", "audio"):
        raise ValueError("Expected MiniMax H3 video and audio")
    video, audio = (x for _, x in value.streams)
    if (
        not isinstance(video, EncodedLatentTensor)
        or not isinstance(audio, EncodedLatentTensor)
        or len(video.shape) != 5
        or video.shape[:2] != (1, 24)
        or len(audio.shape) != 4
        or audio.shape[:3] != (1, 32, 2)
        or any(
            x.dtype != "float32" or min(x.shape) < 1 or len(x.data) != math.prod(x.shape) * 4
            for x in (video, audio)
        )
    ):
        raise ValueError("Expected float32 MiniMax H3 video and stereo audio")
    return video, audio


def _frames(video: EncodedLatentTensor) -> int:
    blocks, tail = divmod(video.shape[2], 5)
    if tail != 2:
        raise ValueError("Expected a complete MiniMax H3 clip")
    return blocks * 17 + 5


def _ticks(frames: int) -> int:
    return round(frames * 40 / 24)


def _mask(shape: tuple[int, ...], count: int) -> EncodedLatentTensor:
    import numpy as np

    return EncodedLatentTensor(
        "float32", shape, (np.arange(math.prod(shape)) >= count).astype("f").tobytes()
    )


def prefix_lengths(
    mask: object, video: EncodedLatentTensor, audio: EncodedLatentTensor
) -> tuple[int, int]:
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

        v, a = av_streams(previous["samples"])
        old = _frames(v)
        if (
            a.shape[3] != _ticks(old)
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
        nv, na = video_latent_frames(overlap), _ticks(overlap)
        # Round the joined endpoint once. Rounding each clip independently drifts by ticks.
        vt, at = video_latent_frames(length), _ticks(old + length - overlap) - a.shape[3] + na
        video = np.zeros((1, 24, vt, h, w), dtype="f")
        audio = np.zeros((1, 32, 2, at), dtype="f")
        video[:, :, :nv] = np.frombuffer(v.data, "f").reshape(v.shape)[:, :, -nv:]
        audio[..., :na] = np.frombuffer(a.data, "f").reshape(a.shape)[..., -na:]
        streams = EncodedMultiStreamLatent(
            tuple(
                (role, EncodedLatentTensor("float32", x.shape, x.tobytes()))
                for role, x in (("video", video), ("audio", audio))
            )
        )
        latent = av_latent(streams, length)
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
                Input("continuation", _LATENT),
                Output("LATENT", _LATENT),
            ),
        )

    @classmethod
    def execute(
        cls, *, previous: Mapping[str, object], continuation: Mapping[str, object]
    ) -> Mapping[str, object]:
        import numpy as np

        v, a = av_streams(previous["samples"])
        cv, ca = av_streams(continuation["samples"])
        nv, na = prefix_lengths(continuation.get("noise_mask"), cv, ca)
        length = _frames(v) + _frames(cv) - (nv // 5 * 17 + 5)
        if (
            nv % 5 != 2
            or na != _ticks(nv // 5 * 17 + 5)
            or a.shape[3] + ca.shape[3] - na != _ticks(length)
            or v.shape[3:] != cv.shape[3:]
        ):
            raise ValueError("Continuation does not match the source clock or resolution")
        streams: list[tuple[str, EncodedLatentTensor]] = []
        for role, first, second, n, axis in (("video", v, cv, nv, 2), ("audio", a, ca, na, 3)):
            left = np.frombuffer(first.data, "f").reshape(first.shape)
            right = np.frombuffer(second.data, "f").reshape(second.shape)
            prefix, body = np.split(right, [n], axis=axis)
            if not np.array_equal(np.split(left, [-n], axis=axis)[1], prefix):
                raise ValueError("Continuation prefix differs from the previous clip")
            # Each channel has contiguous time spans. Freeze them directly in C order.
            shape = list(first.shape)
            shape[axis] += body.shape[axis]
            data = b"".join(
                memoryview(clip[index])
                for index in np.ndindex(first.shape[:axis])
                for clip in (left, body)
            )
            streams.append((role, EncodedLatentTensor("float32", tuple(shape), data)))
        latent = av_latent(EncodedMultiStreamLatent(tuple(streams)), length)
        return cls.outputs(LATENT=latent)
