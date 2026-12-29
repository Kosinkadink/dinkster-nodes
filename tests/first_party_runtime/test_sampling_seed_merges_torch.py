"""A latent made from several latents keeps a sampling seed only when all of them share it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_api.v1 import Item, Members, Record  # noqa: E402
from dinkster_latent.latent import LatentComposite  # noqa: E402
from dinkster_latent.latent_advanced import CombineLatents, LatentConcat  # noqa: E402
from dinkster_latent.latent_operations import ReplaceVideoLatentFrames  # noqa: E402
from dinkster_latent.post_processing import BatchLatentsNode  # noqa: E402
from dinkster_latent.rebatch import RebatchLatents  # noqa: E402
from dinkster_ltx.ltx_av_latent import LTXVConcatAVLatent  # noqa: E402
from dinkster_minimax import MiniMaxH3Continue, MiniMaxH3Join  # noqa: E402
from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent  # noqa: E402

Latent = dict[str, Any]


def _picture(seed: object) -> Latent:
    latent: Latent = {"samples": torch.ones(1, 4, 2, 2)}
    if seed is not None:
        latent["sampling_noise_seed"] = seed
    return latent


def _video(seed: object, frames: int) -> Latent:
    return {**_picture(seed), "samples": torch.ones(1, 4, frames, 2, 2)}


def _combine(first: object, second: object) -> Latent:
    return CombineLatents.execute(
        samples1=_picture(first), samples2=_picture(second), how=Record("add", {})
    )["LATENT"]


def _concat(first: object, second: object) -> Latent:
    return LatentConcat.execute(samples1=_picture(first), samples2=_picture(second), dim="x")[
        "LATENT"
    ]


def _composite(first: object, second: object) -> Latent:
    destination = {**_picture(first), "downscale_ratio_spacial": 8}
    return LatentComposite.execute(samples_to=destination, samples_from=_picture(second))["LATENT"]


def _replace(first: object, second: object) -> Latent:
    return ReplaceVideoLatentFrames.execute(
        destination=_video(first, 3), source=_video(second, 1), index=1
    )["LATENT"]


def _batch(first: object, second: object) -> Latent:
    members = Members((Item("latent0", _picture(first)), Item("latent1", _picture(second))))
    return BatchLatentsNode.execute(latents=members)["LATENT"]


def _rebatch(first: object, second: object) -> Latent:
    (merged,) = RebatchLatents.execute(latents=[_picture(first), _picture(second)], batch_size=2)[
        "LATENT"
    ]
    return merged


def _audio_video(first: object, second: object) -> Latent:
    audio = {**_picture(second), "samples": torch.ones(1, 8, 5, 16)}
    return LTXVConcatAVLatent.execute(video_latent=_video(first, 3), audio_latent=audio)["LATENT"]


def _join(first: object, second: object) -> Latent:
    # A 22-frame clip and the 22-frame continuation of its last 5 frames.
    streams = EncodedMultiStreamLatent(
        tuple(
            (role, EncodedLatentTensor("float32", shape, np.zeros(shape, "f").tobytes()))
            for role, shape in (("video", (1, 24, 7, 2, 4)), ("audio", (1, 32, 2, 37)))
        )
    )
    source: Latent = {"samples": streams}
    clip = dict(MiniMaxH3Continue.execute(previous=source, length=22, overlap=5)["LATENT"])
    for latent, seed in ((source, first), (clip, second)):
        if seed is not None:
            latent["sampling_noise_seed"] = seed
    return MiniMaxH3Join.execute(previous=source, continuation=clip)["LATENT"]


@pytest.mark.parametrize(
    "merge", (_combine, _concat, _composite, _replace, _batch, _rebatch, _audio_video, _join)
)
@pytest.mark.parametrize(
    "first,second,kept",
    (
        (7, 7, 7),
        (0, 0, 0),
        (2**64 - 1, 2**64 - 1, 2**64 - 1),
        (7, 8, None),
        (8, 7, None),
        # One side was never sampled, so there is no one sampling to repeat with.
        (7, None, None),
        (None, 7, None),
        (None, None, None),
    ),
)
def test_merged_latent_keeps_only_a_seed_all_its_sources_share(
    merge: Callable[[object, object], Latent], first: object, second: object, kept: int | None
) -> None:
    result = merge(first, second)

    if kept is None:
        assert "sampling_noise_seed" not in result
    else:
        assert type(result["sampling_noise_seed"]) is int and result["sampling_noise_seed"] == kept


def test_rebatching_one_latent_keeps_its_seed_on_every_piece() -> None:
    source = {"samples": torch.ones(3, 4, 2, 2), "sampling_noise_seed": 7}

    pieces = RebatchLatents.execute(latents=[source], batch_size=2)["LATENT"]

    assert [piece["samples"].shape[0] for piece in pieces] == [2, 1]
    assert [piece["sampling_noise_seed"] for piece in pieces] == [7, 7]
