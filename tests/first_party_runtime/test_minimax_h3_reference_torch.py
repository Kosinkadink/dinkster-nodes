"""MiniMax H3 reference prompt items from the reference groups."""

from __future__ import annotations

from typing import Any

import dinkster_model_families.minimax.minimax_h3_reference as reference_module
import numpy as np
import pytest
import torch
from dinkster_api.v1 import Item, Members, Record, assemble_video
from dinkster_core.latent.image_dimensions import GetLatentSize
from dinkster_model_families.minimax.image_conditioning import MiniMaxH3ImageConditioning
from dinkster_model_families.minimax.minimax_h3_reference import MiniMaxH3ReferenceToVideo


class _Clip:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def tokenize(
        self,
        prompt: str,
        *,
        minimax_ref_items: list[dict[str, Any]] | None = None,
        **_kwargs: Any,
    ) -> str:
        self.items = minimax_ref_items or []
        return prompt

    def encode_from_tokens_scheduled(self, tokens: str) -> list[list[object]]:
        return [[tokens, {}]]


def test_reference_videos_pair_with_soundtracks_by_position() -> None:
    class VideoVae:
        def encode(self, pixels: torch.Tensor) -> torch.Tensor:
            count, height, width, channels = pixels.shape
            assert (count, channels) == (5, 3)
            return torch.zeros(1, 24, 2, height // 16, width // 16)

    clip = _Clip()
    soundtrack = {"waveform": torch.zeros(1, 1, 8), "sample_rate": 8}
    result: Any = MiniMaxH3ReferenceToVideo.execute(
        clip=clip,
        vae=VideoVae(),
        prompt="p",
        width=64,
        height=64,
        length=5,
        ref_images=Members(()),
        ref_videos=Members(
            (
                Item("ref_video_1", torch.rand(5, 32, 32, 3)),
                # ComfyUI rounds the canvas before comparing its area to the source.
                Item("ref_video_0", torch.zeros(1, 1, 1, 3).expand(5, 712, 1424, 3)),
            )
        ),
        # The soundtrack's key names the second video, but its position is the first.
        ref_video_audios=Members((Item("ref_video_audio_0", soundtrack),)),
        ref_audios=Members(()),
    )
    assert [item["type"] for item in clip.items] == ["audio", "video", "video"]
    assert tuple(clip.items[1]["data"].shape[1:3]) == (32, 32)
    blocks = result["positive"][0][1]["minimax_refs"]
    assert [(b["latent_h"], b["latent_w"]) for b in blocks] == [(2, 2), (44, 90)]


@pytest.mark.parametrize(
    ("available", "hold", "expected"), [(157, False, 141), (157, True, 158), (40, True, 158)]
)
def test_short_reference_tail_is_held_only_when_requested(
    available: int, hold: bool, expected: int
) -> None:
    class VideoVae:
        def encode(self, pixels: torch.Tensor) -> torch.Tensor:
            labels = (pixels[:, 0, 0, 0] * 255).round().int().tolist()
            assert labels == [min(i, available - 1) for i in range(expected)]
            return torch.zeros(1, 24, 2 + 5 * ((expected - 5) // 17), 2, 2)

    class AudioVae:
        def encode(self, samples: torch.Tensor) -> torch.Tensor:
            assert samples.shape == (1, 3200, 2)
            return torch.zeros(1, 32, 2, 4)

    frames = np.zeros((available, 32, 32, 3), dtype=np.uint8)
    frames[:, :, :, 0] = np.arange(available)[:, None, None]
    audio = {"waveform": torch.zeros(1, 2, 3200), "sample_rate": 32000}
    result: Any = MiniMaxH3ReferenceToVideo.execute(
        clip=_Clip(),
        vae=VideoVae(),
        audio_vae=AudioVae(),
        prompt="p",
        width=32,
        height=32,
        length=158,
        reference_optimization=Record("CodecOPSD", {"prune_ratio": 0.7}),
        ref_images=Members(()),
        ref_audios=Members(()),
        ref_videos=Members((Item("ref_video_0", assemble_video(frames, fps=24)),)),
        ref_video_audios=Members((Item("ref_video_audio_0", audio),)),
        **({"hold_last_frame": True} if hold else {}),
    )
    block = result["positive"][0][1]["minimax_refs"][0]
    assert (block["kind"], block["sparse_prune_ratio"]) == ("video_audio", 0.7)


def test_reference_optimization_marks_video_blocks_only_when_chosen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded: list[torch.Tensor] = []

    class Vae:
        def encode(self, pixels: torch.Tensor) -> torch.Tensor:
            encoded.append(pixels)
            count, height, width, _ = pixels.shape
            return torch.zeros(1, 24, 1 + (count - 1) // 4, height // 16, width // 16)

    frames = np.zeros((5, 32, 64, 3), dtype=np.uint8)
    frames[2] = 255
    frames[3, :16] = 128

    def blocks(optimization: Record | None, video: object | None) -> list[dict[str, Any]]:
        result: Any = MiniMaxH3ReferenceToVideo.execute(
            clip=_Clip(),
            vae=Vae(),
            prompt="p",
            width=64,
            height=64,
            length=5,
            reference_optimization=optimization,
            ref_images=Members((Item("ref_image_0", torch.rand(1, 32, 32, 3)),)),
            ref_videos=Members(() if video is None else (Item("ref_video_0", video),)),
            ref_video_audios=Members(()),
            ref_audios=Members(()),
        )
        return result["positive"][0][1]["minimax_refs"]

    images = torch.from_numpy(frames).to(torch.float32) / 255.0
    for optimization in (None, Record("none", {})):
        plain = blocks(optimization, images)
        assert [b["kind"] for b in plain] == ["image", "video"]
        assert all("sparse_prune_ratio" not in b for b in plain)

    chosen = Record("CodecOPSD", {"prune_ratio": 0.7})
    # A library without the selector would sample every row without saying so.
    monkeypatch.setattr(reference_module, "find_spec", lambda name: None)
    with pytest.raises(ValueError, match="cannot prune"):
        blocks(chosen, images)
    # Pictures are never pruned, so the choice alone does not need the selector.
    assert [b["kind"] for b in blocks(chosen, None)] == ["image"]
    monkeypatch.setattr(reference_module, "find_spec", lambda name: object())
    encoded.clear()
    from_images = blocks(chosen, images)
    from_video = blocks(chosen, assemble_video(frames))
    for pruned in (from_images, from_video):
        assert [b.get("sparse_prune_ratio") for b in pruned] == [None, 0.7]
    # An IMAGE batch and a VIDEO value of the same frames reach the VAE as the same pixels.
    assert torch.equal(encoded[1], encoded[3])
    assert blocks(Record("CodecOPSD", {"prune_ratio": 0.0}), images)[1].keys() == plain[1].keys()


def test_image_conditioning_reports_a_picture_without_an_info_vae() -> None:
    for width, height, expected_width in ((48, 32, 48), (32, 80, 32), (0, 96, 2048)):
        latent = MiniMaxH3ImageConditioning.execute(
            clip=_Clip(), prompt="a picture", width=width, height=height
        )["LATENT"]
        info = GetLatentSize.execute(latent=latent)
        assert info == {
            "width": expected_width // 16,
            "height": height // 16,
            "frames": 1,
            "is_video": False,
            "batch_size": 1,
            "channels": 24,
            "pixel_width": expected_width,
            "pixel_height": height,
            "picture_frames": 1,
        }
        assert torch.equal(
            latent["samples"], torch.zeros(1, 24, 1, height // 16, expected_width // 16)
        )
