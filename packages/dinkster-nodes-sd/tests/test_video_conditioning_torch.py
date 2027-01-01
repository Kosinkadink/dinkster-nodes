from __future__ import annotations

from types import SimpleNamespace

import torch
from dinkster_sd.video_conditioning import SVD_img2vid_Conditioning


class _Vae:
    def __init__(self) -> None:
        self.encoded: list[torch.Tensor] = []

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        self.encoded.append(pixels.clone())
        return torch.zeros(1, 4, 2, 2)


def test_svd_augmentation_noise_is_fresh_per_run_and_leaves_the_global_stream_alone() -> None:
    clip_vision = SimpleNamespace(
        encode_image=lambda image: SimpleNamespace(image_embeds=torch.zeros(1, 8))
    )
    image = torch.full((1, 16, 16, 3), 0.5)
    vae = _Vae()

    def run(level: float) -> torch.Tensor:
        SVD_img2vid_Conditioning.execute(
            clip_vision=clip_vision,
            init_image=image.numpy(),
            vae=vae,
            width=16,
            height=16,
            video_frames=2,
            motion_bucket_id=127,
            fps=6,
            augmentation_level=level,
        )
        return vae.encoded[-1]

    torch.manual_seed(5)
    before = torch.get_rng_state()
    first, second = run(0.25) - 0.5, run(0.25) - 0.5
    assert torch.equal(torch.get_rng_state(), before)
    # Two runs draw different noise, each of the requested strength.
    assert not torch.equal(first, second)
    for noise in (first, second):
        assert 0.2 < float(noise.std()) < 0.3
    assert torch.equal(run(0.0), torch.full((1, 16, 16, 3), 0.5))
    assert torch.equal(image, torch.full((1, 16, 16, 3), 0.5))
