"""Public CPU image dimension and rebatch behavior."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
)
from dinkster_latent.rebatch import RebatchImages, RebatchLatents


def test_rebatch_preserves_frame_order_and_latent_indices() -> None:
    first = torch.arange(2 * 3 * 5 * 3, dtype=torch.float32).reshape(2, 3, 5, 3)
    second = torch.full((1, 3, 5, 3), 123.0)
    images = RebatchImages.execute(images=[first, second], batch_size=2)["IMAGE"]
    assert len(images) == 2
    assert torch.equal(images[0], first)
    assert torch.equal(images[1], second)

    grey = torch.full((2, 3, 5, 1), 0.2)
    rgba = torch.tensor([0.3, 0.5, 0.7, 0.4]).expand(1, 3, 5, 4)
    images = RebatchImages.execute(images=[grey[:1], rgba, grey[1:]], batch_size=2)["IMAGE"]
    torch.testing.assert_close(images[0][0], torch.tensor([0.2, 0.2, 0.2, 1.0]).expand(3, 5, 4))
    torch.testing.assert_close(images[0][1:], rgba)
    torch.testing.assert_close(images[1], grey[1:])

    samples = torch.arange(3 * 4 * 2 * 5, dtype=torch.float32).reshape(3, 4, 2, 5)
    latents = RebatchLatents.execute(
        latents=[{"samples": samples, "batch_index": [8, 3, 11]}], batch_size=2
    )["LATENT"]
    assert [item["batch_index"] for item in latents] == [[8, 3], [11]]
    assert torch.equal(latents[0]["samples"], samples[:2])
    assert torch.equal(latents[1]["samples"], samples[2:])
    assert all("noise_mask" not in item for item in latents)

    mask = torch.full((1, 1, 2, 3), 0.25)
    masked = RebatchLatents.execute(
        latents=[{"samples": torch.zeros((2, 4, 2, 3)), "noise_mask": mask}], batch_size=2
    )["LATENT"]
    assert torch.equal(masked[0]["noise_mask"], mask.repeat(2, 1, 1, 1))
    assert mask.shape == (1, 1, 2, 3)

    unequal_masks = torch.tensor([0.25, 0.75]).reshape(2, 1, 1, 1).expand(2, 1, 2, 5)
    masked = RebatchLatents.execute(
        latents=[{"samples": samples, "noise_mask": unequal_masks, "batch_index": [8, 3, 11]}],
        batch_size=2,
    )["LATENT"]
    torch.testing.assert_close(masked[0]["noise_mask"], unequal_masks)
    torch.testing.assert_close(masked[1]["noise_mask"], unequal_masks[1:])
    assert [item["batch_index"] for item in masked] == [[8, 3], [11]]


def test_rebatch_keeps_joint_clips_and_masks_aligned_across_inputs() -> None:
    values = {
        "video": torch.arange(120.0).reshape(5, 2, 3, 2, 2),
        "audio": torch.arange(50.0).reshape(5, 2, 5) + 200,
    }
    originals = {role: value.clone() for role, value in values.items()}
    metadata = {
        "video": {"description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4, 4]}}},
        "audio": {"sample_rate": 44100},
    }
    for roles in (("video", "audio"), ("audio", "video")):
        for masked in (False, True):
            first = {
                "samples": MultiStreamLatent.from_pairs((role, values[role][:2]) for role in roles),
                "stream_metadata": metadata,
                "batch_index": [8, 3],
            }
            second = {
                "samples": MultiStreamLatent.from_pairs(
                    (role, values[role][2:]) for role in roles[::-1]
                ),
                "stream_metadata": metadata,
            }
            masks = {
                role: torch.full_like(value[2:3, :1], 0.25 if role == "video" else 0.75)
                for role, value in values.items()
            }
            if masked:
                second["noise_mask"] = MultiStreamLatent.from_pairs(masks.items())
            for size in (1, 3, 8):
                outputs = RebatchLatents.execute(latents=[first, second], batch_size=size)["LATENT"]
                assert [len(item["batch_index"]) for item in outputs] == (
                    [1] * 5 if size == 1 else [3, 2] if size == 3 else [5]
                )
                assert [index for item in outputs for index in item["batch_index"]] == [
                    8,
                    3,
                    2,
                    3,
                    4,
                ]
                for role in roles:
                    torch.testing.assert_close(
                        torch.cat([item["samples"].by_role(role) for item in outputs]), values[role]
                    )
                    if masked:
                        expected = torch.cat(
                            [
                                torch.ones_like(values[role][:2, :1]),
                                masks[role].expand(3, *masks[role].shape[1:]),
                            ]
                        )
                        actual = torch.cat(
                            [
                                item["noise_mask"].by_role(role)
                                if "noise_mask" in item
                                else torch.ones_like(item["samples"].by_role(role)[:, :1])
                                for item in outputs
                            ]
                        )
                        torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(values[role], originals[role], atol=0, rtol=0)
                assert all(item["stream_metadata"] == metadata for item in outputs)
                if not masked:
                    assert all("noise_mask" not in item for item in outputs)
            changed = {**second, "stream_metadata": {**metadata, "audio": {"sample_rate": 48000}}}
            outputs = RebatchLatents.execute(latents=[first, changed], batch_size=8)["LATENT"]
            assert [len(item["batch_index"]) for item in outputs] == [2, 3]
            assert outputs[0]["stream_metadata"]["audio"]["sample_rate"] == 44100
            assert outputs[1]["stream_metadata"]["audio"]["sample_rate"] == 48000
            changed = {
                **second,
                "samples": second["samples"].replace("audio", values["audio"][2:, :, :4]),
            }
            if masked:
                changed["noise_mask"] = second["noise_mask"].replace(
                    "audio", masks["audio"][..., :4]
                )
            outputs = RebatchLatents.execute(latents=[first, changed], batch_size=8)["LATENT"]
            assert [len(item["batch_index"]) for item in outputs] == [2, 3]
            assert outputs[1]["samples"].by_role("audio").shape[-1] == 4
            temporal = {
                **metadata,
                "video": {
                    "description": {"kind": "video", "temporal": {"axis": 0, "sizes": [1, 4]}}
                },
            }
            with pytest.raises(ValueError, match="stores time in its batch axis"):
                RebatchLatents.execute(
                    latents=[{**first, "stream_metadata": temporal}], batch_size=1
                )
            assert first["batch_index"] == [8, 3]

    video_mask = torch.ones((1, 1, 1, 64, 128), dtype=torch.float16)
    video_mask.flatten()[7] = 0
    joint = {
        "samples": MultiStreamLatent.from_pairs(
            (
                ("video", torch.zeros(1, 2, 1, 64, 128, dtype=torch.float16)),
                ("audio", torch.zeros(1, 2, 3, dtype=torch.float16)),
            )
        ),
        "noise_mask": MultiStreamLatent.from_pairs(
            (
                ("video", video_mask),
                ("audio", torch.ones(1, 1, 3, dtype=torch.float16)),
            )
        ),
    }
    result = RebatchLatents.execute(latents=[joint], batch_size=1)["LATENT"][0]
    torch.testing.assert_close(result["noise_mask"].by_role("video"), video_mask, atol=0, rtol=0)


class DimensionSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "image-dimension-fixture.source",
            body=(
                Input("video", TypeExpr.concrete(CORE_BOOLEAN)),
                Output("image", TypeExpr.concrete(IMAGE_TYPE)),
                Output("latent", TypeExpr.concrete(LATENT_TYPE)),
            ),
        )

    @classmethod
    def execute(cls, *, video: bool) -> Any:
        return cls.outputs(
            image=torch.zeros((2, 3, 7, 4)),
            latent={"samples": torch.zeros((3, 4, 5, 6, 9) if video else (3, 4, 6, 9))},
        )


class RebatchSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rebatch-fixture.source",
            body=(
                Output("images", TypeExpr.list_of(TypeExpr.concrete(IMAGE_TYPE))),
                Output("latents", TypeExpr.list_of(TypeExpr.concrete(LATENT_TYPE))),
                Output("sizes", TypeExpr.list_of(TypeExpr.concrete(CORE_INT))),
            ),
        )

    @classmethod
    def execute(cls) -> Any:
        return cls.outputs(
            images=[torch.zeros((1, 3, 7, 3)), torch.ones((2, 3, 7, 3))],
            latents=[
                {
                    "samples": torch.zeros((1, 4, 2, 5)),
                    "batch_index": [8],
                },
                {
                    "samples": torch.ones((2, 4, 2, 5)),
                    "batch_index": [3, 11],
                },
            ],
            sizes=[2, 1],
        )
