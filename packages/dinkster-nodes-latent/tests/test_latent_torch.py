"""Latent operations give the same values through core workflow replacement."""

from __future__ import annotations

from math import prod
from pathlib import Path
from typing import Any

import pytest
import torch
from dinkster_api.v1 import (
    ABSENT,
    Item,
    Members,
    MultiStreamLatent,
    Record,
    initialize_inference_process,
)
from dinkster_graph import Graph, GraphNode
from dinkster_graph.migrate import migrate_node_replacements
from dinkster_latent.audio_latent import GetAudioLatentSize
from dinkster_latent.image_dimensions import GetLatentSize
from dinkster_latent.latent import (
    LatentComposite,
    LatentCrop,
    PickFromLatentBatch,
    RepeatLatentBatch,
    ResizeLatent,
    SetLatentNoiseMask,
    SplitLatentBatch,
    TransformLatent,
)
from dinkster_latent.latent_advanced import (
    CombineLatents,
    LatentBatchSeedBehavior,
    LatentConcat,
    LatentCut,
    LatentMultiply,
)
from dinkster_latent.latent_operations import (
    LatentApplyOperation,
    LatentApplyOperationCFG,
    LatentOperationBlend,
    LatentOperationSharpen,
    LatentOperationTonemapReinhard,
)
from dinkster_latent.post_processing import BatchLatentsNode
from dinkster_latent.video_latent_ops import NormalizeVideoLatentStart, TrimVideoLatent
from dinkster_pack_helpers.sampling_boundary import sampling_model_options, to_public, to_runtime
from dinkster_schema.nest import nest_inputs
from safetensors.torch import load_file


def _core(node: Any, source: str, /, **inputs: Any) -> Any:
    schema = node.schema()
    graph = migrate_node_replacements(
        Graph({"node": GraphNode(source, inputs)}), {schema.node_type: schema}
    )
    migrated = graph.nodes["node"]
    return node.execute(
        **nest_inputs(schema.body, migrated.inputs, migrated.output_members, migrated.slot_variants)
    )["LATENT"]


def test_multiply_scales_each_named_stream_without_changing_attachments() -> None:
    values = {
        "video": torch.tensor([-2.0, 4.0, 8.0, -12.0]).reshape(1, 1, 2, 1, 2),
        "audio": torch.tensor([3.0, -6.0, 9.0]).reshape(1, 1, 3),
    }
    originals = {role: value.clone() for role, value in values.items()}
    metadata = {"video": {"description": {"kind": "video"}}, "audio": {"sample_rate": 44100}}
    mask = MultiStreamLatent.from_pairs((role, value.abs()) for role, value in values.items())
    for multiplier, expected in (
        (-0.5, {"video": [1.0, -2.0, -4.0, 6.0], "audio": [-1.5, 3.0, -4.5]}),
        (0.0, {"video": [0.0, 0.0, 0.0, 0.0], "audio": [0.0, 0.0, 0.0]}),
    ):
        for roles in (("video", "audio"), ("audio", "video"), ("video",)):
            streams = MultiStreamLatent.from_pairs((role, values[role]) for role in roles)
            source = {
                "samples": streams,
                "noise_mask": mask,
                "stream_metadata": metadata,
                "batch_index": [7],
            }
            result = _core(LatentMultiply, "LatentMultiply", samples=source, multiplier=multiplier)
            assert result["samples"].roles == roles
            for role in roles:
                torch.testing.assert_close(
                    result["samples"].by_role(role).flatten(), torch.tensor(expected[role])
                )
                torch.testing.assert_close(values[role], originals[role], atol=0, rtol=0)
            assert result["noise_mask"] is mask
            assert result["stream_metadata"] is metadata
            assert result["batch_index"] == [7]
        plain = _core(
            LatentMultiply,
            "LatentMultiply",
            samples={"samples": values["video"]},
            multiplier=multiplier,
        )
        torch.testing.assert_close(plain["samples"].flatten(), torch.tensor(expected["video"]))


def test_audio_size_selects_named_audio_independently_of_stream_order() -> None:
    video = torch.zeros(2, 16, 3, 8, 12)
    for audio, channels in ((torch.zeros(2, 4, 7), 1), (torch.zeros(2, 4, 3, 11), 3)):
        expected = {
            "length": 7 if channels == 1 else 11,
            "audio_channels": channels,
            "batch_size": 2,
        }
        for roles in (("video", "audio"), ("audio", "video"), ("audio",)):
            streams = MultiStreamLatent.from_pairs(
                (role, {"video": video, "audio": audio}[role]) for role in roles
            )
            assert GetAudioLatentSize.execute(latent={"samples": streams}) == expected
        assert GetAudioLatentSize.execute(latent={"samples": audio}) == expected
        assert (
            GetAudioLatentSize.execute(
                latent={
                    "samples": to_runtime(
                        MultiStreamLatent.from_pairs((("video", video), ("audio", audio)))
                    )
                }
            )
            == expected
        )
    with pytest.raises(ValueError, match="needs an audio stream"):
        GetAudioLatentSize.execute(
            latent={"samples": MultiStreamLatent.from_pairs((("video", video),))}
        )


def test_seed_behavior_fixes_joint_clip_indexes_without_changing_streams() -> None:
    video = torch.arange(36.0).reshape(3, 1, 2, 2, 3)
    audio = torch.arange(15.0).reshape(3, 1, 5)
    values = {"video": video, "audio": audio}
    for roles in (("video", "audio"), ("audio", "video"), ("audio",)):
        streams = MultiStreamLatent.from_pairs((role, values[role]) for role in roles)
        masks = streams.map(torch.ones_like)
        metadata = {role: {"tag": role} for role in roles}
        for indexes in (None, [7, 3, 11]):
            source = {"samples": streams, "noise_mask": masks, "stream_metadata": metadata}
            if indexes is not None:
                source["batch_index"] = indexes
            for behavior in ("fixed", "random"):
                result = _core(
                    LatentBatchSeedBehavior,
                    "LatentBatchSeedBehavior",
                    samples=source,
                    seed_behavior=behavior,
                )
                if behavior == "fixed":
                    assert result["batch_index"] == ([7, 7, 7] if indexes else [0, 0, 0])
                else:
                    assert "batch_index" not in result
                assert result["samples"] is streams
                assert result["noise_mask"] is masks
                assert result["stream_metadata"] is metadata
                assert source.get("batch_index") == indexes
    plain = LatentBatchSeedBehavior.execute(
        samples={"samples": video, "batch_index": [7, 3, 11]}, seed_behavior="fixed"
    )["LATENT"]
    assert plain["batch_index"] == [7, 7, 7]
    with pytest.raises(ValueError, match="matching clip counts"):
        LatentBatchSeedBehavior.execute(
            samples={
                "samples": MultiStreamLatent.from_pairs((("video", video), ("audio", audio[:1])))
            },
            seed_behavior="fixed",
        )


def test_repeat_duplicates_whole_joint_clips_and_their_masks() -> None:
    video = torch.arange(24.0).reshape(2, 2, 3, 1, 2)
    audio = torch.tensor([2.0, 7.0, 11.0, 19.0, 23.0, 31.0]).reshape(2, 1, 3)
    metadata = {
        "video": {"description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4, 4]}}},
        "audio": {"description": {"kind": "audio"}, "sample_rate": 44100},
    }
    for roles in (("video", "audio"), ("audio", "video")):
        values = {"video": video, "audio": audio}
        streams = MultiStreamLatent.from_pairs((role, values[role]) for role in roles)
        for amount, indices in ((1, [0, 1]), (3, [0, 1, 0, 1, 0, 1])):
            for mask_count in (0, 1, 2):
                source = {
                    "samples": streams,
                    "stream_metadata": metadata,
                    "batch_index": [4, 9],
                }
                masks = {
                    "video": torch.tensor([0.25, 0.75]).reshape(2, 1, 1, 1, 1),
                    "audio": torch.tensor([0.2, 0.8]).reshape(2, 1, 1),
                }
                if mask_count:
                    source["noise_mask"] = MultiStreamLatent.from_pairs(
                        (role, masks[role][:mask_count]) for role in roles[::-1]
                    )
                result = _core(
                    RepeatLatentBatch, "RepeatLatentBatch", samples=source, amount=amount
                )
                assert result["samples"].roles == roles
                for role in roles:
                    torch.testing.assert_close(
                        result["samples"].by_role(role), values[role][indices]
                    )
                    if mask_count:
                        expected = masks[role][indices] if mask_count == 2 else masks[role][:1]
                        torch.testing.assert_close(result["noise_mask"].by_role(role), expected)
                        torch.testing.assert_close(
                            source["noise_mask"].by_role(role), masks[role][:mask_count]
                        )
                    torch.testing.assert_close(streams.by_role(role), values[role])
                assert result["stream_metadata"] == metadata
                assert source["batch_index"] == [4, 9]
                assert result["batch_index"] == ([4, 9] if amount == 1 else [4, 9, 10, 15, 16, 21])
                assert ("noise_mask" in result) == bool(mask_count)
                if mask_count:
                    assert result["noise_mask"].roles == roles[::-1]


def test_resize_uses_pixels_only_when_known_and_imports_both_upscalers() -> None:
    values = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 4)
    result = _core(
        ResizeLatent,
        "LatentUpscaleBy",
        samples={"samples": values},
        upscale_method="nearest-exact",
        scale_by=2,
    )
    torch.testing.assert_close(
        result["samples"], values.repeat_interleave(2, -2).repeat_interleave(2, -1)
    )
    latent = {"samples": values, "downscale_ratio_spacial": 16}
    result = _core(
        ResizeLatent,
        "LatentUpscale",
        samples=latent,
        width=32,
        height=16,
        upscale_method="nearest-exact",
        crop="disabled",
    )
    torch.testing.assert_close(result["samples"], torch.tensor([[[[5.0, 7.0]]]]))
    with pytest.raises(ValueError, match="Connect a VAE"):
        ResizeLatent.execute(
            samples={"samples": values}, to=Record("size", {"width": 32, "height": 16})
        )

    for axis in (0, 2):
        shape = (3, 2, 2, 8) if axis == 0 else (1, 2, 3, 2, 8)
        values = torch.arange(prod(shape)).reshape(shape).float()
        mask = values[:, :1] / 128
        lower_rank = mask[:, 0] if axis == 0 else mask[:, :, 0]
        description = {"kind": "video", "temporal": {"axis": axis, "sizes": [1, 4, 4]}}
        target = Record("size", {"width": 32, "height": 16})
        for attached, expected in (
            (mask, mask[..., 2:6]),
            (lower_rank, lower_rank[..., 2:6]),
            (mask.repeat_interleave(2, -2).repeat_interleave(2, -1), mask[..., 2:6]),
            (mask[..., :1, :], mask[..., :1, 2:6].expand(*mask.shape[:-2], 2, 4)),
            (mask[..., :, :1], mask[..., :, :1].expand(*mask.shape[:-2], 2, 4)),
            (mask[..., :1, :1], mask[..., :1, :1]),
        ):
            original_mask = attached.clone()
            latent = {
                "samples": values,
                "noise_mask": attached,
                "description": description,
                "downscale_ratio_spacial": 8,
            }
            resized = ResizeLatent.execute(samples=latent, to=target, crop="center")["LATENT"]
            torch.testing.assert_close(resized["samples"], values[..., 2:6], rtol=0, atol=0)
            torch.testing.assert_close(resized["noise_mask"], expected, rtol=0, atol=0)
            assert resized["description"] == description
            torch.testing.assert_close(attached, original_mask, rtol=0, atol=0)
            torch.testing.assert_close(values, torch.arange(prod(shape)).reshape(shape).float())
            plain = ResizeLatent.execute(samples=latent, to=target)["LATENT"]
            assert plain["noise_mask"] is attached
        smaller = ResizeLatent.execute(
            samples={
                "samples": values,
                "noise_mask": mask,
                "description": description,
                "downscale_ratio_spacial": 8,
            },
            to=Record("size", {"width": 16, "height": 8}),
            crop="center",
        )["LATENT"]
        pooled = torch.nn.functional.avg_pool2d(mask[..., 2:6].reshape(-1, 1, 2, 4), 2)
        torch.testing.assert_close(
            smaller["noise_mask"], pooled.reshape(*mask.shape[:-2], 1, 2), rtol=0, atol=0
        )
        for metadata in ({}, {"description": {"kind": "picture"}}):
            latent = {
                "samples": values,
                "noise_mask": mask,
                "downscale_ratio_spacial": 8,
                **metadata,
            }
            resized = ResizeLatent.execute(samples=latent, to=target, crop="center")["LATENT"]
            assert resized["noise_mask"] is mask
        unmasked = ResizeLatent.execute(
            samples={"samples": values, "description": description, "downscale_ratio_spacial": 8},
            to=target,
            crop="center",
        )["LATENT"]
        assert "noise_mask" not in unmasked

    values = torch.arange(15).reshape(1, 1, 3, 5).float()
    resized = ResizeLatent.execute(
        samples={
            "samples": values,
            "noise_mask": values / 32,
            "description": {"kind": "video", "temporal": {"axis": 0, "sizes": [1]}},
            "downscale_ratio_spacial": 8,
        },
        to=Record("size", {"width": 32, "height": 24}),
        crop="center",
    )["LATENT"]
    expected = torch.tensor([1.0, 1.625, 2.375, 3.0]) + torch.tensor([0.0, 5.0, 10.0])[:, None]
    torch.testing.assert_close(
        resized["noise_mask"], expected.reshape(1, 1, 3, 4) / 32, rtol=0, atol=0
    )


def test_av_resize_and_crop_keep_sound_and_role_metadata() -> None:
    video = torch.arange(16).reshape(1, 1, 2, 2, 4).float()
    audio = torch.arange(70).reshape(1, 2, 35).float()
    metadata = {
        "video": {
            "description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4]}},
            "downscale_ratio_spacial": 8,
            "batch_index": [3],
            "note": "keep video metadata",
        },
        "audio": {"description": {"kind": "audio"}, "sample_rate": 44100, "batch_index": [7]},
    }
    for roles in (("audio", "video"), ("video", "audio")):
        streams = MultiStreamLatent.from_pairs(
            (role, {"audio": audio, "video": video}[role]) for role in roles
        )
        masks = MultiStreamLatent.from_pairs(
            (role, {"audio": audio / 70, "video": video / 16}[role]) for role in roles
        )
        for attached in ({}, {"noise_mask": masks}):
            source = {
                "samples": streams,
                "stream_metadata": metadata,
                "batch_index": [9],
                **attached,
            }
            for node, inputs, expected in (
                (
                    ResizeLatent,
                    {"to": Record("size", {"width": 16, "height": 16}), "crop": "center"},
                    torch.tensor([1.0, 2.0, 5.0, 6.0, 9.0, 10.0, 13.0, 14.0]).reshape(
                        1, 1, 2, 2, 2
                    ),
                ),
                (
                    LatentCrop,
                    {"width": 16, "height": 8, "x": 8, "y": 8},
                    torch.tensor([5.0, 6.0, 13.0, 14.0]).reshape(1, 1, 2, 1, 2),
                ),
            ):
                result = node.execute(samples=source, **inputs)["LATENT"]
                assert result["samples"].roles == roles
                torch.testing.assert_close(
                    result["samples"].by_role("video"), expected, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    result["samples"].by_role("audio"), audio, atol=0, rtol=0
                )
                if attached:
                    torch.testing.assert_close(result["noise_mask"].by_role("video"), expected / 16)
                    torch.testing.assert_close(result["noise_mask"].by_role("audio"), audio / 70)
                else:
                    assert "noise_mask" not in result
                assert result["stream_metadata"] == metadata
                assert result["batch_index"] == [9]
                assert GetLatentSize.execute(latent=result)["picture_frames"] == 5
            torch.testing.assert_close(streams.by_role("video"), video, atol=0, rtol=0)


def test_split_preserves_matching_tensors_and_leaves_other_metadata_unchanged() -> None:
    latent = {
        "samples": torch.arange(120, dtype=torch.float32).reshape(5, 4, 2, 3),
        "noise_mask": torch.tensor([0.2, 0.7]).reshape(2, 1, 1),
        "per_frame": torch.tensor([2, 5, 9, 14, 20]),
        "batch_index": [9, 3, 12, 5, 8],
        "scale": 8,
    }
    for position, cut in ((0, 0), (-1, 4), (2, 2), (9, 5), (-9, 0)):
        result = SplitLatentBatch.execute(batch=latent, split_at=position)
        for side, selection in (("first", slice(0, cut)), ("second", slice(cut, None))):
            half = result[side]
            torch.testing.assert_close(half["samples"], latent["samples"][selection])
            torch.testing.assert_close(half["per_frame"], latent["per_frame"][selection])
            torch.testing.assert_close(half["noise_mask"], latent["noise_mask"])
            assert half["batch_index"] == latent["batch_index"]
            assert half["scale"] == 8


def test_pick_keeps_joint_clips_masks_and_indexes_together() -> None:
    values = {
        "video": torch.arange(48.0).reshape(4, 2, 3, 1, 2),
        "audio": torch.arange(28.0).reshape(4, 1, 7) + 100,
    }
    originals = {role: value.clone() for role, value in values.items()}
    metadata = {
        "video": {"description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4, 4]}}},
        "audio": {"sample_rate": 44100},
    }
    for roles in (("video", "audio"), ("audio", "video")):
        for mask_count in (0, 1, 2, 4):
            masks = {role: (value[:, :1] / 1000)[:mask_count] for role, value in values.items()}
            latent = {
                "samples": MultiStreamLatent.from_pairs((role, values[role]) for role in roles),
                "stream_metadata": metadata,
                "batch_index": [9, 3, 12, 5],
            }
            if mask_count:
                latent["noise_mask"] = MultiStreamLatent.from_pairs(
                    (role, masks[role]) for role in roles[::-1]
                )
            for pick, skip_missing, indices in (
                (Record("range", {"start": -2, "count": 2}), False, [2, 3]),
                (Record("every_nth", {"nth": 2, "offset": 1}), False, [1, 3]),
                (Record("indexes", {"indexes": "-1, 0, 1, 1"}), False, [3, 0, 1, 1]),
                (Record("indexes", {"indexes": "99"}), True, []),
            ):
                result = PickFromLatentBatch.execute(
                    samples=latent, pick=pick, skip_missing=skip_missing
                )["LATENT"]
                assert result["samples"].roles == roles
                for role in roles:
                    torch.testing.assert_close(
                        result["samples"].by_role(role), values[role][indices]
                    )
                    torch.testing.assert_close(values[role], originals[role], atol=0, rtol=0)
                    if mask_count:
                        torch.testing.assert_close(
                            result["noise_mask"].by_role(role),
                            masks[role][[min(i, mask_count - 1) for i in indices]],
                        )
                assert result["batch_index"] == [latent["batch_index"][i] for i in indices]
                assert result["stream_metadata"] is metadata
                assert ("noise_mask" in result) == bool(mask_count)
                assert latent["batch_index"] == [9, 3, 12, 5]
            with pytest.raises(ValueError, match="outside the batch"):
                PickFromLatentBatch.execute(
                    samples=latent, pick=Record("indexes", {"indexes": "9"})
                )
        temporal = {
            **metadata,
            "video": {
                "description": {"kind": "video", "temporal": {"axis": 0, "sizes": [1, 4, 4, 4]}}
            },
        }
        with pytest.raises(ValueError, match="stores time in its batch axis"):
            PickFromLatentBatch.execute(
                samples={**latent, "stream_metadata": temporal},
                pick=Record("range", {"start": 1, "count": 1}),
            )


def test_pick_preserves_selected_masks_and_indexes_in_order() -> None:
    latent = {
        "samples": torch.tensor([10.0, 20.0, 30.0, 40.0]).reshape(4, 1, 1, 1),
        "noise_mask": torch.tensor([0.2, 0.7]).reshape(2, 1, 1, 1),
        "batch_index": [9, 3, 12, 5],
    }
    picked = _core(PickFromLatentBatch, "LatentFromBatch", samples=latent, batch_index=1, length=2)
    torch.testing.assert_close(picked["samples"].flatten(), torch.tensor([20.0, 30.0]))
    for pick, skip_missing, indices in (
        (Record("range", {"start": -2, "count": 2}), False, [2, 3]),
        (Record("every_nth", {"nth": 2, "offset": 1}), False, [1, 3]),
        (Record("indexes", {"indexes": "-1, 0, 1"}), False, [3, 0, 1]),
        (Record("indexes", {"indexes": "0:4:2, -1"}), False, [0, 2, 3]),
        (Record("indexes", {"indexes": "3:0:-2, ::-1"}), False, [3, 2, 1, 0]),
        (Record("indexes", {"indexes": "0:4:-2"}), False, [3, 1]),
        (Record("indexes", {"indexes": "0:8:2"}), False, [0, 2]),
        (Record("indexes", {"indexes": "-3:-1, , 1"}), False, [1, 2, 1]),
        (Record("indexes", {"indexes": "-7:7:2, 99"}), True, [0, 2]),
        (Record("indexes", {"indexes": "8:-8:-3"}), True, []),
        (Record("indexes", {"indexes": "99, 8:12"}), True, []),
    ):
        result = PickFromLatentBatch.execute(samples=latent, pick=pick, skip_missing=skip_missing)[
            "LATENT"
        ]
        torch.testing.assert_close(result["samples"], latent["samples"][indices])
        torch.testing.assert_close(
            result["noise_mask"], latent["noise_mask"][[min(i, 1) for i in indices]]
        )
        assert result["batch_index"] == [latent["batch_index"][i] for i in indices]
    for text, problem in (
        ("4", "an index is outside the batch"),
        ("0:3:0", "nonzero step"),
    ):
        with pytest.raises(ValueError, match=f"Could not select .*{problem}"):
            PickFromLatentBatch.execute(samples=latent, pick=Record("indexes", {"indexes": text}))
    mask = torch.tensor([0.25, 0.75]).reshape(2, 1, 1)
    for policy, expected in (
        ("repeat the last", [0.25, 0.75, 0.75, 0.75]),
        ("cycle", [0.25, 0.75, 0.25, 0.75]),
    ):
        masked = SetLatentNoiseMask.execute(samples=latent, mask=mask, if_counts_differ=policy)[
            "LATENT"
        ]
        torch.testing.assert_close(masked["noise_mask"].flatten(), torch.tensor(expected))
        torch.testing.assert_close(masked["samples"], latent["samples"])


def test_set_mask_keeps_video_frames_instead_of_matching_clip_count() -> None:
    from dinkster_inference.utils import reshape_mask

    for axis in (0, 2):
        values = torch.arange(36).reshape(3, 2, 2, 3).float()
        if axis == 2:
            values = values.movedim(0, 1).unsqueeze(0).repeat(2, 1, 1, 1, 1)
        for packing, masks, expected in (
            ({"sizes": [1, 1, 1]}, [0.1, 0.4, 0.9], [0.1, 0.4, 0.9]),
            ({"first": 1, "stride": 4}, [i / 10 for i in range(1, 10)], [0.2, 0.5, 0.8]),
        ):
            source = {
                "samples": values,
                "description": {"kind": "video", "temporal": {"axis": axis, **packing}},
                "batch_index": [8, 3] if axis == 2 else [8, 3, 11],
            }
            mask = torch.tensor(masks).float()[:, None, None].expand(-1, 2, 3).clone()
            original = mask.clone()
            result = SetLatentNoiseMask.execute(samples=source, mask=mask)["LATENT"]
            expected_mask = torch.tensor(expected).reshape(3, 1, 1, 1).expand(3, 1, 2, 3)
            if axis == 2:
                expected_mask = expected_mask.movedim(0, 1).unsqueeze(0)
            torch.testing.assert_close(result["noise_mask"], expected_mask)
            torch.testing.assert_close(
                reshape_mask(result["noise_mask"], values.shape),
                expected_mask.expand_as(values),
            )
            torch.testing.assert_close(result["samples"], values, atol=0, rtol=0)
            torch.testing.assert_close(mask, original, atol=0, rtol=0)
            assert result["description"] == source["description"]
            assert result["batch_index"] == source["batch_index"]

    source = {
        "samples": values,
        "description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 1, 1]}},
    }
    mask = torch.tensor([0.2, 0.7]).reshape(2, 1, 1)
    for policy, expected in (
        ("repeat the last", [0.2, 0.7, 0.7]),
        ("cycle", [0.2, 0.7, 0.2]),
    ):
        result = SetLatentNoiseMask.execute(samples=source, mask=mask, if_counts_differ=policy)[
            "LATENT"
        ]
        torch.testing.assert_close(result["noise_mask"].flatten(), torch.tensor(expected))
    for description in ({}, {"description": {"kind": "picture"}}):
        result = SetLatentNoiseMask.execute(samples={"samples": values, **description}, mask=mask)[
            "LATENT"
        ]
        torch.testing.assert_close(result["noise_mask"], mask.unsqueeze(1))


def test_set_av_mask_changes_video_without_changing_sound_mask() -> None:
    from dinkster_inference.utils import reshape_mask

    video = torch.arange(72).reshape(2, 2, 3, 2, 3).float()
    audio = torch.arange(140).reshape(2, 2, 7, 5).float()
    metadata = {
        "video": {
            "description": {"kind": "video", "temporal": {"axis": 2, "first": 1, "stride": 4}}
        },
        "audio": {"description": {"kind": "audio"}, "sample_rate": 44100},
    }
    mask = torch.tensor([0.1, 0.2, 0.3, 0.4]).reshape(4, 1, 1)
    for roles in (("audio", "video"), ("video", "audio")):
        streams = MultiStreamLatent.from_pairs(
            (role, {"audio": audio, "video": video}[role]) for role in roles
        )
        masks = streams.map(lambda value: value[:, :1] / 200)
        for attached in ({}, {"noise_mask": masks}):
            source = {
                "samples": streams,
                "stream_metadata": metadata,
                "batch_index": [9, 3],
                **attached,
            }
            for policy, expected in (
                ("repeat the last", [0.2, 0.4, 0.4]),
                ("cycle", [0.2, 0.1, 0.4]),
            ):
                result = SetLatentNoiseMask.execute(
                    samples=source, mask=mask, if_counts_differ=policy
                )["LATENT"]
                assert result["noise_mask"].roles == roles
                torch.testing.assert_close(
                    reshape_mask(result["noise_mask"].by_role("video"), video.shape),
                    torch.tensor(expected).reshape(1, 1, 3, 1, 1).expand_as(video),
                )
                torch.testing.assert_close(
                    reshape_mask(result["noise_mask"].by_role("audio"), audio.shape),
                    (audio[:, :1] / 200).expand_as(audio) if attached else torch.ones_like(audio),
                    atol=0,
                    rtol=0,
                )
                torch.testing.assert_close(
                    result["samples"].by_role("video"), video, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    result["samples"].by_role("audio"), audio, atol=0, rtol=0
                )
                assert result["stream_metadata"] == metadata
                assert result["batch_index"] == [9, 3]
            torch.testing.assert_close(mask.flatten(), torch.tensor([0.1, 0.2, 0.3, 0.4]))


def test_transform_rotates_and_flips_samples_and_masks_together() -> None:
    values = torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]])
    latent = {"samples": values, "noise_mask": values / 6}
    rotated = _core(TransformLatent, "LatentRotate", samples=latent, rotation="90 degrees")
    expected = torch.tensor([[[[4.0, 1.0], [5.0, 2.0], [6.0, 3.0]]]])
    torch.testing.assert_close(rotated["samples"], expected)
    torch.testing.assert_close(rotated["noise_mask"], expected / 6)
    flipped = _core(
        TransformLatent, "LatentFlip", samples=latent, flip_method="y-axis: horizontally"
    )
    torch.testing.assert_close(
        flipped["samples"], torch.tensor([[[[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]]]])
    )


def test_transform_changes_only_video_in_an_av_latent() -> None:
    video = torch.tensor(
        [[[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[11.0, 12.0, 13.0], [14.0, 15.0, 16.0]]]]]
    )
    audio = torch.arange(70).reshape(1, 2, 35).float()
    metadata = {
        "video": {"description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4]}}},
        "audio": {"description": {"kind": "audio"}, "sample_rate": 44100},
    }
    for roles in (("audio", "video"), ("video", "audio")):
        streams = MultiStreamLatent.from_pairs(
            (role, {"audio": audio, "video": video}[role]) for role in roles
        )
        masks = MultiStreamLatent.from_pairs(
            (role, {"audio": audio / 70, "video": video / 32}[role]) for role in roles
        )
        for attached in ({}, {"noise_mask": masks}):
            latent = {
                "samples": streams,
                "stream_metadata": metadata,
                "batch_index": [9],
                **attached,
            }
            for flip, rotate, pixels in (
                ("horizontal", "none", [[3, 2, 1], [6, 5, 4]]),
                ("vertical", "none", [[4, 5, 6], [1, 2, 3]]),
                ("none", "90 degrees", [[4, 1], [5, 2], [6, 3]]),
                ("none", "180 degrees", [[6, 5, 4], [3, 2, 1]]),
                ("none", "270 degrees", [[3, 6], [2, 5], [1, 4]]),
                ("horizontal", "90 degrees", [[6, 3], [5, 2], [4, 1]]),
            ):
                first_frame = torch.tensor(pixels).float()
                expected = torch.stack((first_frame, first_frame + 10))[None, None]
                result = TransformLatent.execute(samples=latent, flip=flip, rotate=rotate)["LATENT"]
                assert result["samples"].roles == roles
                torch.testing.assert_close(
                    result["samples"].by_role("video"), expected, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    result["samples"].by_role("audio"), audio, atol=0, rtol=0
                )
                if attached:
                    torch.testing.assert_close(result["noise_mask"].by_role("video"), expected / 32)
                    torch.testing.assert_close(result["noise_mask"].by_role("audio"), audio / 70)
                else:
                    assert "noise_mask" not in result
                assert result["stream_metadata"] == metadata
                assert result["batch_index"] == [9]
            torch.testing.assert_close(streams.by_role("video"), video, atol=0, rtol=0)
            torch.testing.assert_close(streams.by_role("audio"), audio, atol=0, rtol=0)


def test_combine_imports_arithmetic_and_blend_values() -> None:
    a = {"samples": torch.tensor([3.0, 0.0]).reshape(1, 2, 1, 1), "note": "keep"}
    b = {"samples": torch.tensor([0.0, 4.0]).reshape(1, 2, 1, 1)}
    for source, inputs, expected in (
        ("LatentAdd", {}, [3.0, 4.0]),
        ("LatentSubtract", {}, [3.0, -4.0]),
        ("LatentInterpolate", {"ratio": 0.25}, [3.75 / 10**0.5, 11.25 / 10**0.5]),
        ("LatentBlend", {"blend_factor": 0.25}, [0.75, 3.0]),
    ):
        result = _core(CombineLatents, source, samples1=a, samples2=b, **inputs)
        torch.testing.assert_close(result["samples"].flatten(), torch.tensor(expected))
        assert result["note"] == "keep"
    multiplied = CombineLatents.execute(
        samples1=a, samples2=b, how=Record("blend", {"factor": 0.25, "mode": "multiply"})
    )["LATENT"]
    torch.testing.assert_close(multiplied["samples"].flatten(), torch.tensor([0.75, 0.0]))
    a = {"samples": torch.tensor([10.0, 20.0, 30.0]).reshape(3, 1, 1, 1)}
    b = {"samples": torch.tensor([2.0, 7.0]).reshape(2, 1, 1, 1)}
    for first, second, expected in ((a, b, [12.0, 27.0, 37.0]), (b, a, [12.0, 27.0])):
        result = CombineLatents.execute(samples1=first, samples2=second, how=Record("add", {}))
        torch.testing.assert_close(result["LATENT"]["samples"].flatten(), torch.tensor(expected))
    result = CombineLatents.execute(
        samples1=a, samples2=b, how=Record("add", {}), if_counts_differ="cycle"
    )
    torch.testing.assert_close(
        result["LATENT"]["samples"].flatten(), torch.tensor([12.0, 27.0, 32.0])
    )
    joined = LatentConcat.execute(samples1=a, samples2=b, dim="-x")["LATENT"]
    torch.testing.assert_close(
        joined["samples"], torch.tensor([[2.0, 10.0], [7.0, 20.0], [7.0, 30.0]]).reshape(3, 1, 1, 2)
    )


def test_combine_matches_joint_roles_and_keeps_first_attachments() -> None:
    for audio_rank in (3, 4):
        shapes = {"video": (1, 2, 1, 1, 1), "audio": (1, 2, *((1,) * (audio_rank - 2)))}
        first = {"video": [3.0, 0.0], "audio": [0.0, 5.0]}
        second = {"video": [0.0, 4.0], "audio": [12.0, 0.0]}
        a = {role: torch.tensor(value).reshape(shapes[role]) for role, value in first.items()}
        b = {role: torch.tensor(value).reshape(shapes[role]) for role, value in second.items()}
        mask = MultiStreamLatent.from_pairs(
            (role, torch.ones_like(value)) for role, value in a.items()
        )
        metadata = {"video": {"description": {"kind": "video"}}, "audio": {"sample_rate": 44100}}
        cases = [
            (Record("add", {}), [3.0, 4.0], [12.0, 5.0]),
            (Record("subtract", {}), [3.0, -4.0], [-12.0, 5.0]),
            (
                Record("interpolate", {"ratio": 0.25}),
                [3.75 / 10**0.5, 11.25 / 10**0.5],
                [30.75 / 10**0.5, 10.25 / 10**0.5],
            ),
        ]
        for mode, video, audio in (
            ("normal", [0.75, 3.0], [9.0, 1.25]),
            ("multiply", [0.75, 0.0], [0.0, 1.25]),
            ("screen", [3.0, 3.0], [9.0, 5.0]),
            ("overlay", [4.5, 0.0], [0.0, 8.0]),
            ("soft_light", [7.5, 0.0], [0.0, 20.0]),
        ):
            cases.append((Record("blend", {"factor": 0.25, "mode": mode}), video, audio))
        for roles in (("video", "audio"), ("audio", "video")):
            for target_roles in (roles, roles[::-1]):
                source = {
                    "samples": MultiStreamLatent.from_pairs((role, a[role]) for role in roles),
                    "noise_mask": mask,
                    "stream_metadata": metadata,
                    "batch_index": [7],
                }
                target = {
                    "samples": MultiStreamLatent.from_pairs(
                        (role, b[role]) for role in target_roles
                    )
                }
                for how, video, audio in cases:
                    result = CombineLatents.execute(samples1=source, samples2=target, how=how)[
                        "LATENT"
                    ]
                    assert result["samples"].roles == roles
                    for role, expected in (("video", video), ("audio", audio)):
                        torch.testing.assert_close(
                            result["samples"].by_role(role).flatten(), torch.tensor(expected)
                        )
                        torch.testing.assert_close(a[role].flatten(), torch.tensor(first[role]))
                        torch.testing.assert_close(b[role].flatten(), torch.tensor(second[role]))
                    for key in ("noise_mask", "stream_metadata", "batch_index"):
                        assert result[key] is source[key]
                for incompatible in (
                    {"samples": b["video"]},
                    {"samples": MultiStreamLatent.from_pairs((("video", b["video"]),))},
                ):
                    with pytest.raises(ValueError, match="matching latent stream roles"):
                        CombineLatents.execute(
                            samples1=source, samples2=incompatible, how=Record("add", {})
                        )
                changed = {**b, "audio": b["audio"].repeat_interleave(2, dim=-1)}
                with pytest.raises(ValueError, match="Latent stream layouts must match"):
                    CombineLatents.execute(
                        samples1=source,
                        samples2={"samples": MultiStreamLatent.from_pairs(changed.items())},
                        how=Record("add", {}),
                    )


def test_spatial_joint_concat_changes_only_video_and_joins_its_masks() -> None:
    video = torch.arange(24.0).reshape(2, 1, 2, 2, 3)
    audio = torch.arange(10.0).reshape(2, 1, 5) + 100
    metadata = {
        "video": {"description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4]}}},
        "audio": {"sample_rate": 44100},
    }
    for roles in (("video", "audio"), ("audio", "video")):
        for dim, shape, axis in (
            ("x", (1, 1, 2, 2, 2), -1),
            ("-x", (1, 1, 2, 2, 2), -1),
            ("y", (1, 1, 2, 1, 3), -2),
            ("-y", (1, 1, 2, 1, 3), -2),
        ):
            other = torch.arange(prod(shape)).reshape(shape).float() + 20
            for first_mask, second_mask in (
                (False, False),
                (True, False),
                (False, True),
                (True, True),
            ):
                first = {
                    "samples": MultiStreamLatent.from_pairs(
                        (role, {"video": video, "audio": audio}[role]) for role in roles
                    ),
                    "stream_metadata": metadata,
                    "batch_index": [7, 3],
                }
                second = {
                    "samples": MultiStreamLatent.from_pairs(
                        (role, {"video": other, "audio": audio[:1] + 200}[role])
                        for role in roles[::-1]
                    ),
                    "stream_metadata": metadata,
                }
                if first_mask:
                    first["noise_mask"] = MultiStreamLatent.from_pairs(
                        (
                            ("audio", torch.full_like(audio, 0.6)),
                            ("video", torch.full_like(video, 0.25)),
                        )
                    )
                if second_mask:
                    second["noise_mask"] = MultiStreamLatent.from_pairs(
                        (
                            ("video", torch.full_like(other, 0.75)),
                            ("audio", torch.full_like(audio[:1], 0.8)),
                        )
                    )
                result = LatentConcat.execute(samples1=first, samples2=second, dim=dim)["LATENT"]
                pair = (video, other.expand(2, *shape[1:]))
                if dim.startswith("-"):
                    pair = pair[::-1]
                torch.testing.assert_close(
                    result["samples"].by_role("video"), torch.cat(pair, dim=axis), atol=0, rtol=0
                )
                assert result["samples"].by_role("audio") is audio
                assert result["samples"].roles == roles
                assert result["stream_metadata"] == metadata
                assert result["batch_index"] is first["batch_index"]
                if first_mask or second_mask:
                    pair = (
                        torch.full_like(video, 0.25 if first_mask else 1.0),
                        torch.full_like(other.expand(2, *shape[1:]), 0.75 if second_mask else 1.0),
                    )
                    if dim.startswith("-"):
                        pair = pair[::-1]
                    torch.testing.assert_close(
                        result["noise_mask"].by_role("video"),
                        torch.cat(pair, dim=axis),
                        atol=0,
                        rtol=0,
                    )
                    if first_mask:
                        assert result["noise_mask"].by_role("audio") is first["noise_mask"].by_role(
                            "audio"
                        )
                    else:
                        torch.testing.assert_close(
                            result["noise_mask"].by_role("audio"), torch.ones_like(audio)
                        )
                else:
                    assert "noise_mask" not in result
                torch.testing.assert_close(
                    video, torch.arange(24.0).reshape_as(video), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    other, torch.arange(prod(shape)).reshape(shape).float() + 20, atol=0, rtol=0
                )
        for dim in ("t", "-t"):
            with pytest.raises(ValueError, match="before joining in time"):
                LatentConcat.execute(samples1=first, samples2=second, dim=dim)


def test_spatial_video_concat_keeps_each_mask_with_its_samples() -> None:
    for time_axis in (0, 2):
        description = {"kind": "video", "temporal": {"axis": time_axis, "sizes": [1, 4, 4]}}
        prefix = (3, 2) if time_axis == 0 else (3, 2, 3)
        for dim, a_size, b_size, axis in (("x", (2, 2), (2, 3), -1), ("y", (2, 2), (3, 2), -2)):
            a = torch.arange(prod((*prefix, *a_size))).reshape(*prefix, *a_size).float()
            b = torch.full((2, *prefix[1:], *b_size), 100.0)
            a_mask = torch.full_like(a[:, :1], 0.25)
            b_mask = torch.stack([torch.full_like(b[0, :1], 0.5), torch.full_like(b[1, :1], 0.75)])
            matched_b = torch.cat((b, b[-1:]))
            matched_mask = torch.cat((b_mask, b_mask[-1:]))
            for reverse in (False, True):
                for absent in (None, "first", "second", "both"):
                    left = {"samples": a, "description": description, "batch_index": [7, 2, 9]}
                    right = {"samples": b, "description": description}
                    if absent not in ("first", "both"):
                        left["noise_mask"] = a_mask
                    if absent not in ("second", "both"):
                        right["noise_mask"] = b_mask
                    result = LatentConcat.execute(
                        samples1=left, samples2=right, dim=("-" if reverse else "") + dim
                    )["LATENT"]
                    expected_samples = (matched_b, a) if reverse else (a, matched_b)
                    torch.testing.assert_close(result["samples"], torch.cat(expected_samples, axis))
                    if absent == "both":
                        assert "noise_mask" not in result
                    else:
                        masks = (
                            torch.ones_like(a_mask) if absent == "first" else a_mask,
                            torch.ones_like(matched_mask) if absent == "second" else matched_mask,
                        )
                        torch.testing.assert_close(
                            result["noise_mask"], torch.cat(masks[::-1] if reverse else masks, axis)
                        )
                    assert result["description"] == description
                    assert result["batch_index"] == [7, 2, 9]
            for attached in (
                a_mask,
                a_mask.repeat_interleave(2, -2).repeat_interleave(2, -1),
                a_mask[:, 0] if time_axis == 0 else a_mask[:, :, 0],
            ):
                result = LatentConcat.execute(
                    samples1={"samples": a, "description": description, "noise_mask": attached},
                    samples2={"samples": b, "description": description},
                    dim=dim,
                )["LATENT"]
                torch.testing.assert_close(
                    result["noise_mask"], torch.cat((a_mask, torch.ones_like(matched_mask)), axis)
                )
            torch.testing.assert_close(a_mask, torch.full_like(a_mask, 0.25))
            for metadata in ({}, {"description": {"kind": "picture"}}):
                result = LatentConcat.execute(
                    samples1={"samples": a, "noise_mask": a_mask, **metadata},
                    samples2={"samples": b, "noise_mask": b_mask},
                    dim=dim,
                )["LATENT"]
                assert result["noise_mask"] is a_mask
    with pytest.raises(ValueError, match="noise mask frame count must match its latent"):
        LatentConcat.execute(
            samples1={
                "samples": torch.zeros(1, 2, 3, 2, 2),
                "noise_mask": torch.zeros(1, 1, 2, 2, 2),
                "description": description,
            },
            samples2={"samples": torch.zeros(1, 2, 3, 2, 3)},
            dim="x",
        )


def test_crop_resolves_non_eight_pixel_scale() -> None:
    values = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
    result = _core(
        LatentCrop,
        "LatentCrop",
        samples={"samples": values, "downscale_ratio_spacial": 16},
        width=32,
        height=16,
        x=16,
        y=16,
    )
    torch.testing.assert_close(result["samples"], torch.tensor([[[[5.0, 6.0]]]]))

    for axis in (0, 2):
        shape = (3, 2, 4, 6) if axis == 0 else (2, 2, 3, 4, 6)
        values = torch.arange(prod(shape)).reshape(shape).float()
        mask = values[:, :1] / 512
        for packing in ({"first": 1, "stride": 4}, {"sizes": [1, 4, 4]}):
            description = {"kind": "video", "temporal": {"axis": axis, **packing}}
            lower_rank = mask[:, 0] if axis == 0 else mask[:, :, 0]
            for attached, normalized in (
                (mask, mask),
                (lower_rank, lower_rank),
                (mask[..., :1, :], mask[..., :1, :]),
                (mask[..., :1, :1], mask[..., :1, :1]),
                (mask.repeat_interleave(2, -2).repeat_interleave(2, -1), mask),
            ):
                original_mask = attached.clone()
                latent = {
                    "samples": values,
                    "noise_mask": attached,
                    "description": description,
                    "downscale_ratio_spacial": 8,
                    "batch_index": [2, 7, 9],
                }
                for x, y, height, width in ((1, 1, 2, 3), (99, 99, 1, 1)):
                    cropped = LatentCrop.execute(
                        samples=latent, width=width * 8, height=height * 8, x=x * 8, y=y * 8
                    )["LATENT"]
                    rows = slice(1, 3) if y == 1 else slice(-1, None)
                    columns = slice(1, 4) if x == 1 else slice(-1, None)
                    torch.testing.assert_close(cropped["samples"], values[..., rows, columns])
                    torch.testing.assert_close(
                        cropped["noise_mask"],
                        normalized[
                            ...,
                            rows if normalized.shape[-2] != 1 else slice(None),
                            columns if normalized.shape[-1] != 1 else slice(None),
                        ],
                        rtol=0,
                        atol=0,
                    )
                    assert cropped["description"] == description
                    assert cropped["batch_index"] == [2, 7, 9]
                    assert latent["noise_mask"] is attached
                    torch.testing.assert_close(attached, original_mask, rtol=0, atol=0)
                torch.testing.assert_close(values, torch.arange(prod(shape)).reshape(shape).float())
        for metadata in ({}, {"description": {"kind": "picture"}}):
            latent = {
                "samples": values,
                "noise_mask": mask,
                "downscale_ratio_spacial": 8,
                **metadata,
            }
            cropped = LatentCrop.execute(samples=latent, width=16, height=16, x=8, y=8)["LATENT"]
            assert cropped["noise_mask"] is mask


def test_composite_edits_only_joint_video_and_keeps_destination_attachments() -> None:
    video = torch.arange(16.0).reshape(1, 1, 2, 2, 4)
    audio = torch.tensor([2.0, 7.0, 13.0]).reshape(1, 1, 3)
    replacement = torch.full((1, 1, 2, 2, 2), 20.0)
    alpha = torch.tensor([[[0.25, 0.75], [1.0, 0.0]]])
    metadata = {
        "video": {
            "description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4]}},
            "downscale_ratio_spacial": 8,
        },
        "audio": {"sample_rate": 44100},
    }
    expected = torch.tensor(
        [0, 5.75, 15.5, 3, 4, 20, 6, 7, 8, 11.75, 17.5, 11, 12, 20, 14, 15]
    ).reshape_as(video)
    for roles in (("video", "audio"), ("audio", "video")):
        streams = MultiStreamLatent.from_pairs(
            (role, {"video": video, "audio": audio}[role]) for role in roles
        )
        masks = MultiStreamLatent.from_pairs(
            (role, torch.full_like({"video": video, "audio": audio}[role], 0.3))
            for role in roles[::-1]
        )
        destination = {
            "samples": streams,
            "noise_mask": masks,
            "stream_metadata": metadata,
            "batch_index": [7],
        }
        for source_roles in (roles, roles[::-1]):
            source = {
                "samples": MultiStreamLatent.from_pairs(
                    (role, {"video": replacement, "audio": audio + 100}[role])
                    for role in source_roles
                )
            }
            for reference in (source, {"samples": replacement}):
                result = LatentComposite.execute(
                    samples_to=destination, samples_from=reference, x=8, mask=alpha
                )["LATENT"]
                torch.testing.assert_close(
                    result["samples"].by_role("video"), expected, atol=0, rtol=0
                )
                assert result["samples"].by_role("audio") is audio
                assert result["samples"].roles == roles
                assert result["noise_mask"].by_role("audio") is masks.by_role("audio")
                torch.testing.assert_close(
                    result["noise_mask"].by_role("video"), masks.by_role("video"), atol=0, rtol=0
                )
                assert result["stream_metadata"] == metadata
                assert result["batch_index"] is destination["batch_index"]
                torch.testing.assert_close(
                    video, torch.arange(16.0).reshape_as(video), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    replacement, torch.full_like(replacement, 20.0), atol=0, rtol=0
                )
            plain = LatentComposite.execute(
                samples_to={**metadata["video"], "samples": video},
                samples_from=source,
                x=8,
                mask=alpha,
            )["LATENT"]
            torch.testing.assert_close(plain["samples"], expected, atol=0, rtol=0)
        with pytest.raises(ValueError, match="needs a video stream"):
            LatentComposite.execute(
                samples_to=destination,
                samples_from={"samples": MultiStreamLatent.from_pairs((("audio", audio),))},
            )


def test_composite_uses_optional_mask_at_pixel_offset() -> None:
    target = {"samples": torch.zeros(1, 1, 3, 4), "downscale_ratio_spacial": 16}
    source = {"samples": torch.full((1, 1, 1, 2), 4.0)}
    result = _core(
        LatentComposite,
        "LatentCompositeMasked",
        destination=target,
        source=source,
        mask=torch.tensor([[[0.25, 0.75]]]),
        x=16,
        y=16,
        resize_source=False,
    )
    expected = torch.zeros(1, 1, 3, 4)
    expected[0, 0, 1, 1:3] = torch.tensor([1.0, 3.0])
    torch.testing.assert_close(result["samples"], expected)
    torch.testing.assert_close(target["samples"], torch.zeros_like(expected))
    target = {"samples": torch.zeros(3, 1, 1, 1), "downscale_ratio_spacial": 8}
    source = {"samples": torch.tensor([4.0, 8.0]).reshape(2, 1, 1, 1)}
    mask = torch.tensor([0.25, 0.75]).reshape(2, 1, 1)
    for policy, expected_values in (
        ("repeat the last", [1.0, 6.0, 6.0]),
        ("cycle", [1.0, 6.0, 1.0]),
    ):
        result = LatentComposite.execute(
            samples_to=target, samples_from=source, mask=mask, if_counts_differ=policy
        )["LATENT"]
        torch.testing.assert_close(result["samples"].flatten(), torch.tensor(expected_values))

    target = {"samples": torch.zeros(2, 4, 3, 5), "downscale_ratio_spacial": 8}
    values = (torch.arange(2 * 4 * 9 * 7).reshape(2, 4, 9, 7) % 17).float() / 17
    source = {"samples": values}
    stretched = torch.nn.functional.interpolate(values, size=(3, 5), mode="bilinear")
    filled = torch.nn.functional.interpolate(values[..., 2:7, :], size=(3, 5), mode="bilinear")
    imported = _core(
        LatentComposite,
        "LatentCompositeMasked",
        destination=target,
        source=source,
        resize_source=True,
    )
    torch.testing.assert_close(imported["samples"], stretched, rtol=0, atol=0)
    for fit, expected in (
        ("stretch", stretched),
        ("fill", filled),
        ("original size", values[..., :3, :5]),
    ):
        result = LatentComposite.execute(samples_to=target, samples_from=source, fit=fit)["LATENT"]
        torch.testing.assert_close(result["samples"], expected, rtol=0, atol=0)


def test_batch_keeps_each_video_mask_and_explains_incompatible_inputs() -> None:
    first = {"samples": torch.ones(1, 2, 3, 2, 4), "noise_mask": torch.full((1, 1, 3, 2, 4), 0.25)}
    second = {"samples": torch.full((1, 2, 3, 1, 2), 7.0)}
    members = Members((Item("latent0", first), Item("latent1", second)))
    with pytest.raises(ValueError, match="The latents differ in size: 4 x 2 and 2 x 1"):
        BatchLatentsNode.execute(latents=members, if_sizes_differ=Record("stop", {}))
    result = BatchLatentsNode.execute(latents=members)["LATENT"]
    torch.testing.assert_close(result["samples"][0], torch.ones(2, 3, 2, 4))
    torch.testing.assert_close(result["samples"][1], torch.full((2, 3, 2, 4), 7.0))
    torch.testing.assert_close(result["noise_mask"][0], torch.full((1, 3, 2, 4), 0.25))
    torch.testing.assert_close(result["noise_mask"][1], torch.ones(1, 3, 2, 4))
    for shape, message in (
        ((1, 3, 3, 2, 4), "2 and 3 channels"),
        ((1, 2, 4, 2, 4), "frame counts"),
    ):
        with pytest.raises(ValueError, match=message):
            BatchLatentsNode.execute(
                latents=Members((Item("a", first), Item("b", {"samples": torch.zeros(shape)})))
            )


def test_batch_lists_preserve_masks_and_enlarge_only_smaller_grids() -> None:
    clips = [
        {
            "samples": torch.full((1, 2, 3, 2, 4), float(i)),
            "noise_mask": torch.full((1, 1, 3, 2, 4), i / 4),
        }
        for i in (1, 2, 3)
    ]
    members = Members((Item("latent0", clips[:2]), Item("latent1", clips[2])))
    separate = BatchLatentsNode.execute(latents=members)["LATENT"]
    joined = BatchLatentsNode.execute(latents=members, video_latents="join_end_to_end")["LATENT"]
    torch.testing.assert_close(separate["samples"], torch.cat([c["samples"] for c in clips], dim=0))
    torch.testing.assert_close(joined["samples"], torch.cat([c["samples"] for c in clips], dim=2))
    torch.testing.assert_close(
        joined["noise_mask"], torch.cat([c["noise_mask"] for c in clips], dim=2)
    )
    large = torch.arange(3 * 7 * 9).reshape(1, 1, 3, 7, 9).float() / 189
    mixed = [clips[0], {"samples": clips[1]["samples"]}, {**clips[2], "noise_mask": large}]
    result = BatchLatentsNode.execute(latents=Members((Item("latent0", mixed),)))["LATENT"]
    torch.testing.assert_close(result["noise_mask"][0], torch.full((1, 3, 7, 9), 0.25))
    torch.testing.assert_close(result["noise_mask"][1], torch.ones(1, 3, 7, 9))
    torch.testing.assert_close(result["noise_mask"][2:], large, rtol=0, atol=0)
    for frames in (1, 2, 4):
        with pytest.raises(ValueError, match="noise mask frame count must match its latent"):
            BatchLatentsNode.execute(
                latents=Members(
                    (Item("latent0", {**clips[0], "noise_mask": torch.ones(1, 1, frames, 7, 9)}),)
                )
            )
    small = torch.arange(12).reshape(1, 1, 3, 4).float() / 12
    large_picture_mask = torch.arange(77).reshape(1, 1, 7, 11).float() / 77
    picture = {"samples": torch.ones(1, 2, 2, 5, dtype=torch.float16)}
    result = BatchLatentsNode.execute(
        latents=Members(
            (
                Item("a", {**picture, "noise_mask": small}),
                Item("b", {**picture, "noise_mask": large_picture_mask}),
                Item("c", picture),
            )
        )
    )["LATENT"]["noise_mask"]
    expected_small = torch.nn.functional.interpolate(small, size=(7, 11), mode="bilinear")
    torch.testing.assert_close(result[:1], expected_small, rtol=0, atol=0)
    torch.testing.assert_close(result[1:2], large_picture_mask, rtol=0, atol=0)
    torch.testing.assert_close(result[2:], torch.ones_like(large_picture_mask), rtol=0, atol=0)
    parts = [
        {
            "samples": MultiStreamLatent.from_pairs(
                (
                    ("video", c["samples"][:, :, :i]),
                    ("audio", torch.full((1, 2, i + 1, 5), float(i))),
                    ("audio_sequence", torch.full((1, 2, i + 2), float(i))),
                )
            )
        }
        for i, c in enumerate(clips, 1)
    ]
    result = BatchLatentsNode.execute(
        latents=Members((Item("latent0", parts),)), video_latents="join_end_to_end"
    )["LATENT"]["samples"]
    for role in ("video", "audio", "audio_sequence"):
        torch.testing.assert_close(
            result.by_role(role), torch.cat([p["samples"].by_role(role) for p in parts], dim=2)
        )
    picture = {"samples": torch.full((1, 2, 2, 4), 9.0)}
    pictures = BatchLatentsNode.execute(
        latents=Members((Item("latent0", [picture, picture]),)), video_latents="join_end_to_end"
    )["LATENT"]
    torch.testing.assert_close(pictures["samples"], picture["samples"].repeat(2, 1, 1, 1))
    for values, message in (
        ([], "There are no latents to join."),
        ([clips[0], picture], "Picture latents and video latents cannot be joined end to end."),
    ):
        with pytest.raises(ValueError, match=message):
            BatchLatentsNode.execute(
                latents=Members((Item("latent0", values),)), video_latents="join_end_to_end"
            )


def test_info_reports_known_pixels_and_exact_picture_frames_only() -> None:
    latent = {
        "samples": torch.zeros(2, 16, 4, 3, 5),
        "downscale_ratio_spacial": 32,
        "frame_count_latent": 4,
        "picture_frames": 25,
    }
    result = GetLatentSize.execute(latent=latent)
    assert dict(result) == {
        "width": 5,
        "height": 3,
        "frames": 4,
        "is_video": True,
        "batch_size": 2,
        "channels": 16,
        "pixel_width": 160,
        "pixel_height": 96,
        "picture_frames": 25,
    }
    unknown = GetLatentSize.execute(latent={"samples": latent["samples"]})
    assert unknown["pixel_width"] is ABSENT and unknown["picture_frames"] is ABSENT
    changed = GetLatentSize.execute(latent={**latent, "samples": latent["samples"][:, :, :2]})
    assert changed["frames"] == 2 and changed["picture_frames"] is ABSENT
    for shape, is_video, count in (
        ((2, 4, 1, 1), False, 2),
        ((2, 4, 1, 1, 1), True, 1),
        ((2, 4, 3, 1, 1), True, 3),
    ):
        info = GetLatentSize.execute(
            latent={
                "samples": torch.zeros(shape),
                "frame_count_latent": 1,
                "picture_frames": 1,
            }
        )
        assert info["is_video"] is is_video
        assert (info["frames"] if info["is_video"] else info["batch_size"]) == count


def test_sharpen_refuses_video_latents_and_keeps_picture_values() -> None:
    video = load_file(str(Path(__file__).parent / "fixtures/wan21-video.safetensors"))["samples"]
    operation = LatentOperationSharpen.execute(sharpen_radius=1, sigma=1.0, alpha=0.0)[
        "LATENT_OPERATION"
    ]
    with pytest.raises(ValueError, match="Latent Operation Sharpen takes picture latents only"):
        LatentApplyOperation.execute(samples={"samples": video}, operation=operation)
    picture = video[:, :, 1]
    with pytest.raises(ValueError, match="Latent Operation Sharpen takes picture latents only"):
        LatentApplyOperation.execute(
            samples={
                "samples": picture,
                "description": {
                    "kind": "video",
                    "temporal": {"axis": 0, "first": 1, "stride": 1},
                },
            },
            operation=operation,
        )
    described_picture = LatentApplyOperation.execute(
        samples={"samples": picture, "description": {"kind": "picture"}}, operation=operation
    )
    torch.testing.assert_close(described_picture["LATENT"]["samples"], picture)
    result = LatentApplyOperation.execute(samples={"samples": picture}, operation=operation)
    torch.testing.assert_close(result["LATENT"]["samples"], picture)


def test_blend_matches_joint_reference_by_role_and_preserves_attachments() -> None:
    video = torch.arange(16).reshape(2, 2, 2, 1, 2).float()
    audio = torch.arange(12).reshape(2, 2, 3).float() + 30
    values = {"video": video, "audio": audio}
    references = {
        "video": torch.tensor([10.0, 20.0]).reshape(1, 2, 1, 1, 1),
        "audio": torch.tensor([100.0, 200.0]).reshape(1, 2, 1),
    }
    original = {role: value.clone() for role, value in values.items()}
    metadata = {"video": {"description": {"kind": "video"}}, "audio": {"sample_rate": 44100}}
    for roles in (("video", "audio"), ("audio", "video")):
        streams = MultiStreamLatent.from_pairs((role, values[role]) for role in roles)
        masks = streams.map(lambda value: value[:, :1] / 200)
        source = {
            "samples": streams,
            "noise_mask": masks,
            "stream_metadata": metadata,
            "batch_index": [8, 3],
        }
        for reference_roles in (("video", "audio"), ("audio", "video")):
            reference = MultiStreamLatent.from_pairs(
                (role, references[role]) for role in reference_roles
            )
            for strength in (0.0, 0.25, 1.0):
                operation = LatentOperationBlend.execute(
                    reference={"samples": reference}, strength=strength
                )["LATENT_OPERATION"]
                result = LatentApplyOperation.execute(samples=source, operation=operation)["LATENT"]
                assert result["samples"].roles == roles
                for role in roles:
                    expected = values[role] * (1 - strength) + references[role] * strength
                    torch.testing.assert_close(result["samples"].by_role(role), expected)
                    torch.testing.assert_close(
                        streams.by_role(role), original[role], rtol=0, atol=0
                    )
                assert result["noise_mask"] is masks
                assert result["stream_metadata"] is metadata
                assert result["batch_index"] == [8, 3]
        for reference in (video, MultiStreamLatent.from_pairs((("video", video),))):
            operation = LatentOperationBlend.execute(
                reference={"samples": reference}, strength=0.25
            )["LATENT_OPERATION"]
            with pytest.raises(ValueError, match="Blend needs matching latent stream roles"):
                LatentApplyOperation.execute(samples=source, operation=operation)


def test_cfg_blend_matches_packed_streams_by_role_without_changing_model_options() -> None:
    initialize_inference_process()
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.model_sampling import ModelSamplingDiscrete
    from dinkster_inference.utils import pack_latents, unpack_latents

    values = {
        "video": torch.tensor([2.0, 6.0, 10.0, 14.0]).reshape(1, 1, 2, 1, 2),
        "audio": torch.tensor([-8.0, 4.0, 20.0]).reshape(1, 1, 3),
    }
    references = {"video": torch.full((1, 1, 1, 1, 1), 30.0), "audio": torch.full((1, 1, 1), -12.0)}
    base = torch.nn.Module()
    base.model_sampling = ModelSamplingDiscrete()
    model = ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
    for roles in (("video", "audio"), ("audio", "video")):
        streams = MultiStreamLatent.from_pairs((role, values[role]) for role in roles)
        packed, shapes = pack_latents([values[role] for role in roles])
        base.latent_shapes = shapes
        for reference_roles in (("video", "audio"), ("audio", "video")):
            reference = MultiStreamLatent.from_pairs(
                (role, references[role]) for role in reference_roles
            )
            operation = LatentOperationBlend.execute(
                reference={"samples": reference}, strength=0.25
            )["LATENT_OPERATION"]
            patched = LatentApplyOperationCFG.execute(
                model=model, operation=operation, start_percent=0.2, end_percent=0.8
            )["MODEL"]
            options = sampling_model_options(patched.model_options, streams)
            for count in (1, 2):
                for percent in (0.1, 0.5, 0.9):
                    predictions = [packed.clone()] + ([packed * 0.2] if count == 2 else [])
                    result = options["sampler_pre_cfg_function"][-1](
                        {
                            "conds_out": predictions,
                            "sigma": torch.tensor([base.model_sampling.percent_to_sigma(percent)]),
                            "model": base,
                            "model_options": options,
                        }
                    )
                    for role, actual in zip(roles, unpack_latents(result[0], shapes), strict=True):
                        expected = values[role]
                        if percent == 0.5:
                            expected = (
                                values[role] * (0.8 if count == 2 else 0.75)
                                + references[role] * 0.25
                            )
                        torch.testing.assert_close(actual, expected)
            assert "latent_stream_roles" not in patched.model_options
    assert "sampler_pre_cfg_function" not in model.model_options


def test_reinhard_maps_each_av_stream_without_changing_attachments() -> None:
    video = torch.tensor([3.0, 0.0, 4.0, 10.0]).reshape(1, 2, 2, 1, 1)
    audio = torch.tensor([0.0, 6.0, 5.0, 2.0, 8.0, 12.0]).reshape(1, 2, 3)
    values = {"video": video, "audio": audio}
    original = {role: value.clone() for role, value in values.items()}
    magnitudes = {"video": [5.0, 10.0], "audio": [2.0, 10.0, 13.0]}
    metadata = {
        "video": {"description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4]}}},
        "audio": {"description": {"kind": "audio"}, "sample_rate": 44100},
    }
    for multiplier in (0.5, 2.0):
        operation = LatentOperationTonemapReinhard.execute(multiplier=multiplier)[
            "LATENT_OPERATION"
        ]
        expected = {}
        for role, norms in magnitudes.items():
            mean = sum(norms) / len(norms)
            std = (sum((norm - mean) ** 2 for norm in norms) / (len(norms) - 1)) ** 0.5
            top = (mean + 5 * std) * multiplier
            scales = torch.tensor([top / (top + norm) for norm in norms])
            expected[role] = values[role] * scales.reshape(
                1, 1, -1, *([1, 1] if role == "video" else [])
            )
        for roles in (("video", "audio"), ("audio", "video")):
            streams = MultiStreamLatent.from_pairs((role, values[role]) for role in roles)
            masks = streams.map(lambda value: value[:, :1] / 20)
            source = {
                "samples": streams,
                "noise_mask": masks,
                "stream_metadata": metadata,
                "batch_index": [7],
            }
            result = LatentApplyOperation.execute(samples=source, operation=operation)["LATENT"]
            runtime_result = to_public(operation(latent=to_runtime(streams)), streams)
            assert result["samples"].roles == roles
            assert runtime_result.roles == roles
            for role in roles:
                torch.testing.assert_close(result["samples"].by_role(role), expected[role])
                torch.testing.assert_close(runtime_result.by_role(role), expected[role])
                torch.testing.assert_close(streams.by_role(role), original[role], atol=0, rtol=0)
            assert result["noise_mask"] is masks
            assert result["stream_metadata"] is metadata
            assert result["batch_index"] == [7]
        torch.testing.assert_close(operation(latent=video), expected["video"])


def test_container_info_and_spatial_cut_preserve_audio_and_refuse_time() -> None:
    video = load_file(str(Path(__file__).parent / "fixtures/wan21-video.safetensors"))["samples"]
    audio = torch.arange(70).reshape(1, 2, 35).float()
    video_mask = torch.arange(video[:, :1].numel()).reshape_as(video[:, :1]).float()
    audio_mask = torch.arange(35).reshape(1, 1, 35).float()
    metadata = {
        "video": {
            "description": {"kind": "video", "temporal": {"axis": 2, "first": 1, "stride": 4}},
            "downscale_ratio_spacial": 8,
        },
        "audio": {"description": {"kind": "audio"}, "sample_rate": 44100},
    }
    for roles in (("audio", "video"), ("video", "audio")):
        samples = MultiStreamLatent.from_pairs(
            (role, {"audio": audio, "video": video}[role]) for role in roles
        )
        masks = MultiStreamLatent.from_pairs(
            (role, {"audio": audio_mask, "video": video_mask}[role]) for role in roles
        )
        latent = {"samples": samples, "noise_mask": masks, "stream_metadata": metadata}
        info = GetLatentSize.execute(latent=latent)
        assert (info["width"], info["height"], info["frames"], info["channels"]) == (12, 8, 3, 16)
        assert (info["pixel_width"], info["pixel_height"], info["picture_frames"]) == (96, 64, 9)
        for dim, selection in (
            ("x", (..., slice(-3, -1))),
            ("y", (..., slice(-3, -1), slice(None))),
        ):
            result = LatentCut.execute(samples=latent, dim=dim, index=-3, amount=2)["LATENT"]
            torch.testing.assert_close(
                result["samples"].by_role("video"), video[selection], atol=0, rtol=0
            )
            torch.testing.assert_close(
                result["noise_mask"].by_role("video"), video_mask[selection], atol=0, rtol=0
            )
            torch.testing.assert_close(result["samples"].by_role("audio"), audio, atol=0, rtol=0)
            torch.testing.assert_close(
                result["noise_mask"].by_role("audio"), audio_mask, atol=0, rtol=0
            )
            assert result["stream_metadata"] == metadata
        with pytest.raises(
            ValueError,
            match="^This latent holds sound and video. Separate them before cutting in time.$",
        ):
            LatentCut.execute(samples=latent, dim="t", index=0, amount=2)


def test_cut_keeps_declared_video_time_and_attachments() -> None:
    for axis, packing, spans in (
        (2, {"first": 1, "stride": 4}, [1, 4, 4, 4]),
        (2, {"sizes": [2, 3, 5, 7]}, [2, 3, 5, 7]),
        (0, {"first": 2, "stride": 3}, [2, 3, 3, 3]),
    ):
        shape = (2, 2, 4, 2, 3) if axis == 2 else (4, 2, 2, 3)
        values = torch.arange(torch.tensor(shape).prod()).reshape(shape).float()
        mask = (values[:, :1] if axis == 2 else values[:, 0]).clone()
        source = {
            "samples": values,
            "noise_mask": mask,
            "batch_index": [8, 3] if axis == 2 else [8, 3, 11, 6],
            "description": {"kind": "video", "temporal": {"axis": axis, **packing}},
            "picture_frames": sum(spans),
            "frame_count_latent": 4,
        }
        for index, amount, start, stop in (
            (1, 2, 1, 3),
            (-2, 1, 2, 3),
            (20, 3, 3, 4),
            (-20, 2, 0, 2),
        ):
            selection = (slice(None),) * axis + (slice(start, stop),)
            result = LatentCut.execute(samples=source, dim="t", index=index, amount=amount)[
                "LATENT"
            ]
            torch.testing.assert_close(result["samples"], values[selection], atol=0, rtol=0)
            torch.testing.assert_close(result["noise_mask"], mask[selection], atol=0, rtol=0)
            assert result["picture_frames"] == sum(spans[start:stop])
            assert result["frame_count_latent"] == stop - start
            assert GetLatentSize.execute(latent=result)["picture_frames"] == sum(spans[start:stop])
            assert result["batch_index"] == (
                source["batch_index"][start:stop] if axis == 0 else source["batch_index"]
            )
        broadcast = {**source, "noise_mask": mask.narrow(axis, 0, 1)}
        result = LatentCut.execute(samples=broadcast, dim="t", index=1, amount=2)["LATENT"]
        torch.testing.assert_close(result["noise_mask"], broadcast["noise_mask"], atol=0, rtol=0)
        result = LatentCut.execute(samples=source, dim="x", index=1, amount=1)["LATENT"]
        torch.testing.assert_close(result["samples"], values[..., 1:2], atol=0, rtol=0)
        assert result["description"] == source["description"]
        assert source["description"]["temporal"] == {"axis": axis, **packing}
        assert source["picture_frames"] == sum(spans)

    values = torch.arange(96).reshape(2, 2, 4, 2, 3).float()
    for description in ({}, {"description": {"kind": "picture"}}):
        source = {"samples": values, **description}
        result = LatentCut.execute(samples=source, dim="t", index=1, amount=2)["LATENT"]
        torch.testing.assert_close(result["samples"], values[:, :, 1:3], atol=0, rtol=0)
        assert result.get("description") == source.get("description")


def test_normalize_video_start_uses_declared_time_without_changing_attachments() -> None:
    frames = torch.arange(48).reshape(4, 2, 2, 3).float()
    expected = frames.clone()
    # Each start frame has sample variance 13; the reference hits both upper clamps.
    for offset in (0, 12):
        expected[offset // 12] = torch.tensor(
            [
                offset + 5.85 + (value - 5.5) * (13**0.5 + 0.5) / (13**0.5 + 1e-8)
                for value in range(12)
            ]
        ).reshape(2, 2, 3)
    for axis, description in (
        (0, {"kind": "video", "temporal": {"axis": 0, "first": 1, "stride": 1}}),
        (2, {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4, 4, 4]}}),
        (2, {"kind": "picture"}),
        (2, None),
    ):
        values = frames if axis == 0 else frames.unsqueeze(0).movedim(1, 2)
        original = values.clone()
        mask = torch.full_like(values, 0.25)
        source = {
            "samples": values,
            "noise_mask": mask,
            "batch_index": [9, 2, 8, 3] if axis == 0 else [9],
        }
        if description is not None:
            source["description"] = description
        result = NormalizeVideoLatentStart.execute(
            latent=source, start_frame_count=2, reference_frame_count=2
        )["latent"]
        actual = result["samples"] if axis == 0 else result["samples"].squeeze(0).movedim(1, 0)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(values, original, atol=0, rtol=0)
        torch.testing.assert_close(result["noise_mask"], mask, atol=0, rtol=0)
        assert result["batch_index"] == source["batch_index"]
        assert result.get("description") == description
        single = {
            **source,
            "samples": values.narrow(axis, 0, 1),
            "noise_mask": mask.narrow(axis, 0, 1),
            "batch_index": [9],
        }
        if description is not None and description["kind"] == "video":
            single["description"] = {"kind": "video", "temporal": {"axis": axis, "sizes": [1]}}
        result = NormalizeVideoLatentStart.execute(
            latent=single, start_frame_count=1, reference_frame_count=2
        )["latent"]
        torch.testing.assert_close(result["samples"], single["samples"], atol=0, rtol=0)


def test_av_normalize_changes_only_the_video_start() -> None:
    first = torch.arange(48).reshape(4, 2, 2, 3).float().movedim(0, 1).unsqueeze(0)
    video = torch.cat((first, first + 100))
    expected = video.clone()
    for clip in range(2):
        for frame in range(2):
            offset = clip * 100 + frame * 12
            expected[clip, :, frame] = torch.tensor(
                [
                    offset
                    + (5.85 if clip == 0 else 5.2)
                    + (value - 5.5) * (13**0.5 + 0.5) / (13**0.5 + 1e-8)
                    for value in range(12)
                ]
            ).reshape(2, 2, 3)
    audio = torch.arange(140).reshape(2, 2, 35).float()
    metadata = {
        "video": {"description": {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4, 4, 4]}}},
        "audio": {"description": {"kind": "audio"}, "sample_rate": 44100},
    }
    for roles in (("audio", "video"), ("video", "audio")):
        samples = MultiStreamLatent.from_pairs(
            (role, {"audio": audio, "video": video}[role]) for role in roles
        )
        masks = samples.map(lambda value: value[:, :1] / 200)
        for attached in ({}, {"noise_mask": masks}):
            source = {
                "samples": samples,
                "stream_metadata": metadata,
                "batch_index": [9, 3],
                **attached,
            }
            result = NormalizeVideoLatentStart.execute(
                latent=source, start_frame_count=2, reference_frame_count=2
            )["latent"]
            assert result["samples"].roles == roles
            torch.testing.assert_close(result["samples"].by_role("video"), expected)
            torch.testing.assert_close(result["samples"].by_role("audio"), audio, atol=0, rtol=0)
            if attached:
                for role in roles:
                    torch.testing.assert_close(
                        result["noise_mask"].by_role(role), masks.by_role(role), atol=0, rtol=0
                    )
            else:
                assert "noise_mask" not in result
            assert result["stream_metadata"] == metadata
            assert result["batch_index"] == [9, 3]
            torch.testing.assert_close(samples.by_role("video"), video, atol=0, rtol=0)


def test_trim_keeps_described_video_spans_masks_and_indexes_aligned() -> None:
    for axis, packing, spans in (
        (2, {"first": 1, "stride": 4}, [1, 4, 4]),
        (2, {"sizes": [3, 2, 7]}, [3, 2, 7]),
        (0, {"first": 1, "stride": 1}, [1, 1, 1]),
    ):
        shape = (2, 2, 3, 2, 4) if axis == 2 else (3, 2, 2, 4)
        values = torch.arange(torch.tensor(shape).prod()).reshape(shape).float()
        mask_shape = (2, 1, 3, 2, 4) if axis == 2 else (3, 1, 2, 4)
        mask = torch.arange(torch.tensor(mask_shape).prod()).reshape(mask_shape).float()
        source = {
            "samples": values,
            "noise_mask": mask,
            "batch_index": [8, 3] if axis == 2 else [8, 3, 11],
            "description": {"kind": "video", "temporal": {"axis": axis, **packing}},
            "picture_frames": sum(spans),
            "frame_count_latent": 3,
            "downscale_ratio_spacial": 8,
        }
        for amount in (0, 1, 4):
            selection = (slice(None),) * axis + (slice(amount, None),)
            result = TrimVideoLatent.execute(samples=source, trim_amount=amount)["LATENT"]
            torch.testing.assert_close(result["samples"], values[selection], atol=0, rtol=0)
            torch.testing.assert_close(result["noise_mask"], mask[selection], atol=0, rtol=0)
            assert result["picture_frames"] == sum(spans[amount:])
            assert result["frame_count_latent"] == len(spans[amount:])
            assert GetLatentSize.execute(latent=result)["picture_frames"] == sum(spans[amount:])
            assert result["batch_index"] == (
                source["batch_index"][amount:] if axis == 0 else source["batch_index"]
            )
        broadcast = {**source, "noise_mask": mask.narrow(axis, 0, 1)}
        result = TrimVideoLatent.execute(samples=broadcast, trim_amount=1)["LATENT"]
        torch.testing.assert_close(result["noise_mask"], broadcast["noise_mask"], atol=0, rtol=0)
        assert source["description"]["temporal"] == {"axis": axis, **packing}
        assert source["picture_frames"] == sum(spans)
        assert source["frame_count_latent"] == 3

    values = torch.arange(48).reshape(2, 2, 3, 2, 2).float()
    mask = torch.arange(24).reshape(2, 1, 3, 2, 2).float()
    for description in ({}, {"description": {"kind": "picture"}}):
        source = {"samples": values, "noise_mask": mask, **description}
        result = TrimVideoLatent.execute(samples=source, trim_amount=1)["LATENT"]
        torch.testing.assert_close(result["samples"], values[:, :, 1:], atol=0, rtol=0)
        torch.testing.assert_close(result["noise_mask"], mask, atol=0, rtol=0)
        assert result.get("description") == source.get("description")
