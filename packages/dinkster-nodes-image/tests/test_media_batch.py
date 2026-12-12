"""Image and mask batch outputs through the public node entry points."""

import pytest
import torch
from dinkster_api.v1 import Item, Members, Record, is_edited_media, materialize_image
from dinkster_image.media_batch import Batch, EditBatch, PickFromBatch, SplitBatch
from dinkster_inference.cli_args import args

args.cpu = True


def test_split_preserves_empty_halves_and_all_frames_for_both_kinds() -> None:
    for channels in ((), (3,)):
        source = torch.arange(17000 * 6, dtype=torch.float32).reshape(17000, 2, 3)
        if channels:
            source = source.unsqueeze(-1).expand(-1, -1, -1, 3)
        for batch in (source, source[:0]):
            for position, cut in ((0, 0), (-1, 16999), (2, 2), (18000, 17000), (-18000, 0)):
                cut = min(cut, len(batch))
                result = SplitBatch.execute(batch=batch, split_at=position)
                assert (result["first_count"], result["second_count"]) == (cut, len(batch) - cut)
                torch.testing.assert_close(materialize_image(result["first"]), batch[:cut])
                torch.testing.assert_close(materialize_image(result["second"]), batch[cut:])


def test_batch_preserves_order_kind_and_normalizes_to_first_dimensions() -> None:
    for channels in ((), (3,)):
        first = torch.full((2, 2, 3, *channels), 0.25)
        second = torch.full((1, 4, 5, *channels), 0.75)
        result = Batch.execute(items=Members((Item("item0", first), Item("item1", second))))[
            "batch"
        ]
        torch.testing.assert_close(result, torch.cat((first, torch.full_like(first[:1], 0.75))))
        torch.testing.assert_close(first, torch.full_like(first, 0.25))
    rgb = torch.zeros((1, 2, 3, 3))
    rgba = torch.ones((1, 2, 3, 4))
    result = Batch.execute(items=Members((Item("item0", rgb), Item("item1", rgba))))["batch"]
    torch.testing.assert_close(result[0], torch.cat((rgb[0], torch.ones((2, 3, 1))), -1))
    with pytest.raises(ValueError, match="mix images and masks"):
        Batch.execute(items=Members((Item("item0", rgb), Item("item1", rgba[..., 0]))))


def test_pick_selects_frames_in_requested_order_for_both_kinds() -> None:
    for shape in ((5, 1, 1), (5, 1, 1, 1)):
        source = torch.tensor([1, 3, 5, 7, 9], dtype=torch.float32).reshape(shape)
        for key, fields, expected in (
            ("range", {"start": -3, "count": 10}, [5, 7, 9]),
            ("every nth", {"nth": 2, "offset": 1}, [3, 7]),
            ("evenly spaced", {"count": 3}, [1, 5, 9]),
            ("indexes", {"indexes": "-1, 1, 1, 0"}, [9, 3, 3, 1]),
            ("indexes", {"indexes": [-1, 1, 1, 0]}, [9, 3, 3, 1]),
            ("indexes", {"indexes": "0, 2, 1:5:2"}, [1, 5, 3, 7]),
            ("indexes", {"indexes": "::-2"}, [9, 5, 1]),
            ("indexes", {"indexes": "4:0:-2"}, [9, 5]),
            ("indexes", {"indexes": ":99:2"}, [1, 5, 9]),
        ):
            result = PickFromBatch.execute(batch=source, pick=Record(key, fields))["batch"]
            if key in ("range", "every nth"):
                assert is_edited_media(result)
            torch.testing.assert_close(
                materialize_image(result).flatten(), torch.tensor(expected, dtype=source.dtype)
            )
        with pytest.raises(ValueError, match="outside the batch"):
            PickFromBatch.execute(batch=source, pick=Record("indexes", {"indexes": "5"}))
        with pytest.raises(ValueError, match='Could not select "1:7:2".*outside the batch'):
            PickFromBatch.execute(batch=source, pick=Record("indexes", {"indexes": "1:7:2"}))
        skipped = PickFromBatch.execute(
            batch=source,
            pick=Record("indexes", {"indexes": "-10:10:3, 10:0:-3, 99"}),
            stop_if_missing=False,
        )["batch"]
        torch.testing.assert_close(
            skipped.flatten(), torch.tensor([3, 9, 9, 3], dtype=source.dtype)
        )
        with pytest.raises(ValueError, match="nonzero step"):
            PickFromBatch.execute(batch=source, pick=Record("indexes", {"indexes": "::0"}))
        for text in ("0:0", "99"):
            pick = Record("indexes", {"indexes": text})
            with pytest.raises(ValueError, match=f'Nothing was selected by "{text}"'):
                PickFromBatch.execute(batch=source, pick=pick, stop_if_missing=False)
            empty = PickFromBatch.execute(
                batch=source, pick=pick, stop_if_missing=False, stop_if_empty=False
            )["batch"]
            torch.testing.assert_close(empty, source[:0])
        with pytest.raises(ValueError, match="outside the batch"):
            PickFromBatch.execute(
                batch=source,
                pick=Record("indexes", {"indexes": "99"}),
                stop_if_empty=False,
            )
        empty_range = PickFromBatch.execute(
            batch=source, pick=Record("range", {"start": 2, "count": 0}), stop_if_empty=False
        )["batch"]
        torch.testing.assert_close(materialize_image(empty_range), source[:0])
        for start in (5, -6):
            with pytest.raises(ValueError, match="outside the batch"):
                PickFromBatch.execute(
                    batch=source,
                    pick=Record("range", {"start": start, "count": 0}),
                    stop_if_empty=False,
                )


def test_random_pick_replays_without_duplicates_in_source_order() -> None:
    source = torch.arange(11, dtype=torch.float32).reshape(11, 1, 1, 1)
    state = torch.random.get_rng_state()
    picked = PickFromBatch.execute(batch=source, pick=Record("random", {"count": 4, "seed": 17}))[
        "batch"
    ]
    replay = PickFromBatch.execute(batch=source, pick=Record("random", {"count": 4, "seed": 17}))[
        "batch"
    ]
    other = PickFromBatch.execute(batch=source, pick=Record("random", {"count": 4, "seed": 81}))[
        "batch"
    ]
    assert len(picked) == 4
    assert picked.flatten().tolist() == sorted(set(picked.flatten().tolist()))
    assert set(picked.flatten().tolist()) <= set(source.flatten().tolist())
    torch.testing.assert_close(picked, replay)
    assert not torch.equal(picked, other)
    assert torch.equal(state, torch.random.get_rng_state())
    for batch in (source, source[:0]):
        with pytest.raises(
            ValueError, match=f"pick.count.*Asked for 12, but the batch has {len(batch)}"
        ):
            PickFromBatch.execute(batch=batch, pick=Record("random", {"count": 12, "seed": 17}))
        skipped = PickFromBatch.execute(
            batch=batch,
            pick=Record("random", {"count": 12, "seed": 17}),
            stop_if_missing=False,
            stop_if_empty=False,
        )["batch"]
        torch.testing.assert_close(skipped, batch)


def test_edit_inserts_reorders_repeats_spreads_and_filters_both_kinds() -> None:
    for shape in ((3, 1, 1), (3, 1, 1, 1)):
        source = torch.tensor([2, 4, 6], dtype=torch.float32).reshape(shape)
        insert = torch.tensor([8, 9], dtype=torch.float32).reshape((2, *shape[1:]))
        mask = torch.tensor([0, 1, 0], dtype=torch.float32).reshape(3, 1, 1)
        for key, fields, expected in (
            ("insert at indexes", {"insert": insert, "indexes": "1, -1"}, [2, 8, 4, 6, 9]),
            ("insert at indexes", {"insert": insert, "indexes": "1, 3, 5"}, [2, 8, 4, 9, 6, 9]),
            ("replace", {"replacement": insert[:1], "indexes": "-1, 0"}, [8, 4, 8]),
            ("replace", {"replacement": insert[:1], "indexes": [-1, 0]}, [8, 4, 8]),
            ("replace", {"replacement": insert, "indexes": "2, 0, 1"}, [9, 9, 8]),
            ("reverse", {}, [6, 4, 2]),
            ("repeat", {"times": 2, "order": "each frame"}, [2, 2, 4, 4, 6, 6]),
            ("repeat", {"times": 2, "order": "whole batch"}, [2, 4, 6, 2, 4, 6]),
            ("spread", {"gap": 2}, [2, 0, 0, 4, 0, 0, 6]),
            ("drop empty masks", {"mask": mask}, [4]),
        ):
            result = EditBatch.execute(batch=source, do=Record(key, fields))["batch"]
            if key in ("reverse", "repeat"):
                assert is_edited_media(result)
            torch.testing.assert_close(
                materialize_image(result).flatten(), torch.tensor(expected, dtype=source.dtype)
            )
        state = torch.random.get_rng_state()
        shuffled = EditBatch.execute(batch=source, do=Record("shuffle", {"seed": 17}))["batch"]
        replay = EditBatch.execute(batch=source, do=Record("shuffle", {"seed": 17}))["batch"]
        torch.testing.assert_close(shuffled, replay)
        torch.testing.assert_close(shuffled.flatten().sort().values, source.flatten())
        assert torch.equal(state, torch.random.get_rng_state())
        torch.testing.assert_close(source.flatten(), torch.tensor([2, 4, 6], dtype=source.dtype))
        with pytest.raises(ValueError, match="do.indexes.*given twice"):
            EditBatch.execute(
                batch=source, do=Record("replace", {"replacement": insert, "indexes": "-1, 2"})
            )
        with pytest.raises(ValueError, match="do.indexes.*outside the batch"):
            EditBatch.execute(
                batch=source, do=Record("replace", {"replacement": insert, "indexes": "3"})
            )
    rgb = torch.full((2, 3, 5, 3), 0.2)
    rgba = torch.tensor([0.8, 0.4, 0.1, 0.25]).reshape(1, 1, 1, 4).expand(1, 7, 11, 4)
    solid = torch.cat((rgb, torch.ones(2, 3, 5, 1)), dim=-1)
    for operation, field, expected in (
        ("insert at indexes", "insert", torch.cat((solid[:1], rgba[:, :3, :5], solid[1:]))),
        ("replace", "replacement", torch.cat((solid[:1], rgba[:, :3, :5]))),
    ):
        result = EditBatch.execute(batch=rgb, do=Record(operation, {field: rgba, "indexes": "1"}))[
            "batch"
        ]
        torch.testing.assert_close(result, expected)
        with pytest.raises(ValueError, match="differ in size"):
            EditBatch.execute(
                batch=rgb,
                do=Record(operation, {field: rgba, "indexes": "1"}),
                if_sizes_differ=Record("stop", {}),
            )


@pytest.mark.parametrize("empty_positions", ([0, 2, 5], [], list(range(6))))
def test_dropped_frames_return_to_original_positions_after_retained_frames_change(
    empty_positions: list[int],
) -> None:
    for channels in ((), (3,)):
        source = torch.arange(36, dtype=torch.float32).reshape(6, 2, 3) / 40
        if channels:
            source = source.unsqueeze(-1).repeat(1, 1, 1, 3)
        mask = torch.ones(6, 2, 3)
        mask[empty_positions] = 0
        dropped = EditBatch.execute(batch=source, do=Record("drop empty masks", {"mask": mask}))
        outputs = dropped["do"]
        assert outputs["indexes"] == empty_positions
        torch.testing.assert_close(outputs["dropped"], source[empty_positions])
        changed = dropped["batch"] + 0.1
        restored = EditBatch.execute(
            batch=changed,
            do=Record(
                "insert at indexes",
                {"insert": outputs["dropped"], "indexes": outputs["indexes"]},
            ),
        )["batch"]
        expected = source + 0.1
        expected[empty_positions] = source[empty_positions]
        torch.testing.assert_close(restored, expected)
