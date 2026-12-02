"""Image and mask batch outputs through the public node entry points."""

import pytest
import torch
from dinkster_api.v1 import Item, Members, Record
from dinkster_image.media_batch import Batch, EditBatch, PickFromBatch
from dinkster_inference.cli_args import args

args.cpu = True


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
        ):
            result = PickFromBatch.execute(batch=source, pick=Record(key, fields))["batch"]
            torch.testing.assert_close(result.flatten(), torch.tensor(expected, dtype=source.dtype))
        with pytest.raises(ValueError, match="outside the batch"):
            PickFromBatch.execute(batch=source, pick=Record("indexes", {"indexes": "5"}))


def test_edit_inserts_reorders_repeats_spreads_and_filters_both_kinds() -> None:
    for shape in ((3, 1, 1), (3, 1, 1, 1)):
        source = torch.tensor([2, 4, 6], dtype=torch.float32).reshape(shape)
        insert = torch.tensor([8, 9], dtype=torch.float32).reshape((2, *shape[1:]))
        mask = torch.tensor([0, 1, 0], dtype=torch.float32).reshape(3, 1, 1)
        for key, fields, expected in (
            ("insert at indexes", {"insert": insert, "indexes": "1, -1"}, [2, 8, 4, 6, 9]),
            ("reverse", {}, [6, 4, 2]),
            ("repeat", {"times": 2, "order": "each frame"}, [2, 2, 4, 4, 6, 6]),
            ("repeat", {"times": 2, "order": "whole batch"}, [2, 4, 6, 2, 4, 6]),
            ("spread", {"gap": 2}, [2, 0, 0, 4, 0, 0, 6]),
            ("drop empty masks", {"mask": mask}, [4]),
        ):
            result = EditBatch.execute(batch=source, do=Record(key, fields))["batch"]
            torch.testing.assert_close(result.flatten(), torch.tensor(expected, dtype=source.dtype))
        state = torch.random.get_rng_state()
        shuffled = EditBatch.execute(batch=source, do=Record("shuffle", {"seed": 17}))["batch"]
        replay = EditBatch.execute(batch=source, do=Record("shuffle", {"seed": 17}))["batch"]
        torch.testing.assert_close(shuffled, replay)
        torch.testing.assert_close(shuffled.flatten().sort().values, source.flatten())
        assert torch.equal(state, torch.random.get_rng_state())
        torch.testing.assert_close(source.flatten(), torch.tensor([2, 4, 6], dtype=source.dtype))
