"""List/batch conversion preserves media kind, frame order and size policy."""

import pytest
import torch
from dinkster_api.v1 import Record
from dinkster_inference.cli_args import args
from dinkster_media.image.media_lists import BatchToList, ListToBatch

args.cpu = True


def test_list_batch_round_trip_keeps_every_frame_and_media_kind() -> None:
    for channels in ((), (3,)):
        first = torch.arange(12, dtype=torch.float32).reshape(
            2, 2, 3, *(() if not channels else (1,))
        )
        if channels:
            first = first.expand(2, 2, 3, 3)
        second = torch.full((1, 2, 3, *channels), 17.0)
        joined = ListToBatch.execute(list=[first, second], if_sizes_differ=Record("stop", {}))[
            "batch"
        ]
        torch.testing.assert_close(joined, torch.cat((first, second)))
        split = BatchToList.execute(batch=joined)["list"]
        assert len(split) == 3
        for index, frame in enumerate(split):
            torch.testing.assert_close(frame, joined[index : index + 1])
        replay = ListToBatch.execute(list=split, if_sizes_differ=Record("stop", {}))["batch"]
        torch.testing.assert_close(replay, joined)
    rgb = torch.tensor([[[[0.2, 0.4, 0.7]]]])
    rgba = torch.tensor([[[[0.8, 0.3, 0.6, 0.25]]]])
    solid = torch.tensor([[[[0.2, 0.4, 0.7, 1.0]]]])
    for values, expected in (([rgb, rgba], [solid, rgba]), ([rgba, rgb], [rgba, solid])):
        joined = ListToBatch.execute(list=values)["batch"]
        torch.testing.assert_close(joined, torch.cat(expected))


def test_list_batch_stops_for_sizes_or_resizes_to_first_without_reordering() -> None:
    for channels, subject in (((), "masks"), ((3,), "pictures")):
        first = torch.full((2, 2, 3, *channels), 0.25)
        second = torch.full((1, 4, 5, *channels), 0.75)
        with pytest.raises(ValueError, match=f"The {subject} differ in size: 3 x 2 and 5 x 4"):
            ListToBatch.execute(list=[first, second], if_sizes_differ=Record("stop", {}))
        joined = ListToBatch.execute(
            list=[first, second],
            if_sizes_differ=Record(
                "resize to the first", {"method": "nearest-exact", "fit": "fill and crop"}
            ),
        )["batch"]
        torch.testing.assert_close(joined, torch.cat((first, torch.full_like(first[:1], 0.75))))
        torch.testing.assert_close(second, torch.full_like(second, 0.75))
        wide = torch.arange(14, dtype=torch.float32).reshape(1, 2, 7)
        if channels:
            wide = wide.unsqueeze(-1).expand(1, 2, 7, 3)
        cropped = ListToBatch.execute(
            list=[first, wide],
            if_sizes_differ=Record(
                "resize to the first", {"method": "nearest-exact", "fit": "fill and crop"}
            ),
        )["batch"]
        torch.testing.assert_close(cropped[2:], wide[:, :, 2:5])
    with pytest.raises(ValueError, match="The list is empty"):
        ListToBatch.execute(list=[], if_sizes_differ=Record("stop", {}))
    with pytest.raises(ValueError, match="cannot mix pictures and masks"):
        ListToBatch.execute(
            list=[torch.zeros(1, 2, 3), torch.zeros(1, 2, 3, 3)],
            if_sizes_differ=Record("stop", {}),
        )
