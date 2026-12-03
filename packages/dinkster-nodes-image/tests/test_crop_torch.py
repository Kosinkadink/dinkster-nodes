from __future__ import annotations

import io

import numpy as np
import torch
from dinkster_api.v1 import (
    Record,
    Region,
    SlotValue,
    assemble_video,
    disassemble_video,
    save_video_stream,
    video_from_source,
)
from dinkster_image.crop import Crop


def test_crop_gives_the_pixels_and_regions_worked_out_by_hand() -> None:
    image = torch.arange(2 * 8 * 10 * 3, dtype=torch.float32).reshape(2, 8, 10, 3)

    # Edges in percent of 10 x 8: 1 px left, 2 px top, 2 px right, nothing at
    # the bottom keeps x 1..8 and y 2..8 (7 x 6). A multiple of 4 shrinks it
    # toward its middle to x 2..6 and y 3..7.
    edges = Record(
        "edges",
        {"unit": "percent", "left": 10.0, "top": 25.0, "right": 20.0, "bottom": 0.0, "box": None},
    )
    result = Crop.execute(input=SlotValue("image", image), set_by=edges, multiple_of=4)
    assert torch.equal(result["result"], image[:, 3:7, 2:6])
    assert result["region"] == [[Region(2, 3, 4, 4)]]

    # A box that follows each frame of a mask keeps one size and moves.
    mask = torch.zeros(2, 8, 10)
    mask[0, 0:2, 0:2] = 1
    mask[1, 4:6, 6:8] = 1
    by_mask = Record(
        "mask",
        {
            "mask": mask,
            "padding": 0,
            "grow": 1.0,
            "ratio": "free",
            "if_empty": "stop",
            "box": Record("follow", {"smoothing": 0.0}),
        },
    )
    result = Crop.execute(input=SlotValue("image", image), set_by=by_mask, multiple_of=1)
    assert torch.equal(result["result"][0], image[0, 0:2, 0:2])
    assert torch.equal(result["result"][1], image[1, 4:6, 6:8])
    assert torch.equal(result["set_by"]["mask"], torch.ones(2, 2, 2))
    assert result["region"] == [
        [Region(0, 0, 2, 2)],
        [Region(6, 4, 2, 2)],
    ]

    by_boxes = Record(
        "region",
        {
            "region": SlotValue("frames", [[Region(0, 0, 2, 2)], [Region(6, 4, 2, 2)]]),
            "box": Record("follow", {"smoothing": 0.0}),
        },
    )
    from_boxes = Crop.execute(input=SlotValue("image", image), set_by=by_boxes, multiple_of=1)
    assert torch.equal(from_boxes["result"], result["result"])
    assert from_boxes["region"] == result["region"]

    # A video cut moves its corner down to even pixels and evens its size, as
    # the engine records it: a mask kept at x 1..5, y 1..3 (5 x 3 at 1,1)
    # keeps 4 x 2 at 0,0, and the mask is cut to the same box.
    encoded = io.BytesIO()
    frames = np.zeros((2, 8, 10, 3), dtype=np.uint8)
    save_video_stream(assemble_video(frames, fps=4), encoded, container="mkv", codec="ffv1")
    video_mask = torch.zeros(2, 8, 10)
    video_mask[:, 1:4, 1:6] = 1
    steady = Record(
        "mask",
        {
            "mask": video_mask,
            "padding": 0,
            "grow": 1.0,
            "ratio": "free",
            "if_empty": "stop",
            "box": Record("steady", {}),
        },
    )
    video = video_from_source(encoded.getvalue())
    result = Crop.execute(input=SlotValue("video", video), set_by=steady, multiple_of=1)
    assert result["region"] == [[Region(0, 0, 4, 2)]]
    assert np.asarray(disassemble_video(result["result"])["images"]).shape == (2, 2, 4, 3)
    assert torch.equal(result["set_by"]["mask"], video_mask[:, 0:2, 0:4])
