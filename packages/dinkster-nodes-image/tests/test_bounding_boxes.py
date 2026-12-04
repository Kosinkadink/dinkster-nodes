"""Bounding-box canvas execution with asymmetric coordinates and saved edits."""

import json

import numpy as np
import pytest
from dinkster_api.v1 import Record, Region, RegionItem, Regions
from dinkster_image.bounding_boxes import CreateBoundingBoxes, boxes_from_input


def test_canvas_initialization_retains_edits_until_upstream_changes():
    incoming = {"x": 17, "y": 29, "width": 120, "height": 35}
    edited = {"x": 71, "y": 13, "width": -45, "height": 77}
    first = CreateBoundingBoxes.execute(
        size=Record("typed", {"width": 400, "height": 200}),
        bboxes=json.dumps(incoming),
        editor_state=[edited],
    )
    assert first["regions"] == Regions(((RegionItem(Region(17, 29, 120, 35)),),), (200, 400))
    assert first["elements"] == [{"type": "obj", "bbox": [145, 42, 320, 342], "desc": ""}]

    replay = CreateBoundingBoxes.execute(
        size=Record("typed", {"width": 400, "height": 200}),
        bboxes=[incoming],
        last_incoming=[incoming],
        editor_state=[edited],
    )
    assert replay["regions"] == Regions(((RegionItem(Region(26, 13, 45, 77)),),), (200, 400))
    assert replay["elements"] == [{"type": "obj", "bbox": [65, 65, 450, 178], "desc": ""}]
    changed = {"x": 33, "y": 12, "width": 50, "height": 25}
    assert CreateBoundingBoxes.execute(
        size=Record("typed", {"width": 400, "height": 200}),
        bboxes=[[changed]],
        last_incoming=[incoming],
        editor_state=[edited],
    )["regions"] == Regions(((RegionItem(Region(33, 12, 50, 25)),),), (200, 400))

    mask = np.zeros((200, 400), dtype=np.float32)
    mask[29:64, 17:137] = 0.7
    source = Regions(
        (
            (
                RegionItem(
                    Region(17, 29, 120, 35),
                    "sign",
                    score=0.7,
                    mask=mask,
                    track_id="sign-1",
                    properties={"text": "Hello", "colors": ["#ff0000"], "unknown": [3, True]},
                ),
                RegionItem(
                    Region(33, 12, 50, 25),
                    "face",
                    score=0.9,
                    track_id="face-2",
                    properties={"reviewed": False, "text": 3, "colors": False},
                ),
            ),
        ),
        (200, 400),
    )
    incoming = boxes_from_input(source, 400, 200)
    edited_boxes = json.loads(json.dumps(list(reversed(incoming))))
    edited_boxes[1]["metadata"]["text"] = "Changed"
    replay = CreateBoundingBoxes.execute(
        size=Record("typed", {"width": 400, "height": 200}),
        bboxes=source,
        last_incoming=json.loads(json.dumps(incoming)),
        editor_state=edited_boxes,
    )
    assert replay["regions"] == Regions(
        ((source.frames[0][1], source.frames[0][0].with_changes(properties={"text": "Changed"})),),
        (200, 400),
    )

    saved = source.to_record()
    edited = json.loads(json.dumps(saved))
    edited["frames"][0][0]["label"] = "Changed label"
    same_input = CreateBoundingBoxes.execute(
        size=Record("typed", {"width": 400, "height": 200}),
        bboxes=source,
        editor_state=edited,
        last_incoming=saved,
    )["regions"]
    assert same_input == Regions(
        ((source.frames[0][0].with_changes(label="Changed label"), source.frames[0][1]),),
        (200, 400),
    )
    empty = Regions(((),), (200, 400))
    assert (
        CreateBoundingBoxes.execute(
            size=Record("typed", {"width": 400, "height": 200}),
            bboxes=empty,
            editor_state=edited,
            last_incoming=saved,
        )["regions"]
        == empty
    )
    assert (
        CreateBoundingBoxes.execute(
            size=Record("typed", {"width": 400, "height": 200}),
            bboxes=empty,
            editor_state=edited,
            last_incoming=saved,
            keep_current_boxes=True,
        )["regions"]
        == same_input
    )
    # Clearing the baseline when the switch is turned off accepts even an unchanged wire.
    assert (
        CreateBoundingBoxes.execute(
            size=Record("typed", {"width": 400, "height": 200}),
            bboxes=source,
            editor_state=edited,
            last_incoming=None,
        )["regions"]
        == source
    )


def test_canvas_elements_preserve_text_palette_and_reverse_coordinates():
    result = CreateBoundingBoxes.execute(
        size=Record("typed", {"width": 400, "height": 200}),
        bboxes=[
            {
                "type": "obj",
                "bbox": [800, 750, 100, 250],
                "text": "Hello",
                "desc": "Sign",
                "color_palette": ["#ff0000", "#aabbcc"],
            }
        ],
    )
    assert result["regions"] == Regions(
        (
            (
                RegionItem(
                    Region(100, 20, 200, 140),
                    "Sign",
                    properties={"text": "Hello", "colors": ["#ff0000", "#aabbcc"]},
                ),
            ),
        ),
        (200, 400),
    )
    assert result["elements"] == [
        {
            "type": "text",
            "bbox": [100, 250, 800, 750],
            "text": "Hello",
            "desc": "Sign",
            "color_palette": ["#FF0000", "#AABBCC"],
        }
    ]
    preview = np.asarray(result["preview"])
    np.testing.assert_array_equal(preview[0, 20, 150], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        preview[0, 20, 250], np.asarray([170, 187, 204], dtype=np.float32) / 255
    )
    np.testing.assert_array_equal(preview[0, 180, 350], np.full(3, np.float32(32 / 255)))


def test_canvas_empty_input_keeps_saved_state_and_background_preview():
    background = np.ones((1, 30, 70, 3), dtype=np.float32)
    result = CreateBoundingBoxes.execute(
        size=Record("image", {"image": background}), editor_state=[], bboxes=" "
    )
    assert result["regions"] == Regions(((),), (30, 70))
    assert result["elements"] == []
    np.testing.assert_array_equal(result["preview"], np.full((1, 30, 70, 3), np.float32(63 / 255)))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("not JSON", "bboxes string input is not valid JSON"),
        ({"unknown": 1}, "bboxes dict must be a bounding box"),
        ([123], "bboxes list must contain bounding boxes or elements"),
        (4, "bboxes input must be bounding boxes, elements, or a JSON string"),
        ([{"bbox": [0, 0, "bad", 1]}], "bboxes element 'bbox' must contain four numbers"),
    ],
)
def test_canvas_reports_reference_input_errors(value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CreateBoundingBoxes.execute(
            size=Record("typed", {"width": 400, "height": 200}), bboxes=value
        )
