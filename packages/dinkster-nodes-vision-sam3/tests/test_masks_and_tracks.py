from types import SimpleNamespace

import torch
from dinkster_api.v1 import Region, RegionItem, Regions, initialize_inference_process
from dinkster_vision_sam3 import SAM3_Detect, SAM3_VideoTrack


def test_detection_combines_masks_and_keeps_empty_frames(monkeypatch):
    initialize_inference_process()
    monkeypatch.setattr("dinkster_inference.model_management.load_model_gpu", lambda model: None)

    def segment(frame, *, box_inputs):
        mask = torch.zeros(1, 1, 2, 8)
        mask[0, 0, 0, 1 if box_inputs[0, 0, 0] < 504 else 6] = 1
        return mask

    sam = SimpleNamespace(forward_segment=segment)
    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=sam, get_dtype=lambda: torch.float32)
    )
    boxes = (RegionItem(Region(1, 0, 1, 1)), RegionItem(Region(6, 0, 1, 1)))
    result = SAM3_Detect.execute(
        model=model,
        image=torch.zeros(2, 2, 8, 3),
        regions=Regions((boxes, ())),
        refine_iterations=1,
    )
    expected = torch.zeros(2, 2, 8)
    expected[0, 0, [1, 6]] = 1
    torch.testing.assert_close(result["masks"], expected)
    assert [len(frame) for frame in result["regions"].frames] == [2, 0]


def test_track_ids_follow_objects_across_frames(monkeypatch):
    initialize_inference_process()
    monkeypatch.setattr("dinkster_inference.model_management.load_model_gpu", lambda model: None)

    def track(**kwargs):
        masks = torch.tensor(
            [[[[1], [0]], [[0], [64]]], [[[2], [0]], [[0], [32]]]], dtype=torch.uint8
        )
        return {"packed_masks": masks, "scores": [0.75, 0.5]}

    tracker = SimpleNamespace(forward_video=track)
    model = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=tracker, get_dtype=lambda: torch.float32)
    )
    regions = SAM3_VideoTrack.execute(
        model=model, images=torch.zeros(2, 2, 8, 3), initial_mask=torch.ones(1, 2, 8)
    )["regions"]
    assert [
        [(item.track_id, item.box.x, item.score) for item in frame] for frame in regions.frames
    ] == [
        [(0, 0, 0.75), (1, 6, 0.5)],
        [(0, 1, 0.75), (1, 5, 0.5)],
    ]
