from types import SimpleNamespace

import torch
from dinkster_api.v1 import Region, initialize_inference_process
from dinkster_vision_rtdetr import RTDETR_detect


def test_detection_filters_before_ranking_and_preserves_empty_frames(monkeypatch):
    initialize_inference_process()
    monkeypatch.setattr("dinkster_inference.model_management.load_model_gpu", lambda model: None)

    def detect(images, size):
        assert size == (16, 10)
        frame = {
            "scores": torch.tensor([0.625, 0.75, 1.0, 0.875]),
            "labels": torch.tensor([0, 0, 1, 0]),
            "boxes": torch.tensor([[0, 0, 1, 1], [2, 3, 7, 5], [0, 1, 9, 9], [1, 4, 9, 7]]),
        }
        return [frame, dict(frame, scores=torch.full((4,), 0.5))]

    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=detect))
    regions = RTDETR_detect.execute(
        model=model,
        image=torch.zeros(2, 10, 16, 3),
        threshold=0.5,
        class_name="person",
        max_detections=2,
    )["regions"]
    assert regions.image_size == (10, 16)
    first, second = regions.frames
    assert not second
    assert [(item.score, item.box) for item in first] == [
        (0.875, Region(1, 4, 8, 3)),
        (0.75, Region(2, 3, 5, 2)),
    ]
