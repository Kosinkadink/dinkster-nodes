"""Post-processing nodes keep their source schemas and CPU behavior."""

from __future__ import annotations

import pytest
from dinkster_api.v1 import (
    Record,
)
from dinkster_media.image.ported.post_processing import (
    ColorTransfer,
)


def test_color_transfer_identity_strength_does_not_materialize_the_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = object()
    monkeypatch.setattr(
        "dinkster_media.image.ported.post_processing.materialize_image", lambda value: value
    )
    assert (
        ColorTransfer.execute(
            image_target=target,
            image_ref=None,
            method="histogram",
            source_stats=Record("per_frame", {}),
            strength=0.0,
        )["image"]
        is target
    )
