"""Operation logs keep independent outcomes even when work overlaps."""

from collections.abc import Mapping

import pytest
from dinkster_pack_helpers.operation_logs import loading
from dinkster_sampling import progress
from dinkster_schema import use_reporter


def test_failed_load_and_successful_sampler_keep_separate_results(monkeypatch: pytest.MonkeyPatch):
    times = iter((10.0, 12.5))
    monkeypatch.setattr(progress, "monotonic", lambda: next(times))
    logs: list[Mapping[str, object]] = []
    with (
        use_reporter(lambda name, data, blob: logs.append(data) if name == "log" else None),
        progress.sampling_callback() as callback,
    ):
        callback(0, None, None, 2)
        with pytest.raises(RuntimeError, match="load failed"), loading("VAE"):
            raise RuntimeError("load failed")
        callback(1, None, None, 2)

    start, load, stopped, sampled = logs
    assert start["operationId"] == sampled["operationId"] != load["operationId"]
    assert load["operationId"] == stopped["operationId"]
    assert (stopped["operationState"], stopped["message"]) == ("stopped", "Stopped loading VAE")
    assert (sampled["operationState"], sampled["message"]) == (
        "completed",
        "Sampled 2 steps in 2.5s",
    )
