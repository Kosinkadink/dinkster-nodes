"""Operation logs keep independent outcomes even when work overlaps."""

from collections.abc import Callable, Mapping
from types import SimpleNamespace

import pytest
from dinkster_core.sampling import progress
from dinkster_core.sampling.standard_sampling import KSampler
from dinkster_pack_helpers.operation_logs import loading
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


def test_native_sampler_reports_only_known_steps(monkeypatch: pytest.MonkeyPatch):
    times = iter((1.0, 3.0, 4.0, 7.0))
    monkeypatch.setattr(progress, "monotonic", lambda: next(times))
    logs: list[Mapping[str, object]] = []

    def sample_native(*, seed: int, progress: Callable[[int, int], None], **kwargs: object):
        for step in range(5):
            if seed == 1 and step == 2:
                raise RuntimeError("interrupted")
            progress(step, 5)
        return {}

    def run(seed: int):
        KSampler.execute(
            model=SimpleNamespace(sample_native=sample_native),
            seed=seed,
            steps=5,
            cfg=1,
            sampler_name="euler",
            scheduler="simple",
            positive=[],
            negative=[],
            latent_image={},
            denoise=1,
        )

    steps = []

    def collect(name, data, blob):
        if name == "log":
            logs.append(data)
        elif name == "progress":
            steps.append((data["step"], data["total"]))

    with use_reporter(collect):
        run(0)
        assert steps == [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]
        steps.clear()
        with pytest.raises(RuntimeError, match="interrupted"):
            run(1)
        assert steps == [(1, 5), (2, 5)]
    start, completed, retry, stopped = logs
    assert start["operationId"] == completed["operationId"]
    assert retry["operationId"] == stopped["operationId"]
    assert completed["message"] == "Sampled 5 steps in 2.0s"
    assert stopped["message"] == "Stopped sampling after 2 steps in 3.0s"
