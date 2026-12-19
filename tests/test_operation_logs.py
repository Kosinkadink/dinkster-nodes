"""Operation log reports replace their own running row."""

import pytest
from dinkster_pack_helpers import operation_logs
from dinkster_sampling import progress


def test_sampling_log_reports_one_running_and_terminal_operation(monkeypatch) -> None:
    records: list[tuple[str, str, dict[str, object]]] = []
    progress_updates: list[tuple[int, int, str]] = []
    times = iter((10.0, 12.5))
    monkeypatch.setattr(operation_logs, "monotonic", lambda: next(times))
    monkeypatch.setattr(
        operation_logs,
        "report_log",
        lambda level, message, *, data: records.append((level, message, data)),
    )
    monkeypatch.setattr(
        progress,
        "report_progress",
        lambda step, total, *, text: progress_updates.append((step, total, text)),
    )

    callback = progress.sampling_callback()
    callback(0, object(), object(), 4)
    callback(3, object(), object(), 4)
    callback.complete()

    assert progress_updates == [(1, 4, "Sampling"), (4, 4, "Sampling")]
    assert [message for _, message, _ in records] == [
        "Starting sampling",
        "Sampled 4 steps in 2.5s",
    ]
    assert [data["operationState"] for _, _, data in records] == ["running", "completed"]
    assert records[0][2]["operationId"] == records[1][2]["operationId"]
    assert records[1][2]["operationKind"] == "sampling"
    assert records[1][2]["elapsedSeconds"] == 2.5
    assert records[1][2]["steps"] == 4


def test_loading_error_replaces_its_running_log_with_stopped(monkeypatch) -> None:
    records: list[tuple[str, str, dict[str, object]]] = []
    monkeypatch.setattr(operation_logs, "monotonic", lambda: 10.0)
    monkeypatch.setattr(
        operation_logs,
        "report_log",
        lambda level, message, *, data: records.append((level, message, data)),
    )

    with pytest.raises(RuntimeError, match="load failed"):
        with operation_logs.OperationLog("loading", "Loading VAE", "Stopped loading VAE"):
            raise RuntimeError("load failed")

    assert [message for _, message, _ in records] == ["Loading VAE", "Stopped loading VAE"]
    assert [data["operationState"] for _, _, data in records] == ["running", "stopped"]
    assert records[0][2]["operationId"] == records[1][2]["operationId"]
