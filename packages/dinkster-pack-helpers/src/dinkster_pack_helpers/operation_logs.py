"""One updating execution-log row for a long-running pack operation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import Literal
from uuid import uuid4

from dinkster_api.v1 import report_log

OperationKind = Literal["loading", "sampling"]
OperationState = Literal["running", "completed", "stopped"]
OperationMessage = str | Callable[[float], str]


@dataclass
class OperationLog:
    """Reports an operation start and its one terminal update."""

    kind: OperationKind
    message: str
    stopped_message: str | None = None
    operation_id: str = field(default_factory=lambda: uuid4().hex)
    _started_at: float = field(init=False)
    _finished: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._started_at = monotonic()
        self._report("running", self.message)

    def __enter__(self) -> OperationLog:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        if exc_type is None:
            self.complete()
        else:
            self.stop(self.stopped_message)
        return False

    def complete(
        self, message: OperationMessage | None = None, *, data: dict[str, object] | None = None
    ) -> None:
        self._finish("completed", message or self.message, data)

    def stop(
        self, message: OperationMessage | None = None, *, data: dict[str, object] | None = None
    ) -> None:
        self._finish("stopped", message or self.message, data)

    def _finish(
        self, state: OperationState, message: OperationMessage, data: dict[str, object] | None
    ) -> None:
        if self._finished:
            return
        self._finished = True
        elapsed_seconds = monotonic() - self._started_at
        self._report(
            state,
            message(elapsed_seconds) if callable(message) else message,
            {"elapsedSeconds": elapsed_seconds, **(data or {})},
        )

    def _report(
        self, state: OperationState, message: str, data: dict[str, object] | None = None
    ) -> None:
        report_log(
            "info",
            message,
            data={
                "operationId": self.operation_id,
                "operationKind": self.kind,
                "operationState": state,
                **(data or {}),
            },
        )
