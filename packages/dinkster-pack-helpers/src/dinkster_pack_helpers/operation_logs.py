"""Keep each operation's start and result on one execution log line."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Literal
from uuid import uuid4

from dinkster_api.v1 import report_log


@contextmanager
def operation_log(
    kind: Literal["loading", "sampling"], start: str, result: Callable[[bool], str]
) -> Generator[None, None, None]:
    identity = {"operationId": uuid4().hex, "operationKind": kind}
    report_log("info", start, data={**identity, "operationState": "running"})
    completed = False
    try:
        yield
        completed = True
    finally:
        state = "completed" if completed else "stopped"
        report_log("info", result(completed), data={**identity, "operationState": state})


@contextmanager
def loading(name: str) -> Generator[None, None, None]:
    def result(completed: bool) -> str:
        return f"Loaded {name}" if completed else f"Stopped loading {name}"

    with operation_log("loading", f"Loading {name}", result):
        yield
