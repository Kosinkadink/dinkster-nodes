"""Report sampler callbacks without copying or inspecting the sampled tensors."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from time import monotonic

from dinkster_api.v1 import report_progress
from dinkster_pack_helpers.operation_logs import operation_log


@contextmanager
def sampling_callback(
    output: dict[str, object] | None = None,
) -> Generator[Callable[[int, object, object, int], None], None, None]:
    started = monotonic()
    done = 0

    def callback(step: int, x0: object, _samples: object, total: int) -> None:
        nonlocal done
        if output is not None:
            output["x0"] = x0
        if 0 <= step < total:
            done = step + 1
            report_progress(done, total, text="Sampling")

    def result(completed: bool) -> str:
        if not completed and not done:
            return f"Stopped sampling after {monotonic() - started:.1f}s"
        action = "Sampled" if completed else "Stopped sampling after"
        unit = "step" if done == 1 else "steps"
        return f"{action} {done} {unit} in {monotonic() - started:.1f}s"

    with operation_log("sampling", "Starting sampling", result):
        yield callback
