"""Report sampler callbacks without copying or inspecting the sampled tensors."""

from dinkster_api.v1 import report_progress
from dinkster_pack_helpers.operation_logs import OperationLog


class SamplingCallback:
    def __init__(self, output: dict[str, object] | None = None) -> None:
        self._output = output
        self._operation = OperationLog("sampling", "Starting sampling")
        self._completed_steps = 0

    def __call__(self, step: int, x0: object, _samples: object, total: int) -> None:
        if self._output is not None:
            self._output["x0"] = x0
        if not 0 <= step < total:
            return
        done = step + 1
        self._completed_steps = done
        report_progress(done, total, text="Sampling")

    def complete(self) -> None:
        self._operation.complete(
            lambda elapsed: f"Sampled {self._completed_steps} steps in {elapsed:.1f}s",
            data={"steps": self._completed_steps},
        )

    def stop(self) -> None:
        self._operation.stop(
            lambda elapsed: (
                f"Stopped sampling after {self._completed_steps} steps in {elapsed:.1f}s"
            ),
            data={"steps": self._completed_steps},
        )


def sampling_callback(output: dict[str, object] | None = None) -> SamplingCallback:
    return SamplingCallback(output)
