"""Report sampler callbacks without copying or inspecting the sampled tensors."""

from collections.abc import Callable

from dinkster_api.v1 import pack_logger, report_progress

_log = pack_logger("dinkster-sampling")


def sampling_callback(
    output: dict[str, object] | None = None,
) -> Callable[[int, object, object, int], None]:
    _log.info("Starting sampling")
    last_quarter = -1

    def callback(step: int, x0: object, _samples: object, total: int) -> None:
        nonlocal last_quarter
        if output is not None:
            output["x0"] = x0
        if not 0 <= step < total:
            return
        done = step + 1
        report_progress(done, total, text="Sampling")
        quarter = 4 * done // total
        if quarter > last_quarter:
            _log.info("Sampling step %d/%d", done, total)
            last_quarter = quarter

    return callback
