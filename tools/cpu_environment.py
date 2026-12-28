"""CPU-only settings for test processes, including isolated pack children."""

import importlib.util
import os
import sys

# Windows CUDA treats an empty mask as unrestricted visibility.
CPU_CUDA_VISIBLE_DEVICES = "-1" if sys.platform == "win32" else ""


def check_cpu_environment() -> None:
    """Refuse Windows CPU tests if this interpreter can still see CUDA devices."""
    if sys.platform != "win32" or os.environ.get("DINKSTER_ACCELERATOR") != "cpu":
        return
    if importlib.util.find_spec("torch") is None:
        return
    import torch

    count = torch.cuda.device_count()
    if count != 0:
        raise RuntimeError(
            f"CPU tests refused: {sys.executable} sees {count} CUDA devices; "
            "set CUDA_VISIBLE_DEVICES=-1 before starting the interpreter"
        )
