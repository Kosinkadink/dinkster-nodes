import os
import subprocess
import sys


def test_cpu_worker_reports_memory_without_loading_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from dinkster_models.memory_telemetry import vram_telemetry_snapshot

assert vram_telemetry_snapshot() == {}
assert 'torch' not in sys.modules
""",
        ],
        env={**os.environ, "DINKSTER_ACCELERATOR": "cpu", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
