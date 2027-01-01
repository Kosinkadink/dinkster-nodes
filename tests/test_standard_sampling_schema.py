"""Schema contracts for native standard sampler nodes."""

import os
import subprocess
import sys

from tools.cpu_environment import CPU_CUDA_VISIBLE_DEVICES


def test_native_sampling_choices_match_the_installed_upstream_engine() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import torch
from dinkster_inference_wire.process import initialize_inference_process
from dinkster_core.sampling.standard_sampling import KSampler
from dinkster_schema import ComboOption, ComboWidget

assert torch.cuda.device_count() == 0
assert not torch.cuda.is_available()
initialize_inference_process()
samplers = importlib.import_module("dinkster_inference.samplers")
schema = KSampler.schema()
for name, expected in (
    ("sampler_name", samplers.KSampler.SAMPLERS),
    ("scheduler", samplers.KSampler.SCHEDULERS),
):
    spec = schema.input(name)
    assert spec is not None and isinstance(spec.widget, ComboWidget)
    assert all(isinstance(option, ComboOption) for option in spec.widget.options)
    assert [option.value for option in spec.widget.options] == list(expected)
""",
        ],
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": CPU_CUDA_VISIBLE_DEVICES,
            "DINKSTER_ACCELERATOR": "cpu",
        },
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
