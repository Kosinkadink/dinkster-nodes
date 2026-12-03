"""The native DA3 declarations retain the fixed reference interface without Torch."""

import subprocess
import sys


def test_da3_discovery_does_not_import_tensor_runtime() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['dinkster_inference'] = None\n"
            "from dinkster_vision_depth_anything_3 import NODES\n"
            "nodes = [n for n in NODES if n.__module__.endswith('.depth_anything_3')]\n"
            "assert len(nodes) == 2\n"
            "assert all(n.define_schema() for n in nodes)\n",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
