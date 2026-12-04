"""Native MediaPipe declarations preserve the fixed reference without Torch."""

import subprocess
import sys


def test_mediapipe_discovery_is_torch_free() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['dinkster_inference'] = None\n"
            "from dinkster_vision_mediapipe import NODES\n"
            "modules = ('.mediapipe', '.mediapipe_detection')\n"
            "nodes = [n for n in NODES if n.__module__.endswith(modules)]\n"
            "assert len(nodes) == 4\n"
            "assert all(n.define_schema() for n in nodes)\n",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
