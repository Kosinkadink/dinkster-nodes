"""Cold public contracts for world-space camera construction."""

from __future__ import annotations

import subprocess
import sys


def test_camera_info_discovery_does_not_import_inference_or_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['dinkster_inference'] = None\n"
            "from dinkster_3d.camera_info import CreateCameraInfo\n"
            "assert CreateCameraInfo.schema().node_type == 'dinkster.3d.create_camera_info'\n",
        ],
        check=True,
    )
