"""Audio file nodes are discoverable without importing the tensor runtime."""

import subprocess
import sys


def test_native_audio_io_cold_discovery() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch']=None; sys.modules['dinkster_inference']=None; "
            "from dinkster_audio import NODES; "
            "assert {'dinkster.audio.load_audio','dinkster.audio.preview_audio'} "
            "<= {n.schema().node_type for n in NODES}; "
            "assert not any(n.startswith('dinkster_inference.') for n in sys.modules)",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
