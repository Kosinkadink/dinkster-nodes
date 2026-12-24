"""Print the SHA-256 of the frames the MiniMax H3 reference node builds from a video file.

Run it with the interpreter of each install that is compared. The reference node
decodes the clip with Load Video and resizes it itself; this calls the same two
steps and nothing else, on the CPU, without loading a model. Equal output on two
installs means their reference nodes start from identical pixels.
"""

import argparse
import hashlib
import json
from pathlib import Path


def main(reference: Path, width: int, height: int, length: int) -> None:
    from dinkster_api.v1 import video_from_source
    from dinkster_minimax import minimax_h3_reference
    from dinkster_video import video_load

    video = video_load.LoadVideo.execute(file=video_from_source(reference.read_bytes()))["video"]
    # The node reads as many reference frames as the output clip it sizes has.
    _, frame_count = minimax_h3_reference.empty_av_latent(width, height, length)
    frames = minimax_h3_reference._video_pixels(video, frame_count)
    report = {
        "file_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "frame_count": frame_count,
        "frames_shape": list(frames.shape),
        "frames_dtype": str(frames.dtype),
        "frames_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
        "reference_node": minimax_h3_reference.__file__,
        "load_video": video_load.__file__,
    }
    print(json.dumps(report, indent=1))  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--length", type=int, default=56)
    arguments = parser.parse_args()
    main(arguments.reference, arguments.width, arguments.height, arguments.length)
