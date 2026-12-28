"""A buffered file handle read through PyAV after a read-only mmap of its descriptor.

Writes a two-frame GIF with Pillow and decodes it with PyAV from a Python file handle
in the states the engine's GIF decoding path puts the handle in: the first bytes read
and the position set back, then the descriptor memory-mapped read-only and the map
closed. Prints the presentation times of the frames PyAV returns in each state.

Usage: python gif_mmap_handle.py <output folder>
"""
import importlib.metadata as metadata
import mmap
import platform
import sys
from pathlib import Path

import av
from PIL import Image

folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
path = folder / "short.gif"
frames = [Image.new("RGB", (32, 16), (index * 7, 41, 97)) for index in range(2)]
frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)
options = {"min_delay": "1", "default_delay": "10"}


def decoded(handle):
    with av.open(handle, mode="r", options=options) as container:
        return [frame.pts for frame in container.decode(container.streams.video[0])]


def peek(handle):
    handle.read(6)
    handle.seek(0)


def map_descriptor(handle):
    with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        len(data)


print(platform.platform(), "python", sys.version.split()[0], "av", metadata.version("av"), "pillow", metadata.version("pillow"))
with Image.open(path) as image:
    print("Pillow frames", image.n_frames, "file bytes", path.stat().st_size)
with open(path, "rb") as handle:
    print("plain handle", decoded(handle))
with open(path, "rb") as handle:
    peek(handle)
    print("first bytes read, position set back", decoded(handle))
with open(path, "rb") as handle:
    map_descriptor(handle)
    print("descriptor mapped", decoded(handle))
with open(path, "rb") as handle:
    peek(handle)
    print("before the map: buffered position", handle.tell(), "descriptor position", handle.raw.tell())
    map_descriptor(handle)
    print("after the map: buffered position", handle.tell(), "descriptor position", handle.raw.tell())
    print("first bytes read, position set back, descriptor mapped", decoded(handle))
with open(path, "rb", buffering=0) as handle:
    peek(handle)
    map_descriptor(handle)
    print("the same on an unbuffered handle", decoded(handle))
