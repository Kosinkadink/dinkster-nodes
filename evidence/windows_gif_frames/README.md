# Load Image returns every GIF frame twice on Windows

On Windows, Load Image returns a two-frame GIF as four frames: frames one and two,
then both again. One image pack test fails on it, on unchanged dinkster-nodes main:

```
packages/dinkster-nodes-image/tests/test_image_files.py::test_single_and_folder_loads_budget_decoder_separately_from_retained_pixels
packages\dinkster-nodes-image\tests\test_image_files.py:349: AssertionError
assert torch.Size([4, 16, 32]) == (2, 16, 32)
```

`pytest_main_7c89f12b_windows.txt` is that run on main
7c89f12bafcaab4bf8bca2dd79755fd7e3c50b27 (listed in `nodes_main_head.txt`), with the
versions in `environment.txt`. The same test fails the same way on every branch cut
from main, so it is a baseline failure on this host and not a result of a change under
test. The hosted checks run this test on Linux, where it passes.

## Cause

The fault is in the engine package, not in the image pack: `dinkster` 0.0.25,
`dinkster_values/video_probe.py`, `open_video_container`. For a GIF it does three
things to the file handle it is given, in this order:

1. reads the first six bytes and sets the position back to the start;
2. memory-maps the handle's descriptor read-only to scan the frames
   (`gif_source_frames`), and closes the map;
3. hands the handle to PyAV to decode.

After step 1 the handle's buffer holds the whole 158-byte file and the descriptor
stands at the end of the file. On Windows the map in step 2 moves the descriptor back
to the start. The buffered reader does not know: PyAV receives the buffered 158 bytes,
and the next read, which should report the end of the file, delivers the file again.
PyAV decodes the frames a second time and numbers them on.

`gif_mmap_handle.py` shows this without the engine, with Pillow and PyAV only;
`gif_mmap_handle_windows.txt` is its output on this host:

| Handle state before decoding | Frame times PyAV returns |
| --- | --- |
| plain handle | 0, 10 |
| first bytes read, position set back | 0, 10 |
| descriptor mapped | 0, 10 |
| first bytes read, position set back, descriptor mapped | 0, 10, 20, 30 |
| the same on an unbuffered handle | 0, 10 |

Before the map the buffered position is 0 and the descriptor position 158; after the
map both are 0.

## What it affects

Any GIF read through `open_video_container` from a buffered handle on Windows, as far
as the file fits the handle's buffer after the first read. Load Image is the case the
test covers. Whether larger GIFs, preview and video probing are affected was not
checked. Setting the handle's position after the map, or scanning the frames before
anything is read through the handle, would keep buffer and descriptor in agreement;
neither was tried in the engine.

Windows 11 (10.0.26300), Python 3.14.10, PyAV 18.1.1, Pillow 13.0.0, torch 2.15.0+cpu
with no CUDA device visible.
