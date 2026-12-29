"""Seekable codec staging for saves that need a separate publication pass."""

import io
import tempfile
from collections.abc import Buffer, Generator
from contextlib import contextmanager
from typing import BinaryIO, cast

from dinkster_api.v1 import AssetError


class _Output(io.BufferedRandom):
    def __init__(self, raw: io.RawIOBase, limit: int) -> None:
        super().__init__(raw)
        self.limit = limit
        self.overflow = False

    def fileno(self) -> int:
        # Pillow can write directly to a descriptor, bypassing write().
        raise io.UnsupportedOperation("fileno")

    def write(self, buffer: Buffer, /) -> int:
        if self.tell() + memoryview(buffer).nbytes > self.limit:
            self.overflow = True
        self.check_limit()
        return super().write(buffer)

    def read(self, size: int | None = -1, /) -> bytes:
        # Even if the encoder consumed the callback error, never publish a prefix.
        self.check_limit()
        return super().read(size)

    def check_limit(self) -> None:
        if self.overflow:
            raise AssetError(f"encoded output exceeds limit of {self.limit} bytes")


@contextmanager
def media_output(limit: int) -> Generator[BinaryIO]:
    # Windows wraps the unbuffered file to manage its deletion.
    with (
        tempfile.TemporaryFile(buffering=0) as raw,
        _Output(cast(io.RawIOBase, getattr(raw, "file", raw)), limit) as stream,
    ):
        try:
            yield cast(BinaryIO, stream)
        finally:
            # PyAV can replace a write failure with a generic trailer error.
            stream.check_limit()
