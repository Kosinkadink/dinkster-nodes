"""Parse and check input values that several packs accept the same way."""

import math
from typing import cast


def finite_number(value: object, subject: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{subject} must be a number")
    try:
        result = float(cast("int | float", value))
    except OverflowError as exc:
        raise ValueError(f"{subject} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{subject} must be finite")
    return result


def parse_batch_indexes(
    value: str | list[int], *, size: int | None = None, skip_missing: bool = False
) -> list[int]:
    """Return the batch positions a comma-separated index list selects.

    With a size, negative positions count from the end, start:end:step ranges
    are expanded, and a position outside the batch raises IndexError unless
    skip_missing drops it. Without a size, positions are returned as written.
    """
    indexes: list[int] = []
    try:
        for token in value.split(",") if isinstance(value, str) else map(str, value):
            token = token.strip()
            if not token:
                continue
            if size is None or ":" not in token:
                index = int(token)
                if size is not None:
                    index = index + size if index < 0 else index
                    if not 0 <= index < size:
                        if skip_missing:
                            continue
                        raise IndexError("an index is outside the batch")
                indexes.append(index)
                continue
            parts = token.split(":")
            if len(parts) not in (2, 3):
                raise ValueError("a range needs start:end:step")
            bounds = [int(part) if part.strip() else None for part in parts]
            start, end = bounds[:2]
            step = bounds[2] if len(bounds) == 3 and bounds[2] is not None else 1
            if step == 0:
                raise ValueError("a range step cannot be zero")
            # Select the clipped range before applying its step, as VHS does.
            indexes.extend(range(size)[start:end][::step])
    except ValueError as exc:
        raise ValueError(
            "indexes must be whole numbers or start:end:step ranges with a nonzero step"
        ) from exc
    return indexes
