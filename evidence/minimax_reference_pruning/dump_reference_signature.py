"""Write everything the MiniMax H3 reference node declares to a JSON file.

Run it once per checkout or install and compare the two files. It covers the schema
(inputs, choices, groups, outputs, replacement rules) and the signatures of the calls
the node makes. CPU only, loads no model.
"""

import dataclasses
import enum
import hashlib
import inspect
import json
import sys
from pathlib import Path


def plain(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__name__,
            **{f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)},
        }
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [plain(v) for v in value]
        return sorted(items, key=json.dumps) if isinstance(value, (set, frozenset)) else items
    if callable(value):
        return (
            f"<callable {getattr(value, '__module__', '?')}.{getattr(value, '__qualname__', '?')}>"
        )
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return f"<{type(value).__name__} {value!r}>"


def source_sha256(module):
    text = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(text).hexdigest()


def main(out):
    import dinkster_minimax
    from dinkster_minimax import minimax_h3_reference, native

    node = minimax_h3_reference.MiniMaxH3ReferenceToVideo
    schema = node.schema()
    report = {
        "pack": dinkster_minimax.__file__,
        "schema": plain(schema),
        "execute": str(inspect.signature(node.execute)),
        "reference_prompt": str(inspect.signature(native.reference_prompt)),
        "sample_native": str(inspect.signature(native._Model.sample_native)),
        "reference_source_sha256": source_sha256(minimax_h3_reference),
        "native_source_sha256": source_sha256(native),
    }
    Path(out).write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    print(report["pack"], len(json.dumps(report["schema"])))  # noqa: T201


if __name__ == "__main__":
    main(sys.argv[1])
