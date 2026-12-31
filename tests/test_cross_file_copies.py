"""Packs share code through libraries, without copying it or importing peer nodes."""

from __future__ import annotations

import ast
import io
import tokenize
from collections import defaultdict
from pathlib import Path

COPIED_LINES = 10
_SKIPPED_TOKENS = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
    tokenize.ENCODING,
}


def test_pack_implementations_are_independently_importable() -> None:
    packs = {p.parent.name for p in Path("packages").glob("dinkster-nodes-*/src/*/__init__.py")}
    for path in Path("packages").glob("*/src/**/*.py"):
        own = path.parts[3]
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                root = module.partition(".")[0]
                assert root == own or root not in packs, f"{path}:{node.lineno} imports {module}"


def _logical_lines(path: Path) -> list[tuple[int, str]]:
    # Layout, comments, docstrings and imports are not compared; names,
    # operators and literal values are.
    source = path.read_text("utf-8")
    ignored: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            ignored.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    lines: dict[int, list[str]] = defaultdict(list)
    number: int | None = None
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.NEWLINE:
            number = None
        if token.type not in _SKIPPED_TOKENS and token.start[0] not in ignored:
            if number is None:
                number = token.start[0]
            lines[number].append(token.string)
    return [(number, " ".join(tokens)) for number, tokens in sorted(lines.items())]


def test_no_code_is_copied_between_files() -> None:
    files = {
        str(path): _logical_lines(path) for path in sorted(Path("packages").glob("*/src/**/*.py"))
    }
    seen: dict[tuple[str, ...], tuple[str, int]] = {}
    copies = []
    for path, lines in files.items():
        values = [value for _, value in lines]
        for start in range(len(values) - COPIED_LINES + 1):
            window = tuple(values[start : start + COPIED_LINES])
            first = seen.setdefault(window, (path, start))
            if first[0] == path:
                continue
            other, offset = first
            if start and offset and values[start - 1] == files[other][offset - 1][1]:
                continue  # Reported once, where the copied block starts.
            copies.append(f"{other}:{files[other][offset][0]} and {path}:{lines[start][0]}")
    assert not copies, (
        f"The same {COPIED_LINES} or more logical lines are in two files. Move the code to "
        "dinkster_pack_helpers (or to the one pack that owns it) and import it:\n"
        + "\n".join(copies)
    )
