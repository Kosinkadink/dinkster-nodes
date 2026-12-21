from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version


@pytest.mark.parametrize("path", sorted(Path("packages").glob("*/*.toml")))
def test_official_runtime_requirements_do_not_pin_engine_builds(path: Path) -> None:
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    pack = document.get("pack", {})
    project = document.get("project", {})
    library = document.get("tool", {}).get("dinkster", {})
    if not pack and not (path.parent / "dinkster-pack.toml").exists():
        if library.get("official-library") is not True:
            return
    requirements = [*pack.get("requires", []), *project.get("dependencies", [])]
    ranges = [value for value in (pack.get("engine"), library.get("engine")) if value]
    for value in requirements:
        requirement = Requirement(value)
        if canonicalize_name(requirement.name) in {
            "dinkster",
            "dinkster-api",
            "dinkster-engine",
            "dinkster-inference",
        }:
            assert requirement.url is None, f"{path}: source-pinned runtime: {value}"
            ranges.append(str(requirement.specifier))
    for value in ranges:
        for specifier in SpecifierSet(value):
            assert specifier.operator not in {"==", "==="}, f"{path}: exact runtime pin: {value}"
            assert (
                not Version(specifier.version.rstrip(".*")).is_devrelease
                or specifier.operator == ">="
            ), f"{path}: development runtime bounds must be forward-compatible minimums: {value}"
