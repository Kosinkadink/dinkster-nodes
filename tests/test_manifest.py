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
            if Version(specifier.version.rstrip(".*")).is_devrelease:
                assert path.parent.name == "dinkster-nodes-models", (
                    f"{path}: development runtime bound: {value}"
                )
                assert str(specifier) == ">=0.0.23.dev1836", (
                    f"{path}: unsupported development runtime bound: {value}"
                )
                assert "!=0.0.23" in {str(bound) for bound in SpecifierSet(value)}, (
                    f"{path}: development runtime must exclude incompatible Stable: {value}"
                )
