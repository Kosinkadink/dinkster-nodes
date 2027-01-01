from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

# Published engine/API releases and the development source they qualified.
# Extend this map when a release sorts above development builds it does not contain.
ENGINE_RELEASE_BASELINES = {Version("0.0.23"): Version("0.0.23.dev1827")}


@pytest.mark.parametrize("path", sorted(Path("packages").glob("*/*.toml")))
def test_official_runtime_requirements_do_not_pin_engine_builds(path: Path) -> None:
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    pack = document.get("pack", {})
    project = document.get("project", {})
    library = document.get("tool", {}).get("dinkster", {})
    if not pack and not (path.parent / "dinkster-pack.toml").exists():
        if library.get("official-library") is not True:
            return
    if pack:
        metadata = tomllib.loads(path.with_name("pyproject.toml").read_text(encoding="utf-8"))
        (api,) = [
            req
            for req in map(Requirement, metadata["project"]["dependencies"])
            if canonicalize_name(req.name) == "dinkster-api"
        ]
        bounds = SpecifierSet(pack["engine"])
        assert api.marker is None and api.specifier == bounds, path
        (floor,) = [Version(s.version) for s in bounds if s.operator == ">="]
        # Earlier engines select the split packs and give Video ownership of OPTICAL_FLOW.
        assert floor >= Version("0.0.28"), path
        assert bounds.contains(floor, prereleases=True), path
    requirements = [*pack.get("requires", []), *project.get("dependencies", [])]
    ranges = [("dinkster", value) for value in (pack.get("engine"), library.get("engine")) if value]
    for value in requirements:
        requirement = Requirement(value)
        runtime = canonicalize_name(requirement.name)
        if runtime in {
            "dinkster",
            "dinkster-api",
            "dinkster-engine",
            "dinkster-inference",
        }:
            assert requirement.url is None, f"{path}: source-pinned runtime: {value}"
            ranges.append((runtime, str(requirement.specifier)))
    for runtime, value in ranges:
        allowed = SpecifierSet(value)
        for specifier in allowed:
            assert specifier.operator not in {"==", "==="}, f"{path}: exact runtime pin: {value}"
            minimum = Version(specifier.version.rstrip(".*"))
            if not minimum.is_devrelease:
                continue
            assert specifier.operator == ">=", (
                f"{path}: development runtime bounds must be minimums: {value}"
            )
            if runtime != "dinkster-inference":
                for release, baseline in ENGINE_RELEASE_BASELINES.items():
                    if baseline < minimum < release:
                        assert not allowed.contains(release, prereleases=True), (
                            f"{path}: runtime must exclude incompatible {release}: {value}"
                        )
