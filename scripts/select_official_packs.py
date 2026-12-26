"""Select manifest-versioned official packs from a committed push range or pack tag."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path, PurePosixPath

from dinkster_registry import validate_version
from dinkster_schema import PackCompatibility, validate_name
from dinkster_workers import load_manifest
from dinkster_workers.manifest import PackDependency
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

from scripts.build_official_packs import is_official_pack_manifest, official_library


@dataclass(frozen=True)
class PublicationPlan:
    releases: tuple[tuple[str, ...], ...]
    validation: tuple[str, ...]


def _shared_inputs(
    root: Path, before: str, head: str, projects: dict[str, tuple[str, str]]
) -> bool:
    if before == "0" * 40:
        return True
    changed = (
        subprocess.check_output(
            ["git", "-C", str(root), "diff", "--no-renames", "--name-only", "-z", before, head]
        )
        .decode()
        .split("\0")
    )
    bumps = {}
    for path in changed:
        if path in {"pyproject.toml", ".github/workflows/ci.yml"} or path.startswith("scripts/"):
            return True
        if (
            is_official_pack_manifest(PurePosixPath(path))
            and path.rsplit("/", 1)[0] not in projects
        ):
            return True
        if not (path.startswith("packages/") and path.endswith("/pyproject.toml")):
            continue
        directory = path.rsplit("/", 1)[0]
        if directory not in projects:
            return True
        name, version = projects[directory]
        try:
            old, new = [
                tomllib.loads(
                    subprocess.check_output(
                        ["git", "-C", str(root), "show", f"{rev}:{path}"]
                    ).decode()
                )
                for rev in (before, head)
            ]
            previous = old["project"]["version"]
            old["project"]["version"] = version
        except (subprocess.CalledProcessError, KeyError):
            return True
        if old != new or new["project"]["name"] != name:
            return True
        bumps[(name, directory, previous)] = version
    if "uv.lock" not in changed:
        return False
    try:
        old_lock, new_lock = [
            tomllib.loads(
                subprocess.check_output(["git", "-C", str(root), "show", f"{rev}:uv.lock"]).decode()
            )
            for rev in (before, head)
        ]
    except subprocess.CalledProcessError:
        return True
    for row in old_lock.get("package", []):
        key = (row["name"], row["source"].get("editable"), row.get("version"))
        if key in bumps:
            row["version"] = bumps[key]
    return old_lock != new_lock


class UnmetRequirement(ValueError):
    """A declared requirement cannot be satisfied by this target catalog."""


def require_target_api(name: str, requirement: Requirement, engine: dict) -> None:
    """The workspace API wheel can have a different version from the engine."""
    if requirement.url or requirement.extras or requirement.marker:
        raise ValueError(f"{name}: engine API requirements must be unconditional version ranges")
    wheels = [
        row["name"]
        for row in engine["artifacts"]
        if row["name"].endswith(".whl") and parse_wheel_filename(row["name"])[0] == "dinkster-api"
    ]
    if len(wheels) != 1 or wheels[0] not in engine.get("workspaceWheels", wheels):
        raise ValueError("target engine must select exactly one dinkster-api wheel")
    version = parse_wheel_filename(wheels[0])[1]
    if not requirement.specifier.contains(version, prereleases=True):
        raise UnmetRequirement(f"{name} requires {requirement}; target API provides {version}")


def require_library_target(
    name: str, version: str, engine_range: str | None, requirements: tuple[str, ...], engine: dict
) -> None:
    # A retained library may be older than the checkout. Its native lock carries
    # the engine range; the wheel itself carries the API requirements.
    if not engine_range:
        raise ValueError(f"{name}: missing library engine range")
    PackCompatibility(version, engine_range).require_engine(name, engine["version"])
    for requirement in map(Requirement, requirements):
        if canonicalize_name(requirement.name) == "dinkster-api":
            require_target_api(name, requirement, engine)


@dataclass(frozen=True)
class CandidateGroups:
    releases: tuple[tuple[str, ...], ...]
    shared: bool
    versions: dict[str, str]
    dependencies: dict[str, list[PackDependency]]
    compatibility: dict[str, PackCompatibility]
    shared_wheels: dict[str, list[Requirement]]

    def plan(self, pack: str | None = None, *, engine: dict | None = None) -> PublicationPlan:
        groups = self.releases
        if pack is not None:
            groups = tuple(group for group in groups if pack in group)
            if not groups:
                raise ValueError(f"{pack} is not a changed release candidate")
        impacted = {name for group in groups for name in group}
        if self.shared:
            impacted = set(self.versions)
        else:
            # Expand consumers first. Two consumers sharing a provider are independent.
            while (
                consumers := {
                    name
                    for name, deps in self.dependencies.items()
                    if any(d.pack in impacted for d in deps)
                }
                - impacted
            ):
                impacted.update(consumers)
        return PublicationPlan(groups, self.providers(impacted, engine))

    def providers(self, impacted: set[str], engine: dict | None) -> tuple[str, ...]:
        pending = sorted(impacted)
        graph: dict[str, list[str]] = {}
        while pending:
            name = pending.pop()
            if name in graph:
                continue
            if engine is not None and name in self.compatibility:
                try:
                    self.compatibility[name].require_engine(name, engine["version"])
                except ValueError as exc:
                    raise UnmetRequirement(str(exc)) from exc
            if engine is not None:
                for requirement in self.shared_wheels.get(name, ()):
                    provider = canonicalize_name(requirement.name)
                    if provider == "dinkster-api":
                        require_target_api(name, requirement, engine)
                        continue
                    for variant, selection in sorted(engine["dependencies"].items()):
                        versions = [
                            w["version"] for w in selection["wheels"] if w["name"] == provider
                        ]
                        if len(versions) > 1:
                            raise ValueError(f"{variant}: ambiguous {provider} selection")
                        if not versions or not requirement.specifier.contains(
                            versions[0], prereleases=True
                        ):
                            raise UnmetRequirement(
                                f"{name} requires {requirement}; {variant} provides "
                                f"{versions[0] if versions else 'no matching wheel'}"
                            )
            graph[name] = []
            for dep in self.dependencies[name]:
                provider = self.versions.get(dep.pack)
                if provider is None or not dep.accepts(provider):
                    raise UnmetRequirement(
                        f"{name} requires {dep.pack}{dep.version}; "
                        f"found {provider or 'no matching pack'}"
                    )
                graph[name].append(dep.pack)
                pending.append(dep.pack)
        TopologicalSorter(graph).prepare()
        return tuple(sorted(graph))


def candidate_groups(root: Path, before: str) -> CandidateGroups:
    """Read the complete catalog before resolving dependencies within each group."""
    if re.fullmatch(r"[0-9a-f]{40}", before) is None:
        raise ValueError("publication base must be a full Git commit identity")
    head, tracked, packs, libraries, dependencies, compatibility, shared_wheels = _catalog(root)
    # A new branch has no release delta. Inventory and validation still cover everything.
    changed = (
        set()
        if before == "0" * 40
        else set(_changed(root, before, head, tracked, packs, libraries, True, False))
    )
    versions = {name: info[2] for name, info in packs.items()}
    projects = {str(directory): (name, version) for name, (directory, _, version) in packs.items()}
    # Form independent units before checking providers, so a broken unit can be held back.
    links = {}
    for name in sorted(changed):
        # An unchanged intermediary still binds changed consumers to changed providers.
        providers: set[str] = set()
        pending = [name]
        while pending:
            for dep in dependencies.get(pending.pop(), ()):
                if dep.pack not in providers:
                    providers.add(dep.pack)
                    pending.append(dep.pack)
        links[name] = sorted(providers & changed)
    groups: list[list[str]] = []
    for name in TopologicalSorter(links).static_order():
        coupled = [group for group in groups if set(group).intersection(links[name])]
        groups = [group for group in groups if group not in coupled]
        groups.append([provider for group in coupled for provider in group] + [name])
    shared = bool(changed & libraries) or _shared_inputs(root, before, head, projects)
    return CandidateGroups(
        tuple(sorted(map(tuple, groups))),
        shared,
        versions,
        dependencies,
        compatibility,
        shared_wheels,
    )


def publication_plan(root: Path, before: str, *, pack: str | None = None) -> PublicationPlan:
    return candidate_groups(root, before).plan(pack)


def publication_selection(root: Path, before: str) -> tuple[str, ...]:
    return tuple(
        sorted(name for group in candidate_groups(root, before).releases for name in group)
    )


def validation_selection(root: Path, before: str) -> tuple[str, ...]:
    return publication_plan(root, before).validation


def select_packs(
    root: Path,
    *,
    before: str | None = None,
    tag: str | None = None,
    unpublished_at: str | None = None,
    version_changes_only: bool = False,
    exclude_tests: bool = False,
) -> tuple[str, ...]:
    """Select committed identities by changed source, exact tag or absent public version."""
    if sum(value is not None for value in (before, tag, unpublished_at)) != 1:
        raise ValueError("select one push base, pack tag or public registry")
    if version_changes_only and before is None:
        raise ValueError("version changes require a push base")
    if before is not None and re.fullmatch(r"[0-9a-f]{40}", before) is None:
        raise ValueError("push base must be a full Git commit identity")
    head, tracked, packs, libraries, *_ = _catalog(root)
    if unpublished_at is not None:
        published = published_versions(unpublished_at, set(packs))
        return tuple(
            sorted(
                name for name, (_, _, version) in packs.items() if (name, version) not in published
            )
        )
    if tag is not None:
        selected = [
            name for name, (_, _, version) in packs.items() if tag == f"pack/{name}/v{version}"
        ]
        if not selected:
            raise ValueError("pack tag must name an official id and its declared version")
        return tuple(selected)
    assert before is not None
    return _changed(
        root, before, head, tracked, packs, libraries, exclude_tests, version_changes_only
    )


def _catalog(root: Path):
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    tracked = (
        subprocess.check_output(
            ["git", "-C", str(root), "ls-tree", "-r", "--name-only", "-z", head, "--", "packages"]
        )
        .decode()
        .split("\0")
    )
    vision = PurePosixPath("packages/dinkster-nodes-vision")
    packs = {}
    libraries = set()
    dependencies: dict[str, list[PackDependency]] = {}
    compatibility = {}
    requirements = {}
    projects = {}
    with tempfile.TemporaryDirectory(prefix="official-pack-selection-") as directory:
        manifest_path = Path(directory) / "dinkster-pack.toml"
        for name in tracked:
            path = PurePosixPath(name)
            if path.name == "pyproject.toml" and len(path.parts) == 3:
                project = tomllib.loads(
                    subprocess.check_output(
                        ["git", "-C", str(root), "show", f"{head}:{name}"]
                    ).decode("utf-8")
                )
                if (
                    is_official_pack_manifest(path.with_name("dinkster-pack.toml"))
                    and path.parent != vision
                ):
                    projects[path.parent] = (
                        project["project"]["name"],
                        project["project"]["version"],
                    )
                if identity := official_library(project):
                    library, version = identity
                    if f"{path.parent}/dinkster-pack.toml" in tracked or library in packs:
                        raise ValueError("official library duplicates a pack identity")
                    libraries.add(library)
                    packs[library] = (path.parent, path.parent, version)
                    compatibility[library] = PackCompatibility(
                        version, project["tool"]["dinkster"].get("engine", "")
                    )
                    dependencies[library] = []
                    requirements[library] = project["project"].get("dependencies", [])
                continue
            if not is_official_pack_manifest(path):
                continue
            manifest_path.write_bytes(
                subprocess.check_output(["git", "-C", str(root), "show", f"{head}:{name}"])
            )
            manifest = load_manifest(manifest_path)
            if manifest.compatibility is None or manifest.publisher != "dinkster":
                raise ValueError(f"official pack {manifest.name} lacks publication declarations")
            if manifest.name in packs:
                raise ValueError(f"duplicate official pack identity: {manifest.name}")
            source = vision / "src" / manifest.nodes_entry.partition(":")[0].replace(".", "/")
            packs[manifest.name] = (path.parent, source, manifest.compatibility.version)
            dependencies[manifest.name] = list(manifest.dependencies)
            compatibility[manifest.name] = manifest.compatibility
            requirements[manifest.name] = manifest.requires
    identities = {
        directory: (name, version)
        for name, (directory, _, version) in packs.items()
        if name not in libraries and directory.parent != vision
    }
    if identities != projects:
        raise ValueError("official pack manifest and project identities differ")
    shared_wheels: dict[str, list[Requirement]] = {}
    for name, values in requirements.items():
        for requirement in map(Requirement, values):
            provider = canonicalize_name(requirement.name)
            if provider in libraries or provider == "dinkster-pack-helpers":
                dependencies[name].append(PackDependency(provider, str(requirement.specifier)))
            # The API is unconditional. Other markers belong to the native resolver.
            if requirement.marker is not None and provider != "dinkster-api":
                continue
            if provider in {"dinkster-api", "dinkster-inference", "comfy-kitchen", "comfy-aimdo"}:
                shared_wheels.setdefault(name, []).append(requirement)
    return head, tracked, packs, libraries, dependencies, compatibility, shared_wheels


def _changed(
    root: Path,
    before: str,
    head: str,
    tracked: list[str],
    packs: dict[str, tuple[PurePosixPath, PurePosixPath, str]],
    libraries: set[str],
    exclude_tests: bool,
    version_changes_only: bool,
) -> tuple[str, ...]:
    vision = PurePosixPath("packages/dinkster-nodes-vision")
    if before == "0" * 40:
        changed = tracked
    else:
        assert before is not None
        changed = (
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(root),
                    "diff",
                    "--name-only",
                    "--no-renames",
                    "-z",
                    before,
                    head,
                    "--",
                    "packages",
                ]
            )
            .decode()
            .split("\0")
        )
    selected = set()
    for name in filter(None, changed):
        path = PurePosixPath(name)
        # Official node wheels remove tests; library payloads come from their backend.
        if (
            exclude_tests
            and "tests" in path.parts[2:]
            and not any(path.is_relative_to(packs[library][0]) for library in libraries)
        ):
            continue
        matching = {
            pack
            for pack, (directory, source, _) in packs.items()
            if path.is_relative_to(directory)
            or directory.parent == vision
            and path.is_relative_to(source)
        }
        if path.is_relative_to(vision) and not matching:
            matching = {
                pack for pack, (directory, _, _) in packs.items() if directory.parent == vision
            }
        selected.update(matching)
    if version_changes_only and before != "0" * 40:
        assert before is not None
        previous_paths = (
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(root),
                    "ls-tree",
                    "-r",
                    "--name-only",
                    "-z",
                    before,
                    "--",
                    "packages",
                ]
            )
            .decode()
            .split("\0")
        )
        for pack in tuple(selected):
            directory, _, version = packs[pack]
            manifest = f"{directory}/" + (
                "pyproject.toml" if pack in libraries else "dinkster-pack.toml"
            )
            if manifest in previous_paths:
                previous = subprocess.check_output(
                    ["git", "-C", str(root), "show", f"{before}:{manifest}"]
                )
                old = tomllib.loads(previous.decode("utf-8"))
                if pack in libraries and official_library(old) is None:
                    continue
                if old["project" if pack in libraries else "pack"].get("version") == version:
                    selected.remove(pack)
    return tuple(sorted(selected))


def published_versions(registry: str, names: set[str]) -> set[tuple[str, str]]:
    """Read exact public identities without credentials or downloading wheel payloads."""
    from dinkster_supervisor.environment_downloads import read_metadata

    def document(path: str) -> dict:
        value = json.loads(read_metadata(registry, path))
        if (
            not isinstance(value, dict)
            or type(value.get("schemaVersion")) is not int
            or value["schemaVersion"] not in (1, 2)
            or not isinstance(value.get("items"), list)
            or any(not isinstance(row, dict) for row in value["items"])
        ):
            raise ValueError("publication requires a valid public static index")
        return value

    catalog = document("static/packs/index.json")
    releases = catalog["items"]
    if catalog["schemaVersion"] == 2:
        releases = []
        seen = set()
        for row in catalog["items"]:
            name, version = row.get("name"), row.get("latestVersion")
            if (
                not isinstance(name, str)
                or validate_name(name) is not None
                or not isinstance(version, str)
                or validate_version(version) is not None
                or name in seen
                or row.get("url") != f"packs/{name}/index.json"
            ):
                raise ValueError("publication static catalog has invalid pack identities")
            seen.add(name)
            if name not in names:
                continue
            pack = document("static/" + row["url"])
            if (
                pack["schemaVersion"] != 2
                or pack.get("name") != name
                or any(release.get("name") != name for release in pack["items"])
            ):
                raise ValueError("publication static per-pack index identity differs")
            releases.extend(pack["items"])
    published = set()
    for row in releases:
        name, version = row.get("name"), row.get("version")
        if (
            not isinstance(name, str)
            or validate_name(name) is not None
            or not isinstance(version, str)
            or validate_version(version) is not None
            or (name, version) in published
        ):
            raise ValueError("publication static index has invalid release identities")
        published.add((name, version))
    return published


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--before")
    selection.add_argument("--tag")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(
        json.dumps(
            publication_selection(root, args.before)
            if args.before is not None
            else select_packs(root, tag=args.tag)
        )
    )
