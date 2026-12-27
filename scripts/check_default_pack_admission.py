"""Resolve registry defaults and run the registry scanner against this engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import tomllib
from dataclasses import replace
from graphlib import TopologicalSorter
from pathlib import Path

from dinkster_registry import LockedPack, Lockfile, artifact_digest, unpack_artifact
from dinkster_registry.archive_admission import (
    ProbeSettings,
    StageResult,
    _run_probe_process,
    admission_timing,
    run_doctor_static,
    run_fast_security,
    run_ingest_integrity,
    run_locked_probe,
    run_manifest_admission,
)
from dinkster_registry.install import InstallError
from dinkster_store import pack_archive_path
from dinkster_workers import load_manifest
from dinkster_workers.pack_environment import venv_python
from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock
from dinkster_workers.pack_wheel import pack_manifest_path
from dinkster_workers.sandbox import build_probe_bwrap_command, detect_probe_jail
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from dinkster.installer import http_registry_fetcher
from dinkster.registries import (
    NamedRegistry,
    RegistryConfig,
    StaticPackIndex,
    prepare_registry_sources,
    read_registry_pack_locks,
    registry_source_lock,
    resolve_release,
)
from scripts.build_official_packs import build, library_metadata, official_library
from scripts.prepare_admission_engine import read_runtime
from scripts.run_selected_pack_tests import run_selected_tests, selected_library_wheels
from scripts.select_official_packs import validation_selection


def admission_groups(names: list[str]) -> list[list[str]]:
    heavy = ("dinkster-3d", "dinkster-image", "dinkster-video", "dinkster-audio")
    groups = [[name] for name in heavy if name in names]
    remaining = [name for name in names if name not in heavy]
    groups.extend(remaining[index::3] for index in range(3) if remaining[index::3])
    return groups


def _require_accepted(result: StageResult, identity: str) -> None:
    if result.blocked or result.review:
        if result.operator_details:
            print(
                json.dumps({"pack": identity, "operatorDetails": result.operator_details}),
                flush=True,
            )
        findings = "; ".join(f"{finding.code}: {finding.message}" for finding in result.findings)
        raise ValueError(f"default {identity} admission refused: {findings}")


def check_installed_entry(
    python: Path, entry: str, providers: tuple[Path, ...], versions: dict[str, str]
) -> None:
    """Import the installed consumer, without the test checkout or a library overlay."""
    jail = detect_probe_jail()
    if not jail.user_namespaces:
        raise ValueError("installed imports require the full probe jail")
    # The doctor checks unpacked sources and sanitizes exceptions. Trace the actual
    # installed import separately so a direct dependency cannot mask a longer path.
    settings = ProbeSettings()
    with tempfile.TemporaryFile() as empty:
        command = build_probe_bwrap_command(
            str(python),
            python.parent.parent,
            bwrap=jail.bwrap,
            env_fd=empty.fileno(),
            source_roots=providers,
        )
        result = _run_probe_process(
            [
                *command,
                str(python),
                "-I",
                "-B",
                "-c",
                _IMPORT_ENTRY,
                entry,
                json.dumps(versions),
                *map(str, providers),
            ],
            pass_fds=(empty.fileno(),),
            timeout_seconds=settings.probe_timeout_seconds,
            output_limit_bytes=settings.probe_output_limit_bytes,
        )
    if result.timed_out or result.output_limit:
        raise ValueError(f"installed {entry} import exceeded probe time or output limits")
    if result.returncode or result.stdout.strip() != b"imported":
        detail = result.stderr[-settings.probe_operator_tail_bytes :].decode(errors="replace")
        raise ValueError(f"installed {entry} import failed: {detail.strip()}")


_IMPORT_ENTRY = """
import importlib, json, sys, traceback
from pathlib import Path

entry, versions = sys.argv[1], json.loads(sys.argv[2])
sys.path[:0] = sys.argv[3:]
module, _, attribute = entry.partition(':')
try:
    consumer = importlib.import_module(module)
    if not Path(consumer.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise ImportError(f'{module} did not load from the installed consumer environment')
    getattr(consumer, attribute)
except BaseException as error:
    modules = [module]
    for frame, _ in traceback.walk_tb(error.__traceback__):
        modules.append(frame.f_globals.get('__name__', ''))
    if isinstance(error, ImportError) and error.name:
        modules.append(error.name)
    path = []
    for module in modules:
        name = module.partition('.')[0].replace('_', '-')
        if name in versions and (not path or path[-1] != name):
            path.append(name)
    print(' -> '.join(f'{name}@{versions[name]}' for name in path), file=sys.stderr)
    raise SystemExit(f'{type(error).__name__}: {error}')
print('imported')
"""


def prepare_library_sources(
    registry: NamedRegistry, catalog: Lockfile, artifacts: Path, root: Path
) -> Lockfile:
    """Close registry library requirements over verified selected archive bytes."""
    entries = {pack.pack: pack for pack in catalog.packs}
    libraries = selected_library_wheels(catalog, artifacts)
    known_libraries = {
        identity[0]
        for path in (root / "packages").glob("*/pyproject.toml")
        if (identity := official_library(tomllib.loads(path.read_text())))
    }
    index = StaticPackIndex()
    library_names: set[str] | None = None
    root_requirements: list[str] = []
    metadata: dict[str, tuple[str, ...]] = {}
    with tempfile.TemporaryDirectory(prefix="admission-library-sources-") as directory:
        for pack in catalog.packs:
            archive = pack_archive_path(artifacts, pack.artifact_digest)
            if pack.pack in libraries:
                metadata[pack.artifact_digest] = library_metadata(archive)[2]
            else:
                source = unpack_artifact(archive, Path(directory) / pack.pack, pack.artifact_digest)
                root_requirements.extend(
                    load_manifest(pack_manifest_path(source)).requires_for("cpu")
                )

    failure = ""

    def resolve(selected: dict[str, LockedPack]) -> dict[str, LockedPack] | None:
        nonlocal library_names, failure
        requirements: dict[str, set[str]] = {}
        extras = {name: set() for name in libraries}
        pending = list(libraries)
        examined: dict[str, frozenset[str]] = {}

        def require(values: tuple[str, ...] | list[str], active_extras: set[str]) -> None:
            nonlocal library_names
            for value in values:
                requirement = Requirement(value)
                if requirement.marker and not any(
                    requirement.marker.evaluate({"extra": extra}) for extra in {"", *active_extras}
                ):
                    continue
                name = canonicalize_name(requirement.name)
                if name in entries and name not in libraries:
                    continue
                if name not in libraries:
                    if library_names is None:
                        library_names = known_libraries | {
                            str(row["name"])
                            for row in index.catalog(registry, include_libraries=True)
                            if row.get("library") is True
                        }
                    if name not in library_names:
                        continue
                if requirement.url is not None:
                    raise ValueError(f"registry library {name} must use a version range")
                requirements.setdefault(name, set()).add(str(requirement.specifier))
                extras.setdefault(name, set()).update(requirement.extras)
                if name in selected and examined.get(name) != frozenset(extras[name]):
                    pending.append(name)

        require(root_requirements, set())
        for name in pending:
            if examined.get(name) == frozenset(extras[name]):
                continue
            examined[name] = frozenset(extras[name])
            require(metadata[selected[name].artifact_digest], extras[name])

        for name, specifiers in sorted(requirements.items()):
            ranges = ",".join(sorted(specifiers))
            if name in selected and not SpecifierSet(ranges).contains(
                selected[name].version, prereleases=True
            ):
                failure = f"registry library {name} has no compatible release for {ranges}"
                return None
        unresolved = sorted(requirements.keys() - selected.keys())
        if not unresolved:
            return selected
        name = unresolved[0]
        ranges = ",".join(sorted(requirements[name]))
        versions = sorted(
            (
                str(row["version"])
                for row in index.releases(registry, name, include_libraries=True)
                if row.get("library") is True
                and SpecifierSet(ranges).contains(str(row["version"]), prereleases=True)
            ),
            key=Version,
            reverse=True,
        )
        if not versions:
            failure = f"registry library {name} has no compatible release for {ranges}"
        for version in versions:
            entry = resolve_release(registry, name, version, index=index)
            if entry.artifact_digest not in metadata:
                archive = pack_archive_path(artifacts, entry.artifact_digest)
                archive.parent.mkdir(parents=True, exist_ok=True)
                archive.write_bytes(
                    http_registry_fetcher(registry.endpoint, token=registry.token(), index=index)(
                        entry
                    )
                )
                verified = selected_library_wheels(Lockfile.of([entry]), artifacts)
                if name not in verified:
                    raise ValueError(f"registry library {name} contains a node manifest")
                metadata[entry.artifact_digest] = library_metadata(archive)[2]
            if resolved := resolve({**selected, name: entry}):
                return resolved
        return None

    resolved = resolve(entries)
    if resolved is None:
        raise ValueError(failure)
    return Lockfile.of(tuple(resolved.values()))


def check_defaults(
    registry: NamedRegistry,
    *,
    engine_version: str,
    engine_identity: str,
    runtime: Path,
    candidate_base: str | None = None,
    candidate_sources: Path | None = None,
    stable_selection: Path | None = None,
    published_sources: Path | None = None,
    prepare_output: Path | None = None,
    prepared_sources: Path | None = None,
    test_packs: tuple[str, ...] = (),
) -> dict[str, object]:
    """Run the public archive stages without service state or publication credentials."""
    root = Path(__file__).resolve().parents[1]
    generation_python, base_id, constraints, variant = read_runtime(
        runtime.resolve(), engine_identity
    )
    engine = json.loads((runtime / "engine/release-manifest.json").read_bytes())
    if engine["version"] != engine_version:
        raise ValueError("admission engine version differs from the selected release")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if (
        sum(
            value is not None
            for value in (
                candidate_base,
                candidate_sources,
                stable_selection,
                published_sources,
                prepared_sources,
            )
        )
        > 1
    ):
        raise ValueError("select candidate or published sources, not both")
    if prepare_output is not None and prepared_sources is not None:
        raise ValueError("cannot prepare sources from a prepared selection")
    minimums = json.loads(
        subprocess.check_output(
            [
                str(generation_python),
                "-I",
                "-c",
                "import json; from dinkster.registries import default_pack_minimums; "
                "print(json.dumps(default_pack_minimums()))",
            ],
            text=True,
        )
    )
    with tempfile.TemporaryDirectory(prefix="default-pack-admission-") as directory:
        work = Path(directory).resolve()
        artifacts = work / "artifacts"
        artifacts.mkdir()
        selected = Lockfile.of(())
        locks: dict[str, PackLock] = {}
        engine_context: dict[str, str] = {
            "engineVersion": engine_version,
            "engineRelease": engine_identity,
            "engineCommit": engine["commit"],
            "packSourceCommit": head,
        }
        if base_id is not None:
            engine_context.update(baseId=base_id, variant=variant)
        if prepared_sources is not None:
            metadata = json.loads((prepared_sources / "engine.json").read_text())
            if metadata != engine_context:
                raise ValueError("prepared sources do not match the pack source and engine release")
            selected = Lockfile.from_record_json((prepared_sources / "catalog.lock").read_text())
            shutil.copytree(prepared_sources / "artifacts", artifacts, dirs_exist_ok=True)
            if generation_python is not None:
                locks = {
                    pack.pack: PackLock.read(prepared_sources / "pack-locks" / f"{pack.pack}.json")
                    for pack in selected.packs
                }
        elif (
            candidate_base is not None
            or candidate_sources is not None
            or stable_selection is not None
        ):
            output = stable_selection / "sources" if stable_selection else candidate_sources
            if candidate_sources is not None and (
                json.loads((candidate_sources / "engine.json").read_text()) != engine_context
            ):
                raise ValueError("candidate locks do not match the pack source and engine release")
            candidates = (
                validation_selection(root, candidate_base) if candidate_base is not None else ()
            )
            if candidates:
                output = work / "candidate"
                with admission_timing("defaults", "candidate-build"):
                    build(
                        root,
                        output,
                        packs=candidates,
                        variant=variant,
                        python=generation_python,
                        constraints=constraints,
                        indexes=("https://pypi.org/simple",),
                        find_links=(runtime.resolve() / "wheelhouse",),
                        accelerator="cpu",
                    )
            if output is not None:
                selected = Lockfile.from_record_json((output / "official-packs.lock").read_text())
                origins = {f"git:Kosinkadink/dinkster-nodes@{head}"}
                if stable_selection:
                    origins.add(f"registry:{registry.endpoint}")
                if not selected.packs or any(pack.source not in origins for pack in selected.packs):
                    raise ValueError("candidate sources do not match the pack checkout")
                for pack in selected.packs:
                    archive = output / (
                        f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
                    )
                    data = archive.read_bytes()
                    if artifact_digest(data) != pack.artifact_digest:
                        raise ValueError(f"candidate source digest mismatch: {pack.pack}")
                    pack_archive_path(artifacts, pack.artifact_digest).write_bytes(data)
                    if generation_python is not None:
                        directory = stable_selection / "locks" if stable_selection else output
                        locks[pack.pack] = PackLock.read(
                            directory / f"{pack.pack}-{pack.version}-{variant}.pack-lock.json"
                        )
        elif published_sources is not None:
            published = Lockfile.from_record_json(published_sources.read_text())
            library_names = {
                identity[0]
                for path in (root / "packages").glob("*/pyproject.toml")
                if (identity := official_library(tomllib.loads(path.read_text())))
            }
            if not published.packs or any(
                pack.source != f"git:Kosinkadink/dinkster-nodes@{head}" for pack in published.packs
            ):
                raise ValueError("publication sources do not match the pack checkout")
            deadline = time.monotonic() + 600
            entries = []
            for pack in published.packs:
                if pack.pack not in minimums and pack.pack not in library_names:
                    continue
                while True:
                    try:
                        with admission_timing(pack.pack, "published-resolution"):
                            release = resolve_release(
                                registry,
                                pack.pack,
                                pack.version,
                                engine_version=None
                                if pack.pack in library_names
                                else engine_version,
                            )
                        break
                    except InstallError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(min(10, max(0, deadline - time.monotonic())))
                if release.artifact_digest != pack.artifact_digest:
                    raise ValueError(f"published {pack.pack}@{pack.version} digest mismatch")
                archive = artifacts / f"{pack.artifact_digest.removeprefix('blake3:')}.zip"
                with admission_timing(pack.pack, "published-download"):
                    archive.write_bytes(http_registry_fetcher(registry.endpoint)(release))
                entries.append(
                    release
                    if pack.pack in library_names
                    else registry_source_lock(release, archive, engine_version=engine_version)
                )
            selected = Lockfile.of(entries)
        if prepared_sources is not None or stable_selection is not None:
            if missing := set(minimums) - {pack.pack for pack in selected.packs}:
                raise ValueError(f"prepared sources omit defaults: {sorted(missing)}")
            catalog = selected
        else:
            with admission_timing("defaults", "registry-resolution-download"):
                catalog, _ = prepare_registry_sources(
                    registry,
                    {
                        name: version
                        for name, version in minimums.items()
                        if selected.get(name) is None
                    },
                    artifacts,
                    engine_version=engine_version,
                )
            catalog = Lockfile.of((*catalog.packs, *selected.packs))
            catalog = prepare_library_sources(registry, catalog, artifacts, root)
        if not catalog.packs:
            raise ValueError("engine admission requires a nonempty default set")
        if generation_python is not None:
            assert base_id is not None
            if prepared_sources is None:
                with admission_timing("defaults", "published-dependency-locks"):
                    published_locks = read_registry_pack_locks(
                        RegistryConfig((registry,)),
                        Lockfile.of([pack for pack in catalog.packs if pack.pack not in locks]),
                        variant=variant,
                        base_id=base_id,
                        selected=registry,
                    )
                locks.update((lock.pack, lock) for lock in published_locks)
            for pack in catalog.packs:
                lock = locks[pack.pack]
                if lock.pack != pack.pack or lock.variant != variant:
                    raise ValueError(f"{pack.pack}: dependency lock identity differs")
                archive = pack_archive_path(artifacts, pack.artifact_digest)
                payload = archive.read_bytes()
                outer = next((item for item in lock.packages if item.name == pack.pack), None)
                # Native publication locks contain dependencies only. Preparation
                # binds the verified candidate archive; transferred locks must retain it.
                if outer is None and prepared_sources is not None:
                    raise ValueError(f"{pack.pack}: prepared dependency lock omits the outer wheel")
                wheel = LockedWheel(
                    f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl",
                    len(payload),
                    hashlib.sha256(payload).hexdigest(),
                    archive.resolve().as_uri(),
                )
                if outer is not None and (
                    outer.version != pack.version
                    or not any(
                        (item.filename, item.size, item.sha256)
                        == (wheel.filename, wheel.size, wheel.sha256)
                        for item in outer.wheels
                    )
                ):
                    raise ValueError(f"{pack.pack}: locked outer wheel differs from the archive")
                locks[pack.pack] = replace(
                    lock,
                    packages=(
                        *(item for item in lock.packages if item.name != pack.pack),
                        LockedDistribution(pack.pack, pack.version, (wheel,)),
                    ),
                )
        if prepare_output is not None:
            prepare_output.mkdir()
            shutil.copytree(artifacts, prepare_output / "artifacts")
            (prepare_output / "catalog.lock").write_text(catalog.record_json())
            (prepare_output / "engine.json").write_text(json.dumps(engine_context))
            if generation_python is not None:
                lock_output = prepare_output / "pack-locks"
                lock_output.mkdir()
                for lock in locks.values():
                    lock.write(lock_output / f"{lock.pack}.json")
            libraries = selected_library_wheels(catalog, artifacts)
            names = [pack.pack for pack in catalog.packs if pack.pack not in libraries]
            return {"engineVersion": engine_version, "groups": admission_groups(names)}
        if missing := set(test_packs) - {pack.pack for pack in catalog.packs}:
            raise ValueError(f"requested admission packs are not in the catalog: {sorted(missing)}")
        entries = {pack.pack: pack for pack in catalog.packs}
        libraries = selected_library_wheels(catalog, artifacts)
        if generation_python is not None and libraries:
            wheel_store = work / "wheels"
            wheel_store.mkdir()
            # Selected libraries may not be public yet. The provisioner still
            # verifies these bytes against each consumer's immutable lock.
            for name, archive in libraries.items():
                _, version, _ = library_metadata(archive)
                filename = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
                shutil.copyfile(archive, wheel_store / filename)
        graph: dict[str, set[str]] = {}
        sources = {}
        import_roots: dict[str, Path] = {}
        for pack in catalog.packs:
            archive = pack_archive_path(artifacts, pack.artifact_digest)
            data = archive.read_bytes()
            identity = f"{pack.pack}@{pack.version}"
            print(f"selected {identity} {pack.artifact_digest} from {pack.source}", flush=True)
            if pack.pack in libraries:
                _, _, requires = library_metadata(archive)
                graph[pack.pack] = {
                    canonicalize_name(Requirement(value).name)
                    for value in requires
                    if canonicalize_name(Requirement(value).name) in libraries
                }
                continue
            with admission_timing(identity, "ingest-integrity"):
                _require_accepted(
                    run_ingest_integrity(data, len(data), pack.artifact_digest), identity
                )
            with admission_timing(identity, "unpack"):
                source = unpack_artifact(
                    archive, work / "sources" / pack.pack, pack.artifact_digest
                )
                import_roots[pack.pack] = source
                source = pack_manifest_path(source).parent
            with admission_timing(identity, "manifest-admission"):
                _require_accepted(
                    run_manifest_admission(
                        source,
                        pack.pack,
                        pack.version,
                        publisher="dinkster",
                        engine_version=engine_version,
                    ),
                    identity,
                )
            with admission_timing(identity, "dependency-graph"):
                manifest = load_manifest(source / "dinkster-pack.toml")
                dependencies = {dependency.pack for dependency in manifest.dependencies}
                if missing := dependencies - entries.keys():
                    raise ValueError(
                        f"default {pack.pack} has unresolved pack dependencies: {sorted(missing)}"
                    )
                for dependency in manifest.dependencies:
                    dependency_pack = entries[dependency.pack]
                    if not SpecifierSet(dependency.version).contains(
                        dependency_pack.version, prereleases=True
                    ):
                        raise ValueError(
                            f"default {identity} dependency "
                            f"{dependency.pack}@{dependency_pack.version} "
                            f"does not satisfy {dependency.version!r}"
                        )
                for value in manifest.requires_for("cpu"):
                    requirement = Requirement(value)
                    name = canonicalize_name(requirement.name)
                    if name in libraries and (
                        not requirement.marker or requirement.marker.evaluate()
                    ):
                        if not requirement.specifier.contains(
                            entries[name].version, prereleases=True
                        ):
                            raise ValueError(
                                f"default {identity} library does not satisfy {value!r}"
                            )
                        dependencies.add(name)
                graph[pack.pack] = dependencies
            sources[pack.pack] = (source, data)
        order = tuple(TopologicalSorter(graph).static_order())
        results = []
        with admission_timing("defaults", "scanner-stages"):
            for name in order:
                if test_packs and name not in test_packs:
                    continue
                pack = entries[name]
                identity = f"{name}@{pack.version}"
                if name not in libraries:
                    source, data = sources[name]
                    with admission_timing(identity, "doctor-static"):
                        _require_accepted(run_doctor_static(source), identity)
                    with admission_timing(identity, "executable-probe"):
                        reachable = [name]
                        for dependency_name in reachable:
                            if dependency_name in sources:
                                for dependency in load_manifest(
                                    sources[dependency_name][0] / "dinkster-pack.toml"
                                ).dependencies:
                                    if dependency.pack not in reachable:
                                        reachable.append(dependency.pack)
                        probe = run_locked_probe(
                            source,
                            locks[name],
                            generation_python=generation_python,
                            packs=work / "packs",
                            wheel_store=work / "wheels",
                            uv_cache=work / "uv-cache",
                            variant=variant,
                            source_roots=tuple(import_roots[item] for item in reachable),
                        )
                        if (not probe.blocked and not probe.review) or any(
                            finding.code == "entry.unresolvable" for finding in probe.findings
                        ):
                            lock = locks[name]
                            versions = {item: entries[item].version for item in reachable}
                            versions.update(
                                (item.name, item.version)
                                for item in lock.packages
                                if item.name in libraries
                            )
                            check_installed_entry(
                                venv_python(work / "packs" / lock.execution_id),
                                load_manifest(source / "dinkster-pack.toml").nodes_entry,
                                tuple(import_roots[item] for item in reachable[1:]),
                                versions,
                            )
                        _require_accepted(probe, identity)
                    with admission_timing(identity, "fast-security"):
                        _require_accepted(run_fast_security(data), identity)
                results.append(
                    {"pack": name, "version": pack.version, "artifactDigest": pack.artifact_digest}
                )
        with admission_timing("defaults", "selected-tests"):
            executed = run_selected_tests(
                root,
                catalog,
                artifacts,
                generation_python=generation_python,
                locks=locks,
                variant=variant,
                test_packs=test_packs,
            )
        return {"engineVersion": engine_version, "packs": results, "tested": executed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="https://registry.dinkster.org")
    parser.add_argument("--engine-version", required=True)
    parser.add_argument("--engine-identity", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--candidate-base")
    selection.add_argument("--candidate-sources", type=Path)
    selection.add_argument("--stable-selection", type=Path)
    selection.add_argument("--published-sources", type=Path)
    selection.add_argument("--prepared-sources", type=Path)
    parser.add_argument("--prepare-output", type=Path)
    parser.add_argument("--pack", action="append", default=[])
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            check_defaults(
                NamedRegistry("", args.registry),
                engine_version=args.engine_version,
                engine_identity=args.engine_identity,
                candidate_base=args.candidate_base,
                candidate_sources=args.candidate_sources,
                stable_selection=args.stable_selection,
                published_sources=args.published_sources,
                prepare_output=args.prepare_output,
                prepared_sources=args.prepared_sources,
                test_packs=tuple(args.pack),
                runtime=args.runtime,
            )
        )
    )
