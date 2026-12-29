"""Freeze the effective Stable installation before scanner and installed admission."""

import argparse
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dinkster_registry import LockedPack, Lockfile, artifact_digest
from dinkster_schema.units import MEBIBYTE
from dinkster_supervisor.environment_state import content_digest
from dinkster_workers.pack_lock import PackLock

from dinkster.installer import http_registry_fetcher
from dinkster.registries import (
    NamedRegistry,
    StaticPackIndex,
    registry_source_lock,
    resolve_release,
)
from scripts import protected_publication
from scripts.build_official_packs import library_metadata
from scripts.check_candidate_receipts import _read
from scripts.check_default_pack_admission import check_defaults
from scripts.check_disposable_publication import check_publication
from scripts.select_official_packs import candidate_groups, require_library_target
from scripts.stage_publication_probe_index import stage_runtime


def retain(
    public: NamedRegistry, selected: Path, versions: dict[str, str], engine: dict
) -> list[LockedPack]:
    def download(item: tuple[str, str]) -> LockedPack:
        name, version = item
        index = StaticPackIndex()
        rows = index.releases(public, name, include_libraries=True)
        (row,) = (r for r in rows if r["version"] == version)
        bindings = row["installLocks"]
        if (
            row["publisher"] != "dinkster"
            or not isinstance(bindings, dict)
            or bindings.keys() != engine["dependencies"].keys()
        ):
            raise ValueError(f"{name}: incomplete retained release")
        pack = resolve_release(public, name, version, index=index)
        archive = selected / "sources" / f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
        data = http_registry_fetcher(public.endpoint)(pack)
        if artifact_digest(data) != pack.artifact_digest:
            raise ValueError(f"{name}: retained archive changed")
        archive.write_bytes(data)
        requirements = None
        if row["library"]:
            library, release, requirements = library_metadata(archive)
            if (library, release) != (name, version) or pack.claims:
                raise ValueError(f"{name}: retained library identity mismatch")
        for variant, binding in bindings.items():
            digest = binding["digest"]
            if (
                binding["artifactDigest"] != pack.artifact_digest
                or binding["baseId"] != engine["dependencies"][variant]["base"]
                or binding["url"] != f"locks/blake3/{digest.removeprefix('blake3:')}.json"
                or not 0 < binding["size"] <= MEBIBYTE
            ):
                raise ValueError(f"{name}: incompatible retained binding: {variant}")
            body = index.lock_bytes(
                public, "/static/" + binding["url"], digest, binding["size"], timeout=60
            )
            if requirements is not None:
                lock = PackLock.from_json(body)
                if (lock.pack, lock.variant) != (name, variant):
                    raise ValueError(f"{name}: retained library lock identity mismatch")
                require_library_target(name, version, lock.engine, requirements, engine)
            (selected / "locks" / f"{name}-{version}-{variant}.pack-lock.json").write_bytes(body)
        if row["library"]:
            return pack
        return registry_source_lock(pack, archive, engine_version=engine["version"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(download, versions.items()))


def prepare_selection(root: Path, before: str, bundle: Path) -> dict:
    catalog = candidate_groups(root, before)
    public = NamedRegistry("", protected_publication.REGISTRY)
    entries = StaticPackIndex().catalog(public, include_libraries=True)
    previous: dict[str, str | None] = dict.fromkeys(catalog.versions)
    for entry in entries:
        if entry["publisher"] == "dinkster":
            previous[str(entry["name"])] = str(entry["latestVersion"])
    if previous.keys() != catalog.versions.keys():
        raise ValueError("unknown official pack in registry")
    selected = bundle / "selected"
    (selected / "sources").mkdir(parents=True)
    (selected / "locks").mkdir()
    inputs = bundle / "inputs"
    manifest = inputs / "engine/release-manifest.json"
    engine = _read(manifest)
    native = bundle / "native"
    variants = engine["dependencies"]
    reports = {v: _read(native / v / "results.json") for v in variants}
    candidates = Lockfile.from_record_json((inputs / "sources/official-packs.lock").read_text())
    groups = {}
    new = {}
    for key in ["shared"] if catalog.shared else [g[0] for g in catalog.releases]:
        rows = [r for report in reports.values() for r in report if r["directory"] == key]
        if len(rows) != len(variants):
            raise ValueError("missing native group")
        if any("error" in row for row in rows):
            continue
        plan = catalog.plan(None if catalog.shared else key)
        pending = []
        for unit in plan.releases:
            for name in unit:
                pack = candidates.get(name)
                if pack is None or pack.version != catalog.versions[name]:
                    raise ValueError(f"missing candidate: {name}")
                if previous[name] == pack.version:
                    continue
                pending.append(name)
                new[name] = pack
                wheel = f"{name.replace('-', '_')}-{pack.version}-py3-none-any.whl"
                shutil.copyfile(inputs / "sources" / wheel, selected / "sources" / wheel)
                for variant in variants:
                    path = (
                        native
                        / variant
                        / key
                        / "locks"
                        / f"{name}-{pack.version}-{variant}.pack-lock.json"
                    )
                    shutil.copyfile(path, selected / "locks" / path.name)
        groups[key] = dict(validation=list(plan.validation), unpublished=pending)
    kept = {k: v for k, v in previous.items() if v is not None and k not in new}
    packs = retain(public, selected, kept, engine)
    lock = Lockfile.of([*packs, *new.values()])
    (selected / "sources/official-packs.lock").write_text(lock.record_json())
    (bundle / "previous.json").write_text(json.dumps(previous))
    plan_record = dict(
        before=before,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        engineRelease=content_digest(manifest),
        native={v: content_digest(native / v / "results.json") for v in variants},
        groups=groups,
    )
    (bundle / "plan.json").write_text(json.dumps(plan_record))
    return plan_record


def admission_proof(bundle: Path, runtime: Path, shard: int) -> dict:
    """Only a completed child test on the selected wheel counts as coverage."""
    digest = protected_publication.qualification_digest(bundle)
    groups = protected_publication.validation_shards(bundle)
    if not 1 <= shard <= len(groups):
        raise ValueError("invalid admission shard")
    manifest = bundle / "inputs/engine/release-manifest.json"
    packs = tuple(groups[shard - 1])
    report = check_defaults(
        NamedRegistry("", protected_publication.REGISTRY),
        engine_version=_read(manifest)["version"],
        engine_identity=content_digest(manifest),
        runtime=runtime,
        stable_selection=bundle / "selected",
        test_packs=packs,
    )
    if (
        report["tested"] != list(packs)
        or protected_publication.qualification_digest(bundle) != digest
    ):
        raise ValueError("incomplete or changed installed selection")
    return protected_publication.job_proof(f"admission/{shard}", digest, packs=packs)


def scan_selection(
    root: Path,
    bundle: Path,
    package_index: Path,
    runtime: Path,
    service_image: str,
    publisher_image: str,
) -> dict:
    """Exercise both disposable submissions and replay on the frozen validation closure."""
    digest = protected_publication.qualification_digest(bundle)
    selected = bundle / "selected"
    catalog = Lockfile.from_record_json((selected / "sources/official-packs.lock").read_text())
    groups = _read(bundle / "plan.json")["groups"]
    names = {name for group in groups.values() for name in group["validation"]}
    packs = [pack for pack in catalog.packs if pack.pack in names]
    if len(packs) != len(names) or not packs:
        raise ValueError("incomplete scanner selection")
    with tempfile.TemporaryDirectory() as directory:
        inputs = Path(directory)
        for part in ("engine", "bases"):
            shutil.copytree(bundle / "inputs" / part, inputs / part)
        (inputs / "sources").mkdir()
        (inputs / "locks").mkdir()
        (inputs / "sources/official-packs.lock").write_text(Lockfile.of(packs).record_json())
        for pack in packs:
            wheel = f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
            shutil.copyfile(selected / "sources" / wheel, inputs / "sources" / wheel)
            for base in (inputs / "bases").glob("*/manifest.json"):
                filename = f"{pack.pack}-{pack.version}-{base.parent.name}.pack-lock.json"
                shutil.copyfile(selected / "locks" / filename, inputs / "locks" / filename)
        stage_runtime(
            inputs / "engine",
            inputs / "bases",
            inputs / "locks",
            runtime,
            sources=inputs / "sources",
        )
        result = check_publication(
            root, inputs, package_index, service_image, publisher_image, runtime=runtime
        )
    first, replay = result["submissions"]
    expected = {(p.pack, p.version, p.artifact_digest) for p in packs}
    for rows, submitted in ((first, True), (replay, False)):
        if (
            len(rows) != len(expected)
            or {
                (r["pack"], r["version"], r["artifactDigest"])
                for r in rows
                if r["state"] == "published" and bool(r.get("candidateId")) == submitted
            }
            != expected
        ):
            raise ValueError("scanner did not confirm the exact selection and replay")
    if protected_publication.qualification_digest(bundle) != digest:
        raise ValueError("scanner selection changed")
    return protected_publication.job_proof("disposable-publication", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    record = prepare_selection(Path(__file__).resolve().parents[1], args.before, args.bundle)
    print(json.dumps(record | {"admission": protected_publication.validation_shards(args.bundle)}))
