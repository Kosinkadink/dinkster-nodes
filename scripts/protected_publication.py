"""Ordinary main push publication policy. CI can only inspect the selection."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from dinkster_registry import Lockfile, artifact_digest
from dinkster_supervisor.environment_state import content_digest
from dinkster_workers.manifest import PackDependency
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from dinkster.registries import (
    NamedRegistry,
    RegistryPublishError,
    StaticPackIndex,
    publish_release,
    resolve_release,
    static_pack_release,
    static_release_wheel,
)
from scripts.check_candidate_receipts import _read, check_receipts
from scripts.check_default_pack_admission import admission_groups
from scripts.prepare_official_publication import publication_target
from scripts.publish_official_packs import _wait_active, official_release, publish_official_packs
from scripts.select_official_packs import candidate_groups

REPOSITORY = "Kosinkadink/dinkster-nodes"
MAIN = "refs/heads/main"
REGISTRY = "https://registry.dinkster.org"


def qualification_digest(bundle: Path | None = None) -> str:
    """Bind a protected job's output to the push, attempt and exact inputs it checked."""
    event = _read(Path(os.environ["GITHUB_EVENT_PATH"]))
    if (
        os.environ["GITHUB_REPOSITORY"] != REPOSITORY
        or os.environ["GITHUB_WORKFLOW_REF"] != f"{REPOSITORY}/.github/workflows/ci.yml@{MAIN}"
        or os.environ["GITHUB_WORKFLOW_SHA"] != event["after"]
        or os.environ["GITHUB_EVENT_NAME"] != "push"
        or os.environ["GITHUB_REF_PROTECTED"] != "true"
        or os.environ["GITHUB_REF"] != MAIN
        or event["ref"] != MAIN
        or event["repository"]["full_name"] != REPOSITORY
        or event["after"] != os.environ["GITHUB_SHA"]
        or event["before"] == "0" * 40
        or any(event[k] is not False for k in ("created", "deleted", "forced"))
    ):
        raise ValueError("requires an ordinary protected main push")
    files = {}
    if bundle is not None:
        if bundle.is_symlink() or not bundle.is_dir():
            raise ValueError("expected a qualification directory")
        for path in bundle.rglob("*"):
            if path.is_symlink():
                raise ValueError("qualification inputs must not contain links")
            if path.is_file():
                files[path.relative_to(bundle).as_posix()] = content_digest(path)
    identity = [
        REPOSITORY,
        MAIN,
        event["before"],
        event["after"],
        os.environ["GITHUB_RUN_ID"],
        os.environ["GITHUB_RUN_ATTEMPT"],
        files,
    ]
    return "sha256:" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def job_proof(job: str, *digests: str, packs: tuple[str, ...] = (), conflict: bool = False) -> dict:
    """Emit after the named shard checks these inputs, before forwarding its exit status."""
    outcome = "dependency-conflict" if conflict else "complete"
    body = json.dumps([qualification_digest(), job, digests, packs, outcome]).encode()
    return {
        "qualification": hashlib.sha256(body).hexdigest(),
        "outcome": outcome,
        "packs": json.dumps(packs),
    }


def validation_shards(bundle: Path) -> list[list[str]]:
    """Test every affected node pack, including reverse consumers, on the full selection."""
    groups = _read(bundle / "plan.json")["groups"]
    required = {name for group in groups.values() for name in group["validation"]}
    sources = bundle / "selected/sources"
    names = []
    for pack in Lockfile.from_record_json((sources / "official-packs.lock").read_text()).packs:
        if pack.pack not in required:
            continue
        with zipfile.ZipFile(
            sources / f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
        ) as wheel:
            if any(Path(path).name == "dinkster-pack.toml" for path in wheel.namelist()):
                names.append(pack.pack)
    if not names:
        raise ValueError("missing installed tests")
    return admission_groups(names)


def _check_jobs(bundle: Path, needs: dict, digest: str) -> None:
    inputs = qualification_digest(bundle / "inputs")
    expected = {
        "checks": job_proof("checks"),
        "published-inputs": job_proof("published-inputs", inputs),
    }
    for job in (
        "tests/root/1",
        "tests/root/2",
        "tests/packages/1",
        "tests/packages/2",
        "native-publication-contracts/windows-latest",
        "native-publication-contracts/macos-latest",
    ):
        expected[job] = job_proof(job)
    for job in ("disposable-registry-image", "disposable-probe-inputs"):
        directory = bundle / job
        if not any(p.is_file() for p in directory.rglob("*")):
            raise ValueError(f"missing staged inputs: {job}")
        expected[job] = job_proof(job, inputs, qualification_digest(directory))
    for job in ("admission-prepare", "disposable-publication"):
        expected[job] = job_proof(job, digest)
    engine = _read(bundle / "inputs/engine/release-manifest.json")
    for variant in engine["dependencies"]:
        job = f"native-pack-locks/{variant}"
        directory = bundle / "native" / variant
        conflict = any("error" in row for row in _read(directory / "results.json"))
        expected[job] = job_proof(job, inputs, qualification_digest(directory), conflict=conflict)
    for index, packs in enumerate(validation_shards(bundle), 1):
        job = f"admission/{index}"
        expected[job] = job_proof(job, digest, packs=tuple(packs))
    if needs.keys() != expected.keys():
        raise ValueError("missing or unexpected job")
    for job, proof in expected.items():
        wanted = "failure" if proof["outcome"] == "dependency-conflict" else "success"
        if needs[job]["result"] != wanted:
            raise ValueError(f"{job}: job result contradicts evidence")
        if needs[job]["outputs"] != proof:
            raise ValueError(f"{job}: different run or qualification inputs")


def _qualify(root: Path, bundle: Path, needs: dict) -> tuple[dict, list[str]]:
    digest = qualification_digest(bundle)
    before = _read(Path(os.environ["GITHUB_EVENT_PATH"]))["before"]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if (
        head != os.environ["GITHUB_SHA"]
        or before == head
        or not re.fullmatch("[0-9a-f]{40}", before)
    ):
        raise ValueError("checkout differs from push")
    subprocess.run(["git", "merge-base", "--is-ancestor", before, head], cwd=root, check=True)
    _check_jobs(bundle, needs, digest)

    native = bundle / "native"
    # Gate verdicts come from the direct job proofs, never an uploaded pass flag.
    gates = _read(bundle / "plan.json")
    if gates["engineRelease"] != publication_target(root):
        raise ValueError("plan differs from the pinned publication target")
    if gates.keys() != {"head", "before", "engineRelease", "native", "groups"}:
        raise ValueError("unexpected publication plan fields")
    gates["shared"] = dict(sources="pass", contracts="pass", tests="pass")
    for group in gates["groups"].values():
        if group.keys() != {"validation", "unpublished"}:
            raise ValueError("unexpected group plan fields")
        group.update(providers="pass", preflight="pass", scanner="pass", installed="pass")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "gates.json"
        path.write_text(json.dumps(gates))
        result = check_receipts(root, before, bundle / "inputs", native, path)
    catalog = candidate_groups(root, before)
    selected = bundle / "selected"
    packs = Lockfile.from_record_json((selected / "sources/official-packs.lock").read_text()).packs
    versions = {p.pack: p.version for p in packs}
    previous = _read(bundle / "previous.json")
    if previous.keys() != catalog.versions.keys() or len(versions) != len(packs):
        raise ValueError("incomplete resulting selection")
    pending = []
    failed = set()
    for group in result["groups"]:
        releases = [name for unit in group["releases"] for name in unit]
        if errors := group["errors"]:
            # A resolver also reports transport and tool errors as ProvisionError.
            # Never classify those, or a conflict in a shared provider, as independent.
            if catalog.shared or not errors.keys() <= result["native"].keys():
                raise ValueError("shared or unattributed failure")
            if "unmetRequirement" in group:
                failed.update(releases)
                continue
            for variant, error in errors.items():
                # Some Windows runtimes decode uv's UTF-8 diagnostics as ANSI.
                if variant.startswith("win-") and "\u00c3\u2014" in error:
                    error = error.encode("cp1252").decode("utf-8")
                conflict = re.fullmatch(
                    r"pack ([a-z0-9-]+) dependency conflict: (?:\u00d7 |error: )"
                    r"No solution found when resolving dependencies:?\s+"
                    r"(?:\u2570\u2500\u25b6 |cause: )you require \S+ and \S+, "
                    r"which are incompatible",
                    error,
                )
                if not conflict or conflict[1] not in releases:
                    raise ValueError("unknown native failure")
            failed.update(releases)
            continue
        key = "shared" if catalog.shared else releases[0]
        for name in group["validation"]:
            version = versions[name]
            if version != catalog.versions[name]:
                raise ValueError("qualified dependency version changed")
            wheel = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
            if (selected / "sources" / wheel).read_bytes() != (
                bundle / "inputs/sources" / wheel
            ).read_bytes():
                raise ValueError("qualified wheel changed")
            # Retained dependencies use the immutable ACTIVE bindings checked by
            # both preflight and static readback, not a fresh resolution today.
            if name not in group["eligible"]:
                continue
            for variant in result["native"]:
                filename = f"{name}-{version}-{variant}.pack-lock.json"
                if (selected / "locks" / filename).read_bytes() != (
                    native / variant / key / "locks" / filename
                ).read_bytes():
                    raise ValueError("qualified native lock changed")
        pending.extend(group["eligible"])
    retained = {name for name, version in previous.items() if version is not None}
    if versions.keys() != retained | set(pending) or any(
        (name not in pending and previous[name] != version)
        or (
            name in pending
            and previous[name] is not None
            and Version(previous[name]) >= Version(version)
        )
        or (name in failed and version == catalog.versions[name])
        for name, version in versions.items()
    ):
        raise ValueError("selection differs from qualified retained versions")
    return result | {"qualification": digest}, pending


def _static(path: str, size: int) -> bytes:
    request = urllib.request.Request(
        f"{REGISTRY}/static/{path}", headers={"Cache-Control": "no-cache"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read(size + 1)


def _readback(
    rows: list[dict], sources: Path, previous: dict | None, pending: list[str]
) -> list[str]:
    """Check a complete selection against its predecessor, or only an accepted atomic set."""
    public = NamedRegistry("", REGISTRY)
    index = StaticPackIndex()
    entries = index.catalog(public, include_libraries=True)
    latest = {r["name"]: r for r in entries}
    selected = {r["pack"]: r["version"] for r in rows}
    if previous is not None and any(
        r["publisher"] == "dinkster" and r["name"] not in selected for r in entries
    ):
        raise RegistryPublishError("official selection expanded since qualification")

    @cache
    def retained_library(provider: str, pin: str) -> dict:
        release = static_pack_release(public, provider, pin, index=index)
        pack = resolve_release(public, provider, pin, index=index)
        if pack.publisher != "dinkster" or release.get("library") is not True:
            raise RegistryPublishError(f"invalid retained library: {provider}@{pin}")
        wheel, digest = static_release_wheel(public, release)
        published = official_release(public.endpoint, pack, wheel.size)
        if published is None or published.get("manifest", {}).get("kind") != "library":
            raise RegistryPublishError(f"invalid retained library: {provider}@{pin}")
        data = _static(f"wheels/{wheel.sha256}/{wheel.filename}", wheel.size)
        if (
            len(data) != wheel.size
            or hashlib.sha256(data).hexdigest() != wheel.sha256
            or artifact_digest(data) != digest
        ):
            raise RegistryPublishError(f"retained library archive differs: {provider}@{pin}")
        return dict(filename=wheel.filename, size=wheel.size, sha256=wheel.sha256, url=wheel.url)

    missing = []
    wheels = {}
    for row in rows:
        name, version = row["pack"], row["version"]
        archive = sources / f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
        data = archive.read_bytes()
        wheels[name] = dict(
            filename=archive.name, size=len(data), sha256=hashlib.sha256(data).hexdigest()
        )
    for row in rows:
        name, version = row["pack"], row["version"]
        bindings = _read(Path(row["locks"]))
        for binding in bindings.values():
            lock = binding["lock"]
            packages = {p["name"]: p for p in lock["packages"]}
            required = {canonicalize_name(Requirement(r).name) for r in lock["requirements"]}
            if required & wheels.keys() != packages.keys() & wheels.keys():
                raise ValueError(f"{name}: inconsistent helper requirements")
            for req in map(Requirement, lock["requirements"]):
                provider = canonicalize_name(req.name)
                if provider not in wheels:
                    continue
                package = packages[provider]
                (locked,) = package["wheels"]
                pin = package["version"]
                identity = wheels[provider]
                # Only an unchanged release may keep a different, still-active library.
                if pin != selected[provider]:
                    if name in pending:
                        raise ValueError(f"{name}: helper binding differs from selection")
                    identity = retained_library(provider, pin)
                if pin not in req.specifier or any(locked[k] != v for k, v in identity.items()):
                    raise ValueError(f"{name}: helper binding differs from selection")
        absent = row["state"] == "absent"
        if absent:
            if previous is None or name not in pending:
                raise RegistryPublishError(f"missing retained pack: {name}")
            missing.append(name)
            expected = previous[name]
        else:
            expected = version
        entry = latest.get(name)
        if expected is None and entry is None:
            continue
        if not entry or entry["latestVersion"] != expected or entry["publisher"] != "dinkster":
            raise RegistryPublishError(f"static selection changed: {name}")
        releases = {
            item["version"]: item for item in index.releases(public, name, include_libraries=True)
        }
        if expected not in releases or (version in releases) == absent:
            raise RegistryPublishError(f"API and static versions disagree: {name}")
        if absent:
            continue
        item: dict = releases[version]
        (wheel,) = item["wheels"]
        identity = wheels[name]
        url = f"wheels/{identity['sha256']}/{identity['filename']}"
        if (
            item["publisher"] != "dinkster"
            or item["library"] != entry["library"]
            or wheel["url"] != url
            or any(wheel[k] != v for k, v in identity.items())
            or wheel["digest"] != row["artifactDigest"]
            or _static(url, identity["size"]) != (sources / identity["filename"]).read_bytes()
        ):
            raise RegistryPublishError(f"static archive differs: {name}")
        if bindings.keys() != item["installLocks"].keys():
            raise RegistryPublishError(f"static variants differ: {name}")
        for variant, binding in bindings.items():
            lock = binding["lock"]
            body = json.dumps(lock, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                "ascii"
            )
            digest = artifact_digest(body)
            url = f"locks/blake3/{digest.removeprefix('blake3:')}.json"
            if (
                item["installLocks"][variant]
                != dict(
                    baseId=binding["baseId"],
                    artifactDigest=row["artifactDigest"],
                    digest=digest,
                    size=len(body),
                    url=url,
                )
                or _static(url, len(body)) != body
            ):
                raise RegistryPublishError(f"static lock differs: {name} {variant}")
    return [name for name in pending if name in missing]


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _record_exists(path: Path) -> bool:
    # Path.exists also suppresses I/O errors on an unavailable journal.
    try:
        path.stat()
    except FileNotFoundError:
        return False
    return True


@contextmanager
def publication_writer(journal: Path, *, reconcile: bool = False):
    """Every writer shares this guard. Only exact readback can clear an outstanding intent."""
    if (journal / "registry").read_text().strip() != REGISTRY:
        raise RegistryPublishError("wrong publication journal")
    guard = journal / "publishing"
    guard.mkdir()
    try:
        intent = journal / "unconfirmed.json"
        if not reconcile and _record_exists(intent):
            raise RegistryPublishError("unconfirmed submission; reconcile before retry")
        yield intent
    finally:
        guard.rmdir()


def record_intent(intent: Path, identity: dict) -> None:
    with intent.open("x") as stream:
        json.dump(identity, stream)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(intent.parent)


def _preflight(
    bundle: Path, result: dict, pending: list[str], maps: Path, allowance: str | None
) -> tuple[list[str], dict, str | None]:
    inputs = bundle / "inputs"
    selected = bundle / "selected"
    sources = selected / "sources"
    rows = publish_official_packs(
        inputs / "engine",
        sources,
        sorted(inputs.glob("bases/*/manifest.json")),
        sorted(selected.glob("locks/*.pack-lock.json")),
        maps,
        preflight_registry=REGISTRY,
        candidate_releases=frozenset(pending),
    )
    remaining = _readback(rows, sources, _read(bundle / "previous.json"), pending)
    if qualification_digest(bundle) != result["qualification"]:
        raise ValueError("qualification changed during preflight")
    identities = {
        str(r["pack"]): {k: str(r[k]) for k in ("pack", "version", "artifactDigest")}
        | {"bindings": content_digest(Path(str(r["locks"])))}
        for r in rows
    }
    proposal = None
    if len(pending) == 1:
        name = pending[0]
        identity = json.dumps([REGISTRY, result["engineRelease"], identities], sort_keys=True)
        digest = hashlib.sha256(identity.encode()).hexdigest()
        proposal = f"{name}@{identities[name]['version']}#sha256:{digest}"
    if allowance is not None and allowance != proposal:
        raise RegistryPublishError("expected one exact reviewed release")
    if remaining and remaining != pending[-len(remaining) :]:
        raise RegistryPublishError("active releases are not a provider-first prefix")
    return remaining, identities, proposal


def review_main(root: Path, bundle: Path, needs: dict, allowance: str) -> dict:
    """Compare public bytes only. This is neither writer authorization nor journal recovery."""
    if not allowance or not allowance.strip():
        raise ValueError("missing reviewed allowance")
    result, pending = _qualify(root, bundle, needs)
    with tempfile.TemporaryDirectory() as directory:
        remaining, _, proposal = _preflight(
            bundle, result, pending, Path(directory) / "maps", allowance
        )
    return result | {"submitted": [], "proposal": proposal, "remaining": remaining}


def publish_main(
    root: Path,
    bundle: Path,
    needs: dict,
    registry: NamedRegistry | None,
    journal: Path,
    *,
    allowance: str | None = None,
) -> dict:
    """Without a registry credential object, inspect only. Never advance recovery state."""
    if registry is not None and registry.endpoint != REGISTRY:
        raise ValueError("unexpected official registry")
    with publication_writer(journal, reconcile=True) as intent:
        result, pending = _qualify(root, bundle, needs)
        inputs = bundle / "inputs"
        sources = bundle / "selected/sources"
        submitted = []
        while True:
            with tempfile.TemporaryDirectory() as directory:
                remaining, identities, proposal = _preflight(
                    bundle, result, pending, Path(directory) / "maps", allowance
                )
                for name, identity in identities.items():
                    confirmed = journal / f"{name}-{identity['version']}.active.json"
                    if _record_exists(confirmed) and (
                        name in remaining or _read(confirmed) != identity
                    ):
                        raise RegistryPublishError(f"{name}: confirmed release changed or vanished")
                if _record_exists(intent):
                    prior = _read(intent)
                    if identities.get(prior["pack"]) != prior or prior["pack"] in remaining:
                        raise RegistryPublishError("unconfirmed submission; reconcile before retry")
                    if registry is not None:
                        intent.replace(journal / f"{prior['pack']}-{prior['version']}.active.json")
                        _sync_directory(journal)
                if registry is None:
                    return result | {
                        "submitted": [],
                        "proposal": proposal,
                        "active": pending[: len(pending) - len(remaining)],
                        "remaining": remaining,
                    }
                if not remaining:
                    return result | {"submitted": submitted, "active": pending}
                name = remaining[0]
                version = identities[name]["version"]
                record_intent(intent, identities[name])
                verdict = publish_release(
                    registry,
                    sources / f"{name.replace('-', '_')}-{version}-py3-none-any.whl",
                    name,
                    version,
                    locks=Path(directory) / "maps" / f"{name}-{version}.json",
                    engine={
                        "commit": _read(inputs / "engine/release-manifest.json")["commit"],
                        "manifestDigest": result["engineRelease"],
                    },
                )
                _wait_active(
                    registry,
                    PackDependency(name, "==" + version),
                    version,
                    verdict.candidate_id,
                    time.monotonic() + 600,
                    identities[name]["artifactDigest"],
                )
                submitted.append(name)
