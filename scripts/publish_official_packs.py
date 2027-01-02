"""Prepare complete supported-base bindings before submitting official pack releases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from urllib.parse import quote, urlencode, urljoin, urlsplit

from blake3 import blake3
from dinkster_registry import (
    LockedPack,
    Lockfile,
    artifact_digest,
    unpack_artifact,
    validate_artifact_digest,
)
from dinkster_schema.units import MEBIBYTE
from dinkster_supervisor.environment_artifacts import validate_dependency_base, validate_manifest
from dinkster_supervisor.environment_state import content_digest
from dinkster_workers import load_manifest
from dinkster_workers.manifest import PackDependency
from dinkster_workers.pack_lock import PackLock
from dinkster_workers.pack_wheel import pack_manifest_path
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

from dinkster.registries import NamedRegistry, RegistryPublishError, publish_release
from scripts.base_manifest import read_base_manifest
from scripts.build_official_packs import library_metadata
from scripts.select_official_packs import published_versions, require_library_target
from tools.upstream_node_prerequisites import verify_pack_prerequisites

HELPER = "dinkster-pack-helpers"

# Principals the registry records as publishing versions of publisher "dinkster": the
# operator itself, and since the token change of Kosinkadink/comfy-vibe-station#734 the
# account bound as that publisher's owner. The registry's public API does not expose the
# binding, so it is pinned here.
OFFICIAL_PRINCIPALS = frozenset({"dinkster", "u_01a192bb-a823-7cc0-9a96-4d49ecfd7d5a"})


def official_release(endpoint: str, pack: LockedPack, size: int) -> dict | None:
    subject = f"{pack.pack}@{pack.version}"
    url = (
        endpoint.rstrip("/")
        + f"/v1/packs/{quote(pack.pack, safe='')}/versions/{quote(pack.version, safe='')}"
    )
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            published = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise RegistryPublishError(f"{subject}: registry lookup failed: {exc}") from exc
    except (OSError, ValueError) as exc:
        raise RegistryPublishError(f"{subject}: registry lookup failed: {exc}") from exc
    principal = published.get("publishedBy", {}).get("principalId")
    if principal not in OFFICIAL_PRINCIPALS:
        raise RegistryPublishError(
            f"{subject}: published by {principal!r}, "
            f"not by publisher {pack.publisher} or its bound owner"
        )
    if (
        published.get("state") != "active"
        or published.get("packName") != pack.pack
        or published.get("version") != pack.version
        or published.get("artifact", {}).get("digest") != pack.artifact_digest
        or published.get("artifact", {}).get("size") != size
    ):
        raise RegistryPublishError(f"{subject}: active archive differs; bump the pack version")
    return published


def _wait_active(
    registry: NamedRegistry,
    dependency: PackDependency,
    version: str | None,
    candidate_id: str | None,
    deadline: float,
    artifact_digest: str | None = None,
) -> None:
    subject = f"{dependency.pack}@{version or dependency.version}"
    if candidate_id is not None:
        subject += f" (candidate {candidate_id})"
    last = "no active public version"
    while (remaining := deadline - time.monotonic()) > 0:
        path = f"/v1/packs/{quote(dependency.pack, safe='')}/versions"
        if version is not None:
            path += "/" + quote(version, safe="")
        else:
            path += "?limit=100"
        while path:
            try:
                request = urllib.request.Request(
                    registry.endpoint.rstrip("/") + path,
                    headers={"Cache-Control": "no-cache"},
                )
                with urllib.request.urlopen(request, timeout=min(60, remaining)) as response:
                    document = json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise RegistryPublishError(
                        f"{subject}: activation lookup failed: {exc}"
                    ) from exc
                document = {}
            except (OSError, ValueError) as exc:
                raise RegistryPublishError(f"{subject}: activation lookup failed: {exc}") from exc
            if version is not None:
                if (
                    document.get("state") == "active"
                    and document.get("version") == version
                    and document.get("packName") == dependency.pack
                ):
                    if (
                        artifact_digest is not None
                        and document.get("artifact", {}).get("digest") != artifact_digest
                    ):
                        raise RegistryPublishError(
                            f"{subject}: public archive digest differs from built archive"
                        )
                    return
                last = document.get("stateReason") or document.get("state") or last
                break
            for release in document.get("items", []):
                if release.get("state") == "active" and dependency.accepts(release["version"]):
                    # A listing is not the public version page required by admission.
                    _wait_active(
                        registry,
                        dependency,
                        release["version"],
                        None,
                        deadline,
                    )
                    return
            cursor = document.get("nextCursor")
            path = (
                f"/v1/packs/{quote(dependency.pack, safe='')}/versions?limit=100"
                f"&cursor={quote(cursor, safe='')}"
                if cursor
                else ""
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
        if candidate_id is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            headers = {"Cache-Control": "no-cache"}
            if token := registry.token():
                headers["Authorization"] = f"Bearer {token}"
            request = urllib.request.Request(
                registry.endpoint.rstrip("/") + "/v1/publish/" + quote(candidate_id, safe=""),
                headers=headers,
            )
            try:
                with urllib.request.urlopen(request, timeout=min(60, remaining)) as response:
                    candidate = json.load(response)
            except (OSError, ValueError) as exc:
                raise RegistryPublishError(f"{subject}: candidate lookup failed: {exc}") from exc
            last = str(candidate.get("reason") or candidate.get("status"))
            if candidate.get("status") in {"rejected", "review"}:
                findings = "; ".join(
                    f"{finding.get('code')}: {finding.get('message')}"
                    for finding in candidate.get("findings", [])
                )
                raise RegistryPublishError(
                    f"{subject}: activation refused (not retried): {last}; {findings}"
                )
        time.sleep(max(0, min(2, deadline - time.monotonic())))
    raise RegistryPublishError(f"{subject}: activation timed out (not retried): {last}")


def publish_official_packs(
    release: Path,
    sources: Path,
    base_manifests: Sequence[Path],
    pack_locks: Sequence[Path],
    output: Path,
    *,
    registry: NamedRegistry | None = None,
    preflight_registry: str | None = None,
    candidate_releases: frozenset[str] | None = None,
    write_allowance: str = "",
    activation_timeout: float = 600,
) -> list[dict[str, object]]:
    """Validate the entire publication set before exposing maps or making a request.

    Without a registry endpoint, only prepare inputs. Public preflight never sends credentials.
    A queued receipt is not scanner acceptance.
    Native lock production and archive construction belong to their existing builders.
    """
    if output.exists():
        raise ValueError("publication output must be a new directory")
    engine_manifest = release / "release-manifest.json"
    engine = validate_manifest(engine_manifest.read_bytes(), content_digest(engine_manifest), None)
    if engine["repository"] != "Kosinkadink/Dinkster":
        raise ValueError("official publication requires a published Dinkster engine")
    supported = cast("dict[str, object]", engine.get("dependencies", {}))
    if not supported:
        raise ValueError("official publication requires supported bases")
    bases = {}
    for path in base_manifests:
        base = read_base_manifest(path)
        variant = base["variant"]
        if variant in bases or variant not in supported:
            raise ValueError(f"unexpected or duplicate supported base: {variant}")
        validate_dependency_base(supported[variant], base)
        if base["workerProtocol"] != engine["workerProtocol"]:
            raise ValueError("engine and selected base worker protocols differ")
        bases[variant] = base
    if bases.keys() != supported.keys():
        raise ValueError("official publication requires every supported base")
    catalog = Lockfile.from_record_json((sources / "official-packs.lock").read_text())
    if not catalog.packs:
        raise ValueError("official publication requires selected packs")
    libraries = {}
    for pack in catalog.packs:
        archive = sources / f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
        if artifact_digest(archive.read_bytes()) != pack.artifact_digest:
            raise ValueError(f"official publication archive digest mismatch: {pack.pack}")
        with zipfile.ZipFile(archive) as wheel:
            if not any(Path(name).name == "dinkster-pack.toml" for name in wheel.namelist()):
                name, version, requirements = library_metadata(archive)
                if (name, version) != (pack.pack, pack.version) or pack.claims:
                    raise ValueError(f"official library source identity mismatch: {pack.pack}")
                libraries[pack.pack] = requirements
    node_names = {pack.pack for pack in catalog.packs} - libraries.keys()
    dependencies: dict[str, tuple[PackDependency, ...]] = {}
    required = {
        f"{pack.pack}-{pack.version}-{variant}.pack-lock.json": (pack.pack, variant)
        for pack in catalog.packs
        for variant in bases
    }
    supplied = {path.name: path for path in pack_locks}
    if len(supplied) != len(pack_locks) or supplied.keys() != required.keys():
        raise ValueError("official publication dependency lock coverage mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="official-publication-", dir=output.parent
    ) as directory:
        work = Path(directory)
        staged = work / "maps"
        staged.mkdir()
        for pack in catalog.packs:
            archive = sources / f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
            if pack.publisher != "dinkster":
                raise ValueError(f"official publication source identity mismatch: {pack.pack}")
            if pack.pack in libraries:
                dependencies[pack.pack] = ()
                requirements = libraries[pack.pack]
            else:
                extracted = unpack_artifact(archive, work / pack.pack, pack.artifact_digest)
                manifest = load_manifest(pack_manifest_path(extracted))
                dependencies[pack.pack] = manifest.dependencies
                requirements = manifest.requires
                verify_pack_prerequisites(manifest.root, requirements)
                if (
                    manifest.publisher != "dinkster"
                    or manifest.name != pack.pack
                    or manifest.compatibility is None
                    or manifest.compatibility.version != pack.version
                ):
                    raise ValueError(f"official publication source identity mismatch: {pack.pack}")
            for value in requirements:
                requirement = Requirement(value)
                name = canonicalize_name(requirement.name)
                if name in node_names:
                    raise ValueError(f"wheel.requires-pack: {pack.pack} requires node pack {name}")
                # A consumer-only release still needs the public helper to be active.
                if name in libraries or name == HELPER:
                    if requirement.url:
                        raise ValueError("official library dependencies must use version ranges")
                    dependencies[pack.pack] += (PackDependency(name, str(requirement.specifier)),)
            bindings = {}
            for variant, base in sorted(bases.items()):
                name = f"{pack.pack}-{pack.version}-{variant}.pack-lock.json"
                path = supplied[name]
                lock = PackLock.read(path)
                if (lock.pack, lock.variant) != required[name]:
                    raise ValueError(
                        f"official publication dependency lock identity mismatch: {name}"
                    )
                if pack.pack in libraries:
                    require_library_target(
                        pack.pack, pack.version, lock.engine, libraries[pack.pack], engine
                    )
                if not SpecifierSet(lock.requires_python).contains(
                    base["python"], prereleases=True
                ):
                    raise ValueError(f"dependency lock excludes supported base Python: {name}")
                urls = [*lock.indexes, *(w.url for p in lock.packages for w in p.wheels)]
                for url in urls:
                    origin = urlsplit(url)
                    if (
                        origin.scheme not in {"https", "http"}
                        or not origin.hostname
                        or origin.username is not None
                        or origin.password is not None
                    ):
                        raise ValueError(f"dependency lock contains a nonportable URL: {name}")
                if any(
                    type(w.size) is not int or w.size < 1 for p in lock.packages for w in p.wheels
                ):
                    raise ValueError(f"dependency lock contains an invalid wheel size: {name}")
                bindings[variant] = {
                    "baseId": base["id"],
                    "artifactDigest": pack.artifact_digest,
                    "lock": json.loads(path.read_bytes()),
                }
            (staged / f"{pack.pack}-{pack.version}.json").write_text(
                json.dumps(bindings, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="ascii",
            )
        staged.rename(output)
    selected = {pack.pack: pack for pack in catalog.packs}
    if candidate_releases is not None:
        if (
            registry is not None
            or not preflight_registry
            or not candidate_releases <= selected.keys()
        ):
            raise ValueError("candidate routing requires read-only preflight of selected sources")
        required_active = {
            d.pack for deps in dependencies.values() for d in deps
        } - candidate_releases
        if not required_active <= selected.keys():
            raise ValueError("candidate validation lacks a required provider")
    else:
        required_active = set()
    ordered: list[LockedPack] = []
    pending = list(catalog.packs)
    while pending:
        pending_names = {pack.pack for pack in pending}
        ready = [
            pack
            for pack in pending
            if all(dep.pack not in pending_names for dep in dependencies[pack.pack])
        ]
        if not ready:
            raise ValueError("official publication has cyclic pack dependencies")
        for pack in ready:
            for dep in dependencies[pack.pack]:
                if dep.pack in selected and not dep.accepts(selected[dep.pack].version):
                    raise ValueError(f"{pack.pack}: selected {dep.pack} excludes {dep.version}")
        ordered.extend(ready)
        pending = [pack for pack in pending if pack not in ready]
    public = set()
    endpoint = registry.endpoint if registry is not None else preflight_registry
    if endpoint is not None:
        for pack in catalog.packs:
            archive = sources / f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
            published = official_release(endpoint, pack, archive.stat().st_size)
            if published is None:
                if pack.pack in required_active:
                    raise RegistryPublishError(
                        f"{pack.pack}@{pack.version}: required provider is not active"
                    )
                continue
            bindings = json.loads((output / f"{pack.pack}-{pack.version}.json").read_bytes())
            actual = published.get("installLocks", {})
            if actual.keys() != bindings.keys():
                raise RegistryPublishError(
                    f"{pack.pack}@{pack.version}: published archive or install locks differ; "
                    "bump the pack version"
                )
            # Existing artifact/base bindings are immutable, including candidate order.
            for variant, binding in bindings.items():
                recorded = actual[variant]
                if any(recorded.get(key) != binding[key] for key in ("baseId", "artifactDigest")):
                    raise RegistryPublishError(
                        f"{pack.pack}@{pack.version}: published binding differs: {variant}"
                    )
                digest, size = recorded.get("digest"), recorded.get("size")
                expected_path = (
                    f"/v1/packs/{quote(pack.pack, safe='')}/versions/"
                    f"{quote(pack.version, safe='')}/locks/{variant}"
                )
                if (
                    recorded.get("url") != expected_path
                    or not isinstance(digest, str)
                    or validate_artifact_digest(digest)
                    or type(size) is not int
                    or not 1 <= size <= MEBIBYTE
                ):
                    raise RegistryPublishError("invalid published lock URL, digest or size")
                lock_url = urljoin(endpoint.rstrip("/") + "/", recorded["url"])
                origin, registry_origin = urlsplit(lock_url), urlsplit(endpoint)
                if (
                    (origin.scheme, origin.netloc)
                    != (registry_origin.scheme, registry_origin.netloc)
                    or origin.query
                    or origin.fragment
                    or not recorded.get("url")
                ):
                    raise RegistryPublishError("published lock URL must belong to its registry")
                lock_url += "?" + urlencode({"baseId": binding["baseId"]})
                try:
                    with urllib.request.urlopen(lock_url, timeout=60) as response:
                        raw = response.read(size + 1)
                    if len(raw) != size or artifact_digest(raw) != digest:
                        raise ValueError("published lock digest or size mismatch")
                    retained = json.loads(raw)
                    payload = json.dumps(
                        retained, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode("ascii")
                    if "blake3:" + blake3(payload).hexdigest() != recorded.get("digest") or len(
                        payload
                    ) != recorded.get("size"):
                        raise ValueError("published lock digest or size mismatch")
                    lock = PackLock.from_json(payload)
                    if (lock.pack, lock.variant) != (pack.pack, variant):
                        raise ValueError("published lock identity mismatch")
                    if any(package.name == pack.pack for package in lock.packages):
                        raise ValueError("published lock repeats the outer pack wheel")
                    if not SpecifierSet(lock.requires_python).contains(
                        bases[variant]["python"], prereleases=True
                    ):
                        raise ValueError("published lock excludes supported base Python")
                except (OSError, ValueError) as exc:
                    raise RegistryPublishError(
                        f"{pack.pack}@{pack.version}: cannot verify published lock: {exc}"
                    ) from exc
                if candidate_releases is not None and binding["lock"] != retained:
                    raise RegistryPublishError(
                        f"{pack.pack}@{pack.version}: {variant} lock differs; bump the pack version"
                    )
                binding["lock"] = retained
            expected = {}
            for variant, binding in bindings.items():
                payload = json.dumps(
                    binding["lock"], sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode("ascii")
                expected[variant] = {
                    "baseId": binding["baseId"],
                    "artifactDigest": binding["artifactDigest"],
                    "digest": "blake3:" + blake3(payload).hexdigest(),
                    "size": len(payload),
                }
            if any(
                {key: actual[variant].get(key) for key in binding} != binding
                for variant, binding in expected.items()
            ):
                raise RegistryPublishError(
                    f"{pack.pack}@{pack.version}: published archive or install locks differ; "
                    "bump the pack version"
                )
            (output / f"{pack.pack}-{pack.version}.json").write_text(
                json.dumps(bindings, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="ascii",
            )
            public.add(pack.pack)

    if endpoint is not None and candidate_releases is None:
        # Only the isolated rehearsal and exact snapshot tag authorize a batch.
        sha = os.environ.get("GITHUB_SHA", "")
        snapshot = (
            os.environ.get("GITHUB_REPOSITORY") == "Kosinkadink/dinkster-nodes"
            and os.environ.get("GITHUB_EVENT_NAME") == "push"
            and re.fullmatch("[0-9a-f]{40}", sha)
            and os.environ.get("GITHUB_REF") == f"refs/tags/packs-node-declaration-snapshot-{sha}"
        )
        if not snapshot and endpoint != "http://registry:8000":
            _check_write_allowance(
                endpoint,
                engine_manifest,
                selected,
                public,
                output,
                write_allowance,
                publishing=registry is not None,
            )
    result: list[dict[str, object]] = []
    candidates: dict[str, str] = {}
    for pack in ordered if registry is not None else catalog.packs:
        locks = output / f"{pack.pack}-{pack.version}.json"
        row: dict[str, object] = {
            "pack": pack.pack,
            "version": pack.version,
            "artifactDigest": pack.artifact_digest,
            "locks": str(locks),
        }
        if candidate_releases is not None:
            row["state"] = "active" if pack.pack in public else "absent"
        result.append(row)
        if registry is not None:
            if pack.pack in public:
                row.update(state="published")
                (output / "result.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
                continue
            for dep in dependencies[pack.pack]:
                _wait_active(
                    registry,
                    dep,
                    selected[dep.pack].version if dep.pack in selected else None,
                    candidates.get(dep.pack),
                    time.monotonic() + activation_timeout,
                    selected[dep.pack].artifact_digest if dep.pack in selected else None,
                )
            row["state"] = "submitting"
            (output / "result.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            try:
                verdict = publish_release(
                    registry,
                    sources / f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl",
                    pack.pack,
                    pack.version,
                    locks=locks,
                    engine={
                        "commit": str(engine["commit"]),
                        "manifestDigest": content_digest(engine_manifest),
                    },
                )
            except RegistryPublishError as exc:
                raise RegistryPublishError(
                    f"{pack.pack}@{pack.version}: publication refused (not retried); "
                    f"if archive or install locks changed, bump the pack version: {exc}"
                ) from exc
            row.update(state=verdict.state, candidateId=verdict.candidate_id)
            candidates[pack.pack] = verdict.candidate_id
            (output / "result.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            try:
                _wait_active(
                    registry,
                    PackDependency(pack.pack, "==" + pack.version),
                    pack.version,
                    verdict.candidate_id,
                    time.monotonic() + activation_timeout,
                    pack.artifact_digest,
                )
            except RegistryPublishError as exc:
                row["reason"] = str(exc)
                (output / "result.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
                raise
            row["state"] = "published"
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _check_write_allowance(
    endpoint: str,
    engine_manifest: Path,
    selected: dict[str, LockedPack],
    public: set[str],
    output: Path,
    allowance: str,
    *,
    publishing: bool,
) -> None:
    missing = selected.keys() - public
    if not missing and not allowance:
        return
    if len(missing) > 1:
        if publishing or allowance:
            raise RegistryPublishError("publication requires one exact reviewed write allowance")
        return
    indexed = published_versions(endpoint, set(selected))
    if public != {p.pack for p in selected.values() if (p.pack, p.version) in indexed}:
        raise RegistryPublishError("API and static versions disagree; reconcile before publishing")
    # Hash the effective installation after replacing fresh resolutions with
    # verified immutable registry locks. On replay the same release may be active.
    bindings = {
        f"{item.pack}@{item.version}": content_digest(output / f"{item.pack}-{item.version}.json")
        for item in selected.values()
    }
    identity = json.dumps([endpoint, content_digest(engine_manifest), bindings], sort_keys=True)
    digest = hashlib.sha256(identity.encode("ascii")).hexdigest()
    if missing:
        pack = selected[next(iter(missing))]
        release = f"{pack.pack}@{pack.version}"
        proposal = f"{release}#sha256:{digest}"
        (output / "proposed-write.txt").write_text(proposal + "\n", encoding="ascii")
    else:
        release = allowance.partition("#")[0]
    if (publishing or allowance) and (
        release not in bindings or allowance != f"{release}#sha256:{digest}"
    ):
        raise RegistryPublishError("publication requires one exact reviewed write allowance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--base-manifest", required=True, action="append", type=Path)
    parser.add_argument("--pack-lock", required=True, action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--check-published", action="store_true")
    parser.add_argument("--allow-write", default="")
    parser.add_argument("--registry", default="https://registry.dinkster.org")
    args = parser.parse_args()
    try:
        result = publish_official_packs(
            args.release.resolve(),
            args.sources.resolve(),
            args.base_manifest,
            args.pack_lock,
            args.output.resolve(),
            registry=NamedRegistry("", args.registry, token_env="DINKSTER_REGISTRY_TOKEN")
            if args.publish
            else None,
            preflight_registry=args.registry if args.check_published else None,
            write_allowance=args.allow_write,
        )
    except RegistryPublishError as exc:
        if args.output.exists():
            (args.output / "failure.txt").write_text(str(exc) + "\n", encoding="utf-8")
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result))
