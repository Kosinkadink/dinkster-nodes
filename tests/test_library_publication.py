from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest


def test_release_roots_are_distinct_from_installed_validation_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_workers.manifest import ManifestError

    from scripts import check_release_candidates as routing
    from scripts.select_official_packs import (
        UnmetRequirement,
        candidate_groups,
        publication_plan,
        publication_selection,
    )

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    # Real Git trees keep the fixture independent of author settings and checkout history.
    git("init", "-q")
    git("symbolic-ref", "HEAD", "refs/fixtures/current")

    def snapshot() -> str:
        git("add", ".")
        tree = git("write-tree")
        git("update-ref", "refs/fixtures/current", tree)
        return tree

    def pack(name: str, version: str, requires: str = "") -> None:
        directory = tmp_path / "packages" / f"dinkster-nodes-{name}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "dinkster-pack.toml").write_text(
            f'[pack]\nname = "{name}"\npublisher = "dinkster"\n'
            f'version = "{version}"\nengine = ">=0.2,<1"\n'
            f'[pack.entry]\nnodes = "{name}:NODES"\n'
            '[pack.contracts]\nhost = "dinkster-pack-host/1"\napi = "dinkster-api/v1"\n'
            f"[pack.dependencies]\n{requires}\n"
        )
        (directory / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "{version}"\n'
        )

    def video(version: str, revision: int = 1) -> None:
        pack("video", version, 'image = ">=1,<2"')
        (tmp_path / "uv.lock").write_text(
            f'revision = {revision}\n[[package]]\nname = "video"\nversion = "{version}"\n'
            'source = { editable = "packages/dinkster-nodes-video" }\n'
        )

    pack("image", "1.0")
    pack("vision", "1.0")
    pack("effect", "1.0", 'video = ">=1"')
    pack("other", "1.0", 'image = ">=1"')
    pack("broken", "1.0", 'missing = ">=1"')
    video("1.0")
    base = snapshot()
    vision = tmp_path / "packages/dinkster-nodes-vision/src/vision/sam3"
    vision.mkdir(parents=True)
    (vision / "nodes.py").write_text("VALUE = 1")
    current = snapshot()
    assert publication_selection(tmp_path, base) == ("vision",)
    base = current
    video("1.1")
    snapshot()
    assert publication_selection(tmp_path, base) == ("video",)
    assert publication_plan(tmp_path, base).validation == ("effect", "image", "video")

    pack("broken", "1.1", 'missing = ">=1"')
    snapshot()
    assert publication_plan(tmp_path, base, pack="video").releases == (("video",),)
    with pytest.raises(ValueError, match="broken requires missing"):
        publication_plan(tmp_path, base, pack="broken")

    checked = []

    def check_group(root, plan, inputs, output, registry):
        checked.append(plan.validation)
        return []

    monkeypatch.setattr(routing, "check_group", check_group)

    def route(label: str, first: str | None = None):
        return routing.check_candidates(
            tmp_path, base, tmp_path, tmp_path / label, "http://localhost", first=first
        )

    for first in ("broken", "video"):
        rows = route(first, first)
        assert rows[0]["directory"] == first
        by_name = {row["directory"]: row for row in rows}
        assert "broken requires missing" in str(by_name["broken"]["error"])
        assert "error" not in by_name["video"]
        assert checked.pop() == ("effect", "image", "video")
    video("1.1", revision=2)
    snapshot()
    with pytest.raises(ValueError, match="broken requires missing"):
        publication_plan(tmp_path, base, pack="video")
    (shared,) = route("global")
    assert "broken requires missing" in str(shared["error"]) and not checked
    video("1.1")
    pack("image", "2.0")
    snapshot()
    with pytest.raises(ValueError, match="video requires image"):
        publication_plan(tmp_path, base, pack="video")
    pack("image", "1.1")
    pack("broken", "1.1")
    snapshot()
    plan = publication_plan(tmp_path, base)
    assert plan.releases == (("broken",), ("image", "video"))
    assert "other" in plan.validation
    assert publication_plan(tmp_path, base, pack="video").releases == (("image", "video"),)

    def resolve(group, directory) -> dict[str, object]:
        from dinkster_workers.provision import ProvisionError

        if "broken" in group.validation:
            raise ProvisionError("native dependency conflict")
        return {"locks": list(group.validation)}

    for name in ("broken", "video"):
        results = routing.run_groups(
            tmp_path, base, tmp_path / f"native-{name}", resolve, first=name
        )
        groups = {row["directory"]: row for row in results}
        assert groups["broken"]["error"] == "native dependency conflict"
        assert groups["image"]["locks"] == ["effect", "image", "other", "video"]
    assert not publication_plan(tmp_path, "0" * 40).releases

    # A change without a version bump still reaches immutable preflight. The unchanged
    # video intermediary must not split the image provider from its changed consumer.
    previous = snapshot()
    for name in ("effect", "image"):
        (tmp_path / "packages" / f"dinkster-nodes-{name}" / "nodes.py").write_text("VALUE = 2")
    snapshot()
    assert publication_plan(tmp_path, previous).releases == (("image", "effect"),)
    manifest = tmp_path / "packages/dinkster-nodes-broken/dinkster-pack.toml"
    original = manifest.read_text()
    manifest.write_text("[pack")
    snapshot()
    with pytest.raises(ManifestError, match="invalid TOML"):
        route("malformed")
    manifest.write_text(original.replace('name = "broken"', 'name = "ambiguous"'))
    snapshot()
    with pytest.raises(ValueError, match="identities differ"):
        route("ambiguous")
    assert not checked

    manifest.write_text(original)
    helper = tmp_path / "packages/helpers"
    helper.mkdir()
    (helper / "pyproject.toml").write_text(
        '[project]\nname = "helpers"\nversion = "1.0"\ndependencies = ["dinkster-api>=0.4"]\n'
        '[tool.dinkster]\nofficial-library = true\nengine = ">=0.3"\n'
    )
    pack("image", "1.1", 'helpers = ">=1"')
    snapshot()
    catalog = candidate_groups(tmp_path, base)
    target = {"version": "0.3", "artifacts": [{"name": "dinkster_api-0.4-py3-none-any.whl"}]}
    for name in ("helpers", "video"):
        assert "helpers" in catalog.providers({name}, target)
        with pytest.raises(UnmetRequirement, match="helpers@1.0 declares engine"):
            catalog.providers({name}, dict(target, version="0.2"))
        with pytest.raises(UnmetRequirement, match="helpers requires dinkster-api"):
            catalog.providers(
                {name},
                dict(
                    target, version="0.5", artifacts=[{"name": "dinkster_api-0.3-py3-none-any.whl"}]
                ),
            )
    assert catalog.providers({"broken"}, dict(target, version="0.2")) == ("broken",)


@pytest.mark.parametrize("version", ["0.0.7.dev1053", "0.0.7", "0.0.7.dev4+g" + "a" * 40])
def test_published_engine_uses_indexed_provenance_not_a_local_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    from scripts.prepare_official_publication import publication_target, published_engine

    payload = b"verified engine constraints\n"
    manifest = {
        "format": "dinkster.engine/1",
        "repository": "Kosinkadink/Dinkster",
        "version": version,
        "label": f"2026-11-15-{version.split('+')[0]}",
        "commit": "a" * 40,
        "workerProtocol": 12,
        "artifacts": [
            {
                "name": "constraints.txt",
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
    }
    data = json.dumps(manifest).encode()
    sha = hashlib.sha256(data).hexdigest()
    name = f"{manifest['label']}-{sha[:8]}"
    tag = "main-" + name if ".dev" in version else "v" + version
    row = {**manifest, "sha256": sha, "path": "engine/" + name}

    def metadata(mirror, path):
        return json.dumps([row]).encode() if path == "engine/index.json" else data

    def artifact(mirrors, filename, destination, digest, size):
        assert mirrors == (f"https://github.com/Kosinkadink/Dinkster/releases/download/{tag}",)
        assert hashlib.sha256(payload).hexdigest() == digest
        assert len(payload) == size
        destination.write_bytes(payload)

    monkeypatch.setattr("scripts.prepare_official_publication.read_metadata", metadata)
    monkeypatch.setattr("scripts.prepare_official_publication.fetch_artifact", artifact)
    (tmp_path / "pyproject.toml").write_text(
        '[tool.uv.sources]\ndinkster = { url = "https://example.org/package-only.whl" }\n'
        f'[tool.dinkster.published]\nengine-release = "sha256:{sha}"\n'
    )
    target = publication_target(tmp_path)
    with pytest.raises(ValueError, match="pinned digest"):
        published_engine(tmp_path, "sha256:" + "0" * 64)
    assert published_engine(tmp_path, target) == manifest
    assert (tmp_path / "engine/constraints.txt").read_bytes() == payload
    assert (tmp_path / "engine/release-manifest.json").read_bytes() == data
    row["commit"] = "b" * 40
    with pytest.raises(ValueError, match="published engine identity mismatch"):
        published_engine(tmp_path, target)


def _engine_and_base(tmp_path: Path) -> tuple[Path, Path]:
    from tests.registry_fixtures import _wheel

    base = {
        "format": "dinkster.base/1",
        "variant": "linux-cpu",
        "platform": {"os": "linux", "arch": "x86_64"},
        "python": "3.12.9",
        "interpreter": {},
        "wheels": [],
        "replaces": [],
        "workerProtocol": 12,
        "nvidia": None,
        "archive": {"format": "tar+zstd"},
    }
    identity = hashlib.sha256(
        json.dumps(base, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    base["id"] = "sha256:" + identity
    base["archive"]["parts"] = []
    bases = tmp_path / "bases/linux-cpu"
    bases.mkdir(parents=True)
    (bases / "manifest.json").write_text(json.dumps(base))
    engine = tmp_path / "engine"
    engine.mkdir()
    api = _wheel(engine, "dinkster-api", "0.0.4", "dinkster_api", "")
    (engine / "release-manifest.json").write_text(
        json.dumps(
            {
                "format": "dinkster.engine/1",
                "repository": "Kosinkadink/Dinkster",
                "version": "0.0.4.dev123",
                "commit": "c" * 40,
                "workerProtocol": 12,
                "artifacts": [
                    {"name": api.filename, "size": api.size, "sha256": api.sha256},
                    {
                        "name": "constraints.txt",
                        "size": 0,
                        "sha256": hashlib.sha256(b"").hexdigest(),
                    },
                ],
                "dependencies": {"linux-cpu": {"base": base["id"], "wheels": []}},
            }
        )
    )
    return engine, bases.parent


def test_receipts_keep_independent_success_but_reject_incomplete_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from dinkster_registry import Lockfile
    from dinkster_supervisor.environment_state import content_digest
    from dinkster_workers.manifest import PackDependency

    from scripts import check_candidate_receipts as receipts
    from scripts.check_native_candidates import native_evidence
    from scripts.check_publication_controls import CONSUMER, HELPER, prepare_fixture
    from scripts.select_official_packs import CandidateGroups

    monkeypatch.setenv("UV_NO_INDEX", "1")
    root = Path(__file__).resolve().parents[1]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    other = "dinkster-other"
    catalog = CandidateGroups(
        ((CONSUMER,), (other,)),
        False,
        dict.fromkeys([CONSUMER, HELPER, other], "0.0.1"),
        {CONSUMER: [PackDependency(HELPER, ">=0.0.1")], HELPER: [], other: []},
        {},
        {},
    )
    monkeypatch.setattr(receipts, "candidate_groups", lambda *_: catalog)
    engine, bases = _engine_and_base(tmp_path)
    variant = "linux-cpu"
    native = tmp_path / "native"
    group = native / variant / CONSUMER
    prepare_fixture(bases, group, engine=engine)
    source = group / "sources/official-packs.lock"
    packs = Lockfile.from_record_json(source.read_text()).packs
    source.write_text(
        Lockfile.of(
            [replace(p, source=f"git:Kosinkadink/dinkster-nodes@{head}") for p in packs]
        ).record_json()
    )
    identity = content_digest(engine / "release-manifest.json")
    locks = tuple((group / "locks").glob("*.pack-lock.json"))
    (group / "locks/engine.json").write_text(
        json.dumps(
            {
                "packSourceCommit": head,
                "engineRelease": identity,
                "engineVersion": "0.0.4.dev123",
                "engineCommit": "c" * 40,
                "variant": variant,
                "baseId": json.loads((bases / variant / "manifest.json").read_bytes())["id"],
            }
        )
    )
    report = group.parent / "results.json"
    report.write_text(
        json.dumps(
            [
                {
                    "directory": other,
                    "releases": [[other]],
                    "validation": [other],
                    "error": "conflict",
                },
                {
                    "directory": CONSUMER,
                    "releases": [[CONSUMER]],
                    "validation": [CONSUMER, HELPER],
                    **native_evidence(variant, source, locks),
                },
            ]
        )
    )
    gates = tmp_path / "gates.json"
    shared = dict.fromkeys(["sources", "contracts", "tests"], "pass")
    checks = {
        "validation": [CONSUMER, HELPER],
        "unpublished": [CONSUMER],
        "providers": "pass",
        "scanner": "pass",
        "preflight": "pass",
        "installed": "pass",
    }

    def run() -> dict:
        gates.write_text(
            json.dumps(
                {
                    "head": head,
                    "before": "a" * 40,
                    "engineRelease": identity,
                    "shared": shared,
                    "native": {variant: content_digest(report)},
                    "groups": {CONSUMER: checks},
                }
            )
        )
        return receipts.check_receipts(root, "a" * 40, group, native, gates)

    result = run()
    assert result["failed"] and result["groups"][1]["errors"] == {variant: "conflict"}
    assert result["groups"][0]["eligible"] == [CONSUMER]
    checks["providers"] = "fail"
    assert not run()["groups"][0]["eligible"]
    checks["providers"] = "pass"
    shared["tests"] = "fail"
    with pytest.raises(ValueError, match="shared gates"):
        run()
    shared["tests"] = "pass"
    locks[0].write_bytes(locks[0].read_bytes() + b" ")
    with pytest.raises(ValueError, match="native receipt mismatch"):
        run()


def test_incompatible_publication_control_reaches_publisher_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.check_publication_controls import CONSUMER, HELPER, prepare_fixture
    from scripts.publish_official_packs import publish_official_packs

    monkeypatch.setenv("UV_NO_INDEX", "1")
    engine, bases = _engine_and_base(tmp_path)
    output = tmp_path / "broken"
    prepare_fixture(bases, output, incompatible=True, engine=engine)
    with pytest.raises(ValueError, match=f"{CONSUMER}: selected {HELPER} excludes >=2"):
        publish_official_packs(
            output / "engine",
            output / "sources",
            list((output / "bases").glob("*/manifest.json")),
            list((output / "locks").glob("*.pack-lock.json")),
            output / "publication",
        )


def test_preflight_accepts_versions_published_by_the_bound_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from blake3 import blake3
    from dinkster_registry import artifact_digest

    from dinkster.registries import NamedRegistry, RegistryPublishError
    from scripts.check_publication_controls import CONSUMER, HELPER, prepare_fixture
    from scripts.publish_official_packs import publish_official_packs
    from tests.registry_fixtures import _serve_artifacts

    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    engine, bases = _engine_and_base(tmp_path)
    fixture = tmp_path / "fixture"
    prepare_fixture(bases, fixture)
    inputs = (
        engine,
        fixture / "sources",
        list((fixture / "bases").glob("*/manifest.json")),
        list((fixture / "locks").glob("*.pack-lock.json")),
    )
    publish_official_packs(*inputs, tmp_path / "prepared")
    records: dict[str, dict] = {}
    files: dict[str, bytes | Callable[[], bytes]] = {}
    for prepared in (tmp_path / "prepared").glob("dinkster-*.json"):
        pack, version = prepared.stem.rsplit("-", 1)
        path = f"/v1/packs/{pack}/versions/{version}"
        archive = fixture / "sources" / f"{pack.replace('-', '_')}-{version}-py3-none-any.whl"
        locks = {}
        for variant, binding in json.loads(prepared.read_bytes()).items():
            payload = json.dumps(binding["lock"], sort_keys=True, separators=(",", ":")).encode()
            files[f"{path}/locks/{variant}?baseId={binding['baseId'].replace(':', '%3A')}"] = (
                payload
            )
            locks[variant] = {
                "baseId": binding["baseId"],
                "artifactDigest": binding["artifactDigest"],
                "digest": "blake3:" + blake3(payload).hexdigest(),
                "size": len(payload),
                "url": f"{path}/locks/{variant}",
            }
        records[path] = {
            "state": "active",
            "packName": pack,
            "version": version,
            "artifact": {
                "digest": artifact_digest(archive.read_bytes()),
                "size": archive.stat().st_size,
            },
            "installLocks": locks,
        }
        files[path] = lambda path=path: json.dumps(records[path]).encode()

    def static_catalog() -> bytes:
        items = [
            {"name": record["packName"], "version": record["version"]}
            for path, record in records.items()
            if path in files
        ]
        return json.dumps({"schemaVersion": 1, "items": items}).encode()

    files["/static/packs/index.json"] = static_catalog
    requests = []
    server = _serve_artifacts(files, requests)
    endpoint = f"http://127.0.0.1:{server.server_port}"

    def preflight(name: str, principal: str) -> None:
        for record in records.values():
            record["publishedBy"] = {"kind": "interactive", "principalId": principal}
        publish_official_packs(*inputs, tmp_path / name, preflight_registry=endpoint)

    def candidate(name: str) -> dict:
        rows = publish_official_packs(
            *inputs,
            tmp_path / name,
            preflight_registry=endpoint,
            candidate_releases=frozenset({CONSUMER}),
        )
        return {row["pack"]: row["state"] for row in rows}

    try:
        preflight("owner", "u_01a192bb-a823-7cc0-9a96-4d49ecfd7d5a")
        preflight("operator", "dinkster")
        helper = f"/v1/packs/{HELPER}/versions/0.0.1"
        with monkeypatch.context() as patch:
            patch.delitem(files, helper)
            with pytest.raises(RegistryPublishError, match="required provider is not active"):
                candidate("missing-provider")
        with monkeypatch.context() as patch:
            consumer = f"/v1/packs/{CONSUMER}/versions/0.0.1"
            patch.delitem(files, consumer)
            assert candidate("new") == {HELPER: "active", CONSUMER: "absent"}
            preflight("review", "dinkster")
            allowance = (tmp_path / "review/proposed-write.txt").read_text().strip()
            assert allowance.startswith(f"{CONSUMER}@0.0.1#sha256:")

            def submit(name: str, approved: str = "") -> None:
                publish_official_packs(
                    *inputs,
                    tmp_path / name,
                    registry=NamedRegistry("test", endpoint),
                    write_allowance=approved,
                )

            with pytest.raises(RegistryPublishError, match="exact reviewed write allowance"):
                submit("no-approval")
            with pytest.raises(RegistryPublishError, match="exact reviewed write allowance"):
                submit("wrong-pack", allowance.replace(CONSUMER, HELPER))
            with monkeypatch.context() as drift:
                drift.setitem(files, "/static/packs/index.json", b'{"schemaVersion":1,"items":[]}')
                with pytest.raises(RegistryPublishError, match="API and static versions disagree"):
                    submit("static-drift", allowance)
            with monkeypatch.context() as drift:
                drift.delitem(files, helper)
                with pytest.raises(RegistryPublishError, match="exact reviewed write allowance"):
                    submit("expanded", allowance)
            with monkeypatch.context() as drift:
                retained = next(key for key in files if key.startswith(helper + "/locks/"))
                body = files[retained]
                assert isinstance(body, bytes)
                updated = body.replace(b"http://wheels:8000", b"http://other:8000")
                assert updated != body
                drift.setitem(files, retained, updated)
                binding = records[helper]["installLocks"]["linux-cpu"]
                drift.setitem(binding, "digest", artifact_digest(updated))
                drift.setitem(binding, "size", len(updated))
                with pytest.raises(RegistryPublishError, match="exact reviewed write allowance"):
                    submit("changed-provider", allowance)
        assert candidate("matching") == {HELPER: "active", CONSUMER: "active"}
        lock = next((fixture / "locks").glob(f"{CONSUMER}-*.pack-lock.json"))
        original = lock.read_bytes()
        lock.write_bytes(original.replace(b"http://wheels:8000", b"http://other:8000"))
        with pytest.raises(RegistryPublishError, match="lock differs; bump the pack version"):
            candidate("lock-drift")
        lock.write_bytes(original)
        replay = publish_official_packs(
            *inputs, tmp_path / "replayed", registry=NamedRegistry("test", endpoint)
        )
        assert len(replay) == len(records)
        assert all(row["state"] == "published" and "candidateId" not in row for row in replay)
        assert not any(path.startswith("/v1/publish/") for path, _ in requests)

        def accept() -> bytes:
            files[consumer] = json.dumps(records[consumer]).encode()
            return json.dumps({"status": "queued", "candidateId": CONSUMER}).encode()

        target = f"/v1/publish/{CONSUMER}/versions/0.0.1"
        with monkeypatch.context() as patch:
            patch.delitem(files, consumer)
            patch.setitem(files, target, accept)
            submit("approved", allowance)
            submit("replay", allowance)
            assert [path for path, _ in requests if path.startswith("/v1/publish/")] == [target]
        with pytest.raises(RegistryPublishError, match="published by 'u_other', not by publisher"):
            preflight("other", "u_other")
        next(iter(records.values()))["artifact"]["digest"] = "blake3:" + "0" * 64
        with pytest.raises(RegistryPublishError, match="bump the pack version"):
            preflight("changed", "u_01a192bb-a823-7cc0-9a96-4d49ecfd7d5a")
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("status", ["active", "rejected", "review", "queued"])
def test_publication_stops_before_later_packs_when_activation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    from dinkster_registry import LockedPack, Lockfile, artifact_digest
    from dinkster_workers.pack_lock import PackLock

    from dinkster.registries import NamedRegistry, RegistryPublishError
    from scripts.check_publication_controls import CONSUMER, HELPER, prepare_fixture
    from scripts.publish_official_packs import publish_official_packs
    from tests.registry_fixtures import _serve_artifacts, _wheel

    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REPOSITORY", "Kosinkadink/dinkster-nodes")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_REF", "refs/tags/packs-node-declaration-snapshot-" + "a" * 40)
    engine, bases = _engine_and_base(tmp_path)
    fixture = tmp_path / "fixture"
    prepare_fixture(bases, fixture)
    sources = fixture / "sources"
    independent = "dinkster-dry-run-independent"
    wheel = _wheel(sources, independent, "0.0.1", "independent", "VALUE = 91\n")
    catalog_path = sources / "official-packs.lock"
    catalog = Lockfile.from_record_json(catalog_path.read_text())
    catalog_path.write_text(
        Lockfile.of(
            (
                *catalog.packs,
                LockedPack(
                    independent,
                    "0.0.1",
                    artifact_digest((sources / wheel.filename).read_bytes()),
                    "dinkster",
                    (),
                ),
            )
        ).record_json()
    )
    PackLock(independent, "linux-cpu", ">=3.12", (), (), (), engine=">=0.0.2").write(
        fixture / "locks" / f"{independent}-0.0.1-linux-cpu.pack-lock.json"
    )
    submissions = []
    files: dict[str, bytes | Callable[[], bytes]] = {}

    def submit(pack: str) -> bytes:
        submissions.append(pack)
        archive = sources / f"{pack.replace('-', '_')}-0.0.1-py3-none-any.whl"
        if status == "active":
            files[f"/v1/packs/{pack}/versions/0.0.1"] = json.dumps(
                {
                    "state": "active",
                    "packName": pack,
                    "version": "0.0.1",
                    "artifact": {"digest": artifact_digest(archive.read_bytes())},
                }
            ).encode()
        files[f"/v1/publish/{pack}"] = json.dumps({"status": status}).encode()
        return json.dumps({"status": "queued", "candidateId": pack}).encode()

    for pack in (HELPER, independent, CONSUMER):
        files[f"/v1/publish/{pack}/versions/0.0.1"] = lambda pack=pack: submit(pack)
    server = _serve_artifacts(files, [])
    output = tmp_path / "publication"
    try:
        registry = NamedRegistry("test", f"http://127.0.0.1:{server.server_port}")
        inputs = (
            engine,
            sources,
            list((fixture / "bases").glob("*/manifest.json")),
            list((fixture / "locks").glob("*.pack-lock.json")),
            output,
        )
        if status == "active":
            result = publish_official_packs(*inputs, registry=registry)
            assert submissions == [HELPER, independent, CONSUMER]
            assert [row["state"] for row in result] == ["published"] * 3
        else:
            with pytest.raises(RegistryPublishError, match="activation (refused|timed out)"):
                publish_official_packs(
                    *inputs, registry=registry, activation_timeout=0 if status == "queued" else 5
                )
            assert submissions == [HELPER]
            result = json.loads((output / "result.json").read_text())
            assert len(result) == 1
            assert result[0]["pack"] == HELPER
            assert result[0]["state"] != "published"
            assert "reason" in result[0]
    finally:
        server.shutdown()
        server.server_close()


def test_scanner_runtime_stages_unpublished_locked_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from dinkster_workers.pack_lock import LockedDistribution, PackLock
    from dinkster_workers.wheel_download import fetch_wheel

    from scripts.stage_publication_probe_index import stage_runtime
    from tests.registry_fixtures import _serve_artifacts, _wheel

    sources = tmp_path / "sources"
    sources.mkdir()
    wheel = _wheel(sources, "dinkster-pack-helpers", "0.0.7", "helper", "VALUE = 37\n")
    external = _wheel(tmp_path, "external", "1.0", "external", "VALUE = 91\n")
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts({}, requests)
    wheel = replace(wheel, url=f"http://127.0.0.1:{server.server_port}/{wheel.filename}")
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "release-manifest.json").write_text(
        json.dumps(
            {
                "format": "dinkster.engine/1",
                "version": "0.0.7",
                "commit": "a" * 40,
                "workerProtocol": 12,
                "artifacts": [
                    {
                        "name": "constraints.txt",
                        "size": 0,
                        "sha256": hashlib.sha256(b"").hexdigest(),
                    }
                ],
            }
        )
    )
    base = {
        "format": "dinkster.base/1",
        "variant": "linux-cpu",
        "platform": {"os": "linux", "arch": "x86_64"},
        "python": "3.12.9",
        "interpreter": {},
        "wheels": [],
        "replaces": [],
        "workerProtocol": 12,
        "nvidia": None,
        "archive": {"format": "tar+zstd"},
    }
    base["id"] = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(base, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
    )
    base["archive"]["parts"] = []
    bases = tmp_path / "bases/linux-cpu"
    bases.mkdir(parents=True)
    (bases / "manifest.json").write_text(json.dumps(base))
    locks = tmp_path / "locks"
    locks.mkdir()
    PackLock(
        "consumer",
        "linux-cpu",
        ">=3.12",
        ("dinkster-pack-helpers>=0.0.2,<1",),
        (),
        (
            LockedDistribution("dinkster-pack-helpers", "0.0.7", (wheel,)),
            LockedDistribution("external", "1.0", (external,)),
        ),
    ).write(locks / "consumer-linux-cpu.pack-lock.json")
    monkeypatch.setattr("dinkster_supervisor.environment_artifacts.acquire", lambda *args: None)
    try:
        output = tmp_path / "runtime"
        stage_runtime(engine, bases.parent, locks, output, sources=sources)
        cached = fetch_wheel(wheel, output / "store/wheels", offline=True)
        assert cached.read_bytes() == (sources / wheel.filename).read_bytes()
        assert (
            fetch_wheel(external, output / "store/wheels", offline=True).read_bytes()
            == (tmp_path / external.filename).read_bytes()
        )
        assert requests == []
        candidate = sources / wheel.filename
        data = candidate.read_bytes()
        candidate.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with pytest.raises(ValueError, match="candidate wheel hash or size mismatch"):
            stage_runtime(engine, bases.parent, locks, tmp_path / "corrupt", sources=sources)
    finally:
        server.shutdown()
        server.server_close()


def test_probe_index_checks_direct_wheel_bytes_before_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from io import BytesIO

    from dinkster_registry import Lockfile

    from scripts import stage_publication_probe_index as probe

    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "official-packs.lock").write_text(Lockfile.of(()).record_json())
    output = tmp_path / "index"
    name = "direct-1-py3-none-any.whl"
    digest = hashlib.sha256(b"wheel").hexdigest()

    def resolve(*args, **kwargs):
        (output / "pylock.toml").write_text(
            '[[packages]]\nname = "direct"\n[packages.archive]\n'
            f'url = "https://example.org/{name}"\nhashes = {{ sha256 = "{digest}" }}\n'
        )

    monkeypatch.setattr(probe.subprocess, "run", resolve)
    monkeypatch.setattr(probe, "urlopen", lambda request, timeout: BytesIO(b"corrupt"))
    page = output / "simple/direct/index.html"
    with pytest.raises(ValueError, match="probe dependency digest mismatch"):
        probe.stage_index(sources, output)
    assert not page.exists()
    monkeypatch.setattr(probe, "urlopen", lambda request, timeout: BytesIO(b"wheel"))
    probe.stage_index(sources, output)
    assert f"../../{name}#sha256={digest}" in page.read_text()
    assert (output / name).read_bytes() == b"wheel"


def test_probe_index_refuses_local_dependency_outside_selected_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_registry import Lockfile

    from scripts.stage_publication_probe_index import stage_index

    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "official-packs.lock").write_text(Lockfile.of(()).record_json())
    outside = tmp_path / "outside %20 dependency.whl"
    outside.write_bytes(b"unselected wheel")
    output = tmp_path / "index"

    def resolve(*args, **kwargs):
        (output / "pylock.toml").write_text(
            f'[[packages]]\nname = "outside"\n[[packages.wheels]]\nurl = "{outside.as_uri()}"\n'
        )

    monkeypatch.setattr("scripts.stage_publication_probe_index.subprocess.run", resolve)
    with pytest.raises(ValueError, match="local probe wheel must be a selected source"):
        stage_index(sources, output)
    assert not (output / outside.name).exists()
