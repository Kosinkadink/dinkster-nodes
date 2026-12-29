"""Run the dormant publisher against an isolated Git range and a loopback registry."""

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from dinkster_registry import Lockfile, artifact_digest
from dinkster_supervisor.environment_state import content_digest

from dinkster.registries import NamedRegistry, RegistryPublishError
from scripts import protected_publication as publisher
from scripts.check_native_candidates import native_evidence
from scripts.check_publication_controls import CONSUMER, HELPER, prepare_fixture
from scripts.prepare_stable_selection import prepare_selection
from scripts.stable_jobs import review
from tests.registry_fixtures import _serve_artifacts
from tests.test_library_publication import _engine_and_base

OTHER = "dinkster-other"


def _range(root: Path, inputs: Path, independent: bool, missing: bool) -> tuple[str, str]:
    def git(*args: str, data: bytes | None = None) -> str:
        return subprocess.check_output(["git", *args], cwd=root, input=data).decode().strip()

    # CI checkouts are shallow. Reuse their identity headers in two private fixture objects.
    headers = subprocess.check_output(["git", "cat-file", "commit", "HEAD"]).split(b"\n\n")[0]
    identity = b"\n".join(
        line for line in headers.splitlines() if line.startswith((b"author ", b"committer "))
    )
    root.mkdir()
    git("init", "-q")
    target = content_digest(inputs / "engine/release-manifest.json")
    (root / "pyproject.toml").write_text(
        f'[tool.dinkster.published]\nengine-release = "{target}"\n'
    )
    library = root / "packages/helpers"
    shutil.copytree(inputs / "library", library)
    with (library / "pyproject.toml").open("a") as stream:
        stream.write('\n[tool.dinkster]\nofficial-library = true\nengine = ">=0.0.2,<0.1"\n')
    consumer = root / "packages/dinkster-nodes-consumer"
    shutil.copytree(inputs / "pack", consumer)
    (consumer / "pyproject.toml").write_text(f'[project]\nname = "{CONSUMER}"\nversion = "0.0.1"\n')
    sibling = root / "packages/dinkster-nodes-other"
    if independent:
        sibling.mkdir()
        for filename in ("dinkster-pack.toml", "pyproject.toml"):
            (sibling / filename).write_text(
                (consumer / filename).read_text().replace(CONSUMER, OTHER)
            )
        if missing:
            with (sibling / "dinkster-pack.toml").open("a") as stream:
                stream.write('\n[pack.dependencies]\nmissing = ">=1"\n')
    git("add", ".")
    head_tree = git("write-tree")
    for directory in (sibling if independent else library, consumer):
        (directory / "old.py").touch()
    git("add", ".")
    before = git(
        "hash-object",
        "-w",
        "-t",
        "commit",
        "--stdin",
        data=f"tree {git('write-tree')}\n".encode() + identity + b"\n\nbase\n",
    )
    head = git(
        "hash-object",
        "-w",
        "-t",
        "commit",
        "--stdin",
        data=f"tree {head_tree}\nparent {before}\n".encode() + identity + b"\n\nhead\n",
    )
    git("update-ref", "HEAD", head)
    return before, head


def _bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, independent: bool, missing: bool):
    monkeypatch.setenv("UV_NO_INDEX", "1")
    engine, bases = _engine_and_base(tmp_path)
    root, bundle, journal = (tmp_path / p for p in ("repo", "bundle", "journal"))
    journal.mkdir()
    inputs = bundle / "inputs"
    prepare_fixture(bases, inputs, engine=engine)
    before, head = _range(root, inputs, independent, missing)
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            dict(
                repository=dict(full_name=publisher.REPOSITORY),
                ref=publisher.MAIN,
                before=before,
                after=head,
                created=False,
                forced=False,
                deleted=False,
            )
        )
    )
    for key, value in dict(
        EVENT_NAME="push",
        EVENT_PATH=str(event),
        REF=publisher.MAIN,
        REF_PROTECTED="true",
        SHA=head,
        WORKFLOW_SHA=head,
        RUN_ID="817",
        RUN_ATTEMPT="1",
        REPOSITORY=publisher.REPOSITORY,
        WORKFLOW_REF=f"{publisher.REPOSITORY}/.github/workflows/ci.yml@{publisher.MAIN}",
    ).items():
        monkeypatch.setenv("GITHUB_" + key, value)
    catalog = inputs / "sources/official-packs.lock"
    packs = Lockfile.from_record_json(catalog.read_text()).packs
    catalog.write_text(
        Lockfile.of(
            [replace(p, source=f"git:{publisher.REPOSITORY}@{head}") for p in packs]
        ).record_json()
    )
    variant = "linux-cpu"
    group = bundle / "native" / variant / (CONSUMER if independent else "shared")
    for name in ("sources", "locks"):
        shutil.copytree(inputs / name, group / name)
        shutil.copytree(inputs / name, bundle / "selected" / name)
    identity = content_digest(engine / "release-manifest.json")
    base = json.loads((bases / variant / "manifest.json").read_bytes())["id"]
    (group / "locks/engine.json").write_text(
        json.dumps(
            dict(
                packSourceCommit=head,
                engineRelease=identity,
                engineVersion="0.0.4.dev123",
                engineCommit="c" * 40,
                variant=variant,
                baseId=base,
            )
        )
    )
    order = [HELPER, CONSUMER]
    pending = [CONSUMER] if independent else order
    row = dict(
        directory=group.name,
        releases=[pending],
        validation=sorted(order),
        **native_evidence(variant, catalog, tuple((group / "locks").glob("*.pack-lock.json"))),
    )
    report = group.parent / "results.json"
    rows: list[dict] = [row]
    if independent:
        rows.append(
            dict(
                directory=OTHER,
                releases=[[OTHER]],
                validation=sorted([HELPER, OTHER]),
                error=(
                    f"pack {OTHER} dependency conflict: error: "
                    "No solution found when resolving dependencies\n"
                    "  cause: you require numpy<1 and numpy>=1.26, which are incompatible"
                ),
            )
        )
    if missing:
        rows[1] = dict(
            directory=OTHER,
            releases=[[OTHER]],
            error=f"{OTHER} requires missing>=1; found no matching pack",
        )
    report.write_text(json.dumps(rows))
    checks = dict(
        validation=sorted(order),
        unpublished=pending,
    )
    gates = dict(
        head=head,
        before=before,
        engineRelease=identity,
        native={variant: content_digest(report)},
        groups={group.name: checks},
    )
    (bundle / "plan.json").write_text(json.dumps(gates))
    previous = (
        {HELPER: "0.0.1", CONSUMER: None, OTHER: None} if independent else dict.fromkeys(order)
    )
    (bundle / "previous.json").write_text(json.dumps(previous))
    for job in ("disposable-registry-image", "disposable-probe-inputs"):
        (bundle / job).mkdir()
        (bundle / job / "stage").write_text(job)
    return root, bundle, journal, report, gates, rows


def _needs(bundle: Path, independent: bool) -> dict:
    needs = {}

    def emit(job, *paths, packs=(), conflict=False):
        proof = publisher.job_proof(
            job,
            *(publisher.qualification_digest(bundle / path) for path in paths),
            packs=packs,
            conflict=conflict,
        )
        needs[job] = dict(result="failure" if conflict else "success", outputs=proof)

    emit("checks")
    for suite in ("root", "packages"):
        for shard in (1, 2):
            emit(f"tests/{suite}/{shard}")
    for platform in ("macos", "windows"):
        emit(f"native-publication-contracts/{platform}-latest")
    emit("published-inputs", "inputs")
    for job in ("disposable-registry-image", "disposable-probe-inputs"):
        emit(job, "inputs", job)
    emit("native-pack-locks/linux-cpu", "inputs", "native/linux-cpu", conflict=independent)
    emit("admission-prepare", "")
    emit("admission/1", "", packs=(CONSUMER,))
    emit("disposable-publication", "")
    return needs


def _registry(inputs: Path):
    variant = "linux-cpu"
    base = json.loads((inputs / "bases" / variant / "manifest.json").read_bytes())["id"]
    files = {}
    submissions = []
    active = []
    files["/static/packs/index.json"] = lambda: json.dumps(
        dict(schemaVersion=2, items=active)
    ).encode()

    def activate(name: str) -> None:
        path = f"/v1/packs/{name}/versions/0.0.1"
        archive = inputs / "sources" / f"{name.replace('-', '_')}-0.0.1-py3-none-any.whl"
        data = archive.read_bytes()
        digest = artifact_digest(data)
        sha = hashlib.sha256(data).hexdigest()
        wheel_url = f"wheels/{sha}/{archive.name}"
        files["/static/" + wheel_url] = data
        lock = json.loads(
            (inputs / "locks" / f"{name}-0.0.1-{variant}.pack-lock.json").read_bytes()
        )
        body = json.dumps(lock, sort_keys=True, separators=(",", ":")).encode()
        binding = dict(
            baseId=base, artifactDigest=digest, digest=artifact_digest(body), size=len(body)
        )
        url = path + "/locks/" + variant
        files[url + "?baseId=" + base.replace(":", "%3A")] = body
        files[path] = json.dumps(
            dict(
                state="active",
                packName=name,
                version="0.0.1",
                publishedBy=dict(principalId="dinkster"),
                artifact=dict(digest=digest, size=len(data)),
                installLocks={variant: dict(binding, url=url)},
            )
        ).encode()
        static_url = f"locks/blake3/{artifact_digest(body)[7:]}.json"
        files["/static/" + static_url] = body
        item = dict(
            name=name,
            publisher="dinkster",
            version="0.0.1",
            library=name == HELPER,
            wheels=[
                dict(
                    filename=archive.name,
                    size=len(data),
                    sha256=sha,
                    digest=digest,
                    url=wheel_url,
                    tags=["py3-none-any"],
                )
            ],
            installLocks={variant: dict(binding, url=static_url)},
        )
        index = f"packs/{name}/index.json"
        files["/static/" + index] = json.dumps(
            dict(schemaVersion=2, name=name, items=[item])
        ).encode()
        active.append(
            dict(
                name=name,
                publisher="dinkster",
                library=name == HELPER,
                latestVersion="0.0.1",
                url=index,
            )
        )

    def submit(name: str) -> bytes:
        submissions.append(name)
        if name == HELPER:
            return b"{}"  # The response was lost after the registry received the request.
        activate(name)
        return b'{"status":"queued","candidateId":"second"}'

    for name in (HELPER, CONSUMER):
        files[f"/v1/publish/{name}/versions/0.0.1"] = lambda name=name: submit(name)
    return files, submissions, activate


def test_staged_and_retained_library_use_target_wheel_and_lock(tmp_path: Path) -> None:
    from dinkster_registry import LockedPack
    from dinkster_workers.pack_lock import PackLock

    from scripts.prepare_stable_selection import retain
    from scripts.publish_official_packs import publish_official_packs
    from tests.registry_fixtures import _wheel

    engine, bases = _engine_and_base(tmp_path)
    target = json.loads((engine / "release-manifest.json").read_bytes())
    sources = tmp_path / "sources"
    sources.mkdir()
    locks = tmp_path / "locks"
    locks.mkdir()
    lock = locks / f"{HELPER}-0.0.1-linux-cpu.pack-lock.json"
    for label, floor, api in (
        ("engine", ">=0.0.4", ">=0.0.4"),
        ("api", ">=0.0.3", ">=0.0.5"),
        ("compatible", ">=0.0.3", "==0.0.4"),
    ):
        requires = (f"dinkster-api{api}",)
        wheel = _wheel(sources, HELPER, "0.0.1", "helpers", "", requires=requires)
        digest = artifact_digest((sources / wheel.filename).read_bytes())
        entry = LockedPack(HELPER, "0.0.1", digest, "dinkster", ())
        (sources / "official-packs.lock").write_text(Lockfile.of([entry]).record_json())
        PackLock(HELPER, "linux-cpu", ">=3.12", requires, (), (), engine=floor).write(lock)
        files, submissions, activate = _registry(tmp_path)
        activate(HELPER)
        server = _serve_artifacts(files, [])
        registry = NamedRegistry("local", f"http://127.0.0.1:{server.server_port}")
        selected = tmp_path / label
        (selected / "sources").mkdir(parents=True)
        (selected / "locks").mkdir()
        try:
            args = engine, sources, list(bases.glob("*/manifest.json")), [lock], selected / "maps"
            if label == "compatible":
                assert publish_official_packs(*args)
                assert (
                    retain(registry, selected, {HELPER: "0.0.1"}, target)[0].artifact_digest
                    == digest
                )
            else:
                reason = "declares engine" if label == "engine" else "requires dinkster-api"
                with pytest.raises(ValueError, match=reason):
                    publish_official_packs(*args)
                with pytest.raises(ValueError, match=reason):
                    retain(registry, selected, {HELPER: "0.0.1"}, target)
            assert not submissions
        finally:
            server.shutdown()


def test_retained_consumer_keeps_its_active_library_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.registry_fixtures import _wheel

    _, bases = _engine_and_base(tmp_path)
    inputs = tmp_path / "inputs"
    prepare_fixture(bases, inputs)
    sources = inputs / "sources"
    files, submissions, activate = _registry(inputs)
    server = _serve_artifacts(files, [])
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(publisher, "REGISTRY", endpoint)
        activate(HELPER)
        path = f"/v1/packs/{HELPER}/versions/0.0.1"
        active = json.loads(files[path]) | {"manifest": {"kind": "library"}}
        files[path] = json.dumps(active).encode()
        pin = next((inputs / "locks").glob(f"{CONSUMER}-*.json"))
        lock = json.loads(pin.read_bytes())
        wheel = lock["packages"][0]["wheels"][0]
        url = f"/static/wheels/{wheel['sha256']}/{wheel['filename']}"
        wheel["url"] = endpoint + url
        lock["requirements"] = [f"{HELPER}>=0.0.1"]
        pin.write_text(json.dumps(lock))
        activate(CONSUMER)
        _wheel(sources, HELPER, "0.0.2", "helpers", "VALUE = 42")
        rows = []
        for name, version in ((HELPER, "0.0.2"), (CONSUMER, "0.0.1")):
            archive = sources / f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
            bindings = tmp_path / f"{name}.json"
            body = json.loads(next((inputs / "locks").glob(f"{name}-*.json")).read_bytes())
            base = json.loads((bases / "linux-cpu/manifest.json").read_bytes())["id"]
            bindings.write_text(json.dumps({"linux-cpu": dict(baseId=base, lock=body)}))
            rows.append(
                dict(
                    pack=name,
                    version=version,
                    locks=str(bindings),
                    state="absent" if name == HELPER else "active",
                    artifactDigest=artifact_digest(archive.read_bytes()),
                )
            )
        previous = dict.fromkeys((HELPER, CONSUMER), "0.0.1")
        assert publisher._readback(rows, sources, previous, [HELPER]) == [HELPER]
        owner = "u_01a192bb-a823-7cc0-9a96-4d49ecfd7d5a"
        files[path] = json.dumps(active | {"publishedBy": {"principalId": owner}}).encode()
        assert publisher._readback(rows, sources, previous, [HELPER]) == [HELPER]
        files[path] = json.dumps(active | {"publishedBy": {"principalId": "unrelated"}}).encode()
        with pytest.raises(RegistryPublishError, match="published by"):
            publisher._readback(rows, sources, previous, [HELPER])
        files[path] = json.dumps(active).encode()
        with pytest.raises(ValueError, match="helper binding"):
            publisher._readback(rows, sources, previous, [HELPER, CONSUMER])
        files[path] = json.dumps(active | {"state": "yanked"}).encode()
        with pytest.raises(RegistryPublishError, match="active archive"):
            publisher._readback(rows, sources, previous, [HELPER])
        files[path] = json.dumps(active).encode()
        files[url] = b"changed"
        with pytest.raises(RegistryPublishError, match="library"):
            publisher._readback(rows, sources, previous, [HELPER])
        assert not submissions
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("independent", "missing"),
    [(False, False), (True, False), (True, True)],
    ids=["coupled-recovery", "independent-conflict", "missing-provider"],
)
def test_protected_main_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, independent: bool, missing: bool
) -> None:
    root, bundle, journal, report, gates, rows = _bundle(
        tmp_path, monkeypatch, independent, missing
    )
    needs = _needs(bundle, independent)
    files, submissions, activate = _registry(bundle / "inputs")
    requests = []
    order = [HELPER, CONSUMER]
    server = _serve_artifacts(files, requests)
    registry = NamedRegistry("local", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(publisher, "REGISTRY", registry.endpoint)
    (journal / "registry").write_text(registry.endpoint)

    if os.name == "nt":
        # Only the loopback journal lacks POSIX directory fsync. Keep real file fsync and rename.
        def check_guarded_directory(directory: Path) -> None:
            assert directory.samefile(journal) and (directory / "publishing").is_dir()

        monkeypatch.setattr(publisher, "_sync_directory", check_guarded_directory)

    def run():
        return publisher.publish_main(root, bundle, needs, registry, journal)

    try:
        if independent:
            valid = report.read_bytes()
            for error in ("network unavailable", rows[1]["error"].replace(OTHER, HELPER)):
                report.write_text(json.dumps([rows[0], rows[1] | {"error": error}]))
                changed = gates | {"native": {"linux-cpu": content_digest(report)}}
                (bundle / "plan.json").write_text(json.dumps(changed))
                needs = _needs(bundle, independent)
                with pytest.raises(
                    ValueError, match="requires missing" if missing else "unknown native failure"
                ):
                    run()
            assert not requests
            report.write_bytes(valid)
            (bundle / "plan.json").write_text(json.dumps(gates))
            needs = _needs(bundle, independent)
            with pytest.raises(RegistryPublishError, match="required provider is not active"):
                run()
            activate(HELPER)
            (bundle / "selected").rename(tmp_path / "fresh")
            plan = prepare_selection(root, str(gates["before"]), bundle)
            assert plan["groups"] == gates["groups"]
            retained = next((bundle / "selected/locks").glob(f"{HELPER}-*.json"))
            assert retained.read_bytes() == next(
                value for path, value in files.items() if path.startswith("/static/locks/")
            )
            needs = _needs(bundle, independent)
            proposal = publisher.publish_main(root, bundle, needs, None, journal)["proposal"]
            assert proposal.startswith(f"{CONSUMER}@0.0.1#sha256:")
            jobs = {}
            for name, evidence in needs.items():
                prefix = (
                    "stable-"
                    if name
                    in {"admission-prepare", "disposable-publication", "disposable-probe-inputs"}
                    else ""
                )
                jobs[prefix + name.replace("/", "-")] = dict(
                    result=evidence["result"], outputs={"proof": json.dumps(evidence["outputs"])}
                )
            jobs["admission-2"] = dict(result="skipped", outputs={})
            for empty in ("", "   "):
                with pytest.raises(ValueError, match="missing reviewed allowance"):
                    review(root, bundle, jobs, empty)
            with pytest.raises(RegistryPublishError, match="exact reviewed"):
                review(root, bundle, jobs, proposal + "0")
            with monkeypatch.context() as patch, pytest.raises(ValueError, match="missing"):
                patch.setitem(jobs, "admission-1", jobs["admission-2"])
                review(root, bundle, jobs, proposal)
            with monkeypatch.context() as patch, pytest.raises(ValueError, match="different run"):
                patch.setenv("GITHUB_RUN_ATTEMPT", "2")
                review(root, bundle, jobs, proposal)
            checked = review(root, bundle, jobs, proposal)
            assert checked["remaining"] == [CONSUMER] and not checked["submitted"]
            with pytest.raises(RegistryPublishError, match="exact reviewed"):
                publisher.publish_main(
                    root, bundle, needs, registry, journal, allowance=proposal + "0"
                )
            assert not submissions
            result = publisher.publish_main(
                root, bundle, needs, registry, journal, allowance=proposal
            )
            assert result["failed"] and result["submitted"] == submissions == [CONSUMER]
            assert not run()["submitted"]
            return
        for key, value in (
            ("EVENT_NAME", "workflow_dispatch"),
            ("REF", "refs/tags/test"),
            ("REF_PROTECTED", "false"),
            ("WORKFLOW_SHA", "f" * 40),
            ("RUN_ID", "818"),
            ("RUN_ATTEMPT", "2"),
        ):
            with monkeypatch.context() as patch, pytest.raises(ValueError):
                patch.setenv("GITHUB_" + key, value)
                run()
        for job in tuple(needs):
            with monkeypatch.context() as patch, pytest.raises(ValueError, match="missing"):
                patch.delitem(needs, job)
                run()
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="contradicts"):
            patch.setitem(needs["tests/root/1"], "result", "cancelled")
            run()
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="contradicts"):
            patch.setitem(needs["native-pack-locks/linux-cpu"], "result", "failure")
            run()
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="different run"):
            patch.setitem(needs, "tests/root/1", needs["tests/root/2"])
            run()
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="different run"):
            patch.setitem(
                needs["admission/1"],
                "outputs",
                publisher.job_proof(
                    "admission/1", publisher.qualification_digest(bundle), packs=(OTHER,)
                ),
            )
            run()
        original = report.read_bytes()
        report.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="different run"):
            run()
        report.write_bytes(original)
        with publisher.publication_writer(journal), pytest.raises(FileExistsError):
            run()
        assert not requests
        with pytest.raises(RegistryPublishError, match="malformed receipt"):
            run()
        with pytest.raises(RegistryPublishError, match="unconfirmed"):
            run()
        with (
            pytest.raises(RegistryPublishError, match="unconfirmed"),
            publisher.publication_writer(journal),
        ):
            pytest.fail("a different writer entered during recovery")
        activate(HELPER)
        static = next(k for k in files if k.startswith("/static/locks/"))
        with (
            monkeypatch.context() as patch,
            pytest.raises(RegistryPublishError, match="static lock differs"),
        ):
            patch.setitem(files, static, b"stale")
            run()
        assert submissions == [HELPER]
        intent = journal / "unconfirmed.json"
        before = intent.read_bytes()
        preview = publisher.publish_main(root, bundle, needs, None, journal)
        assert preview["active"] == [HELPER] and preview["remaining"] == [CONSUMER]
        assert (
            not preview["submitted"] and intent.read_bytes() == before and submissions == [HELPER]
        )
        resumed = run()
        assert not resumed["failed"] and resumed["submitted"] == [CONSUMER]
        assert resumed["active"] == order
        assert (journal / f"{HELPER}-0.0.1.active.json").exists()
        assert not (journal / "unconfirmed.json").exists()
        assert not run()["submitted"]
        confirmed = journal / f"{CONSUMER}-0.0.1.active.json"
        confirmed.write_text(json.dumps(json.loads(confirmed.read_bytes()) | {"bindings": "drift"}))
        with pytest.raises(RegistryPublishError, match="confirmed release changed"):
            run()
        assert submissions == order and not any(auth for _, auth in requests)
    finally:
        server.shutdown()
        server.server_close()
