"""Exercise real native failures on isolated Git trees in a disposable checkout."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dinkster_registry import Lockfile
from dinkster_supervisor.environment_state import content_digest
from dinkster_workers.provision import ProvisionError

from scripts.build_official_packs import build
from scripts.build_release_pack_locks import build_locks


def git(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.check_output(["git", *args], input=data)


def tree(head: str, broken: str, reverse: bool = False) -> str:
    git("read-tree", head)
    if reverse:
        git(
            "apply",
            "--reverse",
            "--cached",
            data=git("diff", "b9d4ef25860eb952a4a8e99820b06a95204d958d^!"),
        )
    if broken:
        name = f"packages/dinkster-nodes-{broken}/dinkster-pack.toml"
        contents = git("show", head + ":" + name)
        assert contents.count(b'numpy>=1.26"') == 1
        if broken == "minimax":
            assert b'version = "0.0.39"' in contents
            contents = contents.replace(b'version = "0.0.39"', b'version = "0.0.40"')
            project = name.replace("dinkster-pack.toml", "pyproject.toml")
            metadata = git("show", head + ":" + project)
            assert metadata.count(b'version = "0.0.39"') == 1
            metadata = metadata.replace(b'version = "0.0.39"', b'version = "0.0.40"')
            blob = git("hash-object", "-w", "--stdin", data=metadata).strip().decode()
            git("update-index", "--cacheinfo", f"100644,{blob},{project}")
            lock = git("show", head + ":uv.lock")
            old = b'name = "dinkster-minimax"\nversion = "0.0.39"'
            assert lock.count(old) == 1
            lock = lock.replace(old, old.replace(b"0.0.39", b"0.0.40"))
            blob = git("hash-object", "-w", "--stdin", data=lock).strip().decode()
            git("update-index", "--cacheinfo", f"100644,{blob},uv.lock")
        blob = (
            git(
                "hash-object",
                "-w",
                "--stdin",
                data=contents.replace(b'numpy>=1.26"', b'numpy>=1.26,<1"'),
            )
            .strip()
            .decode()
        )
        git("update-index", "--cacheinfo", f"100644,{blob},{name}")
    return git("write-tree").strip().decode()


def provenance():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())["pull_request"]
    assert git("rev-parse", "HEAD").decode().strip() == os.environ["GITHUB_SHA"]
    assert git("rev-parse", "HEAD^2").decode().strip() == event["head"]["sha"]
    return dict(
        run=os.environ["GITHUB_RUN_ID"],
        attempt=os.environ["GITHUB_RUN_ATTEMPT"],
        merge=os.environ["GITHUB_SHA"],
        head=event["head"]["sha"],
        base=event["base"]["sha"],
    )


def run() -> None:
    root = Path.cwd()
    inputs = root / ".admission-inputs"
    variant = os.environ["VARIANT"]
    identity = os.environ["ENGINE_IDENTITY"]
    manifest = inputs / "bases" / variant / "manifest.json"
    runtime = root / "admission-runtime"
    evidence = root / "shadow" / variant
    evidence.mkdir(parents=True)
    head = git("rev-parse", "HEAD").decode().strip()
    origin = provenance()
    os.environ["GIT_INDEX_FILE"] = str(root / "private.index")
    before = tree(head, "", True)
    ref = "refs/fixtures/native"
    video = "dinkster-video"
    mini = "dinkster-minimax"
    mixed = tree(head, "minimax")
    git("update-ref", ref, mixed)
    git("symbolic-ref", "HEAD", ref)
    try:
        if variant == "linux-cpu":
            full = Lockfile.from_record_json((inputs / "sources/official-packs.lock").read_text())
            assert len(full.packs) == 37 and mini in {p.pack for p in full.packs}
            build(root, root / "full-sources", packs=[p.pack for p in full.packs])
            try:
                build_locks(
                    root,
                    inputs / "engine",
                    manifest,
                    root / "full-locks",
                    sources=root / "full-sources",
                    engine_identity=identity,
                    runtime=runtime,
                )
            except ProvisionError as exc:
                assert (
                    "pack dinkster-minimax dependency conflict" in str(exc)
                    and "numpy" in str(exc).lower()
                )
                assert not (root / "full-locks").exists()
                (evidence / "full-error.txt").write_text(str(exc), encoding="utf-8")
            else:
                raise AssertionError("full batch accepted broken MiniMax")
        conflicts = []
        for first in (mini, video, "provider"):
            provider = first == "provider"
            if provider:
                before = tree(head, "image", True)
                git("update-ref", ref, tree(head, "image"))
            directory = root / "shadow" / "cases" / first / variant
            directory.parent.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.check_native_candidates",
                    "--before",
                    before,
                    "--release",
                    str(inputs / "engine"),
                    "--base-manifest",
                    str(manifest),
                    "--engine-identity",
                    identity,
                    "--runtime",
                    str(runtime),
                    "--output",
                    str(directory),
                    "--first",
                    mini if first == mini else video,
                ]
            )
            rows = json.loads((directory / "results.json").read_text())
            (evidence / f"{first}.json").write_text(
                json.dumps(
                    dict(
                        origin=origin,
                        before=before,
                        source=git("rev-parse", "HEAD").decode().strip(),
                        variant=variant,
                        engine=identity,
                        digest=content_digest(directory / "results.json"),
                        exit=result.returncode,
                        seconds=time.monotonic() - started,
                    ),
                    indent=2,
                )
            )
            assert result.returncode == 1 and rows[0]["directory"] == (video if provider else first)
            by_name = {row["directory"]: row for row in rows}
            failed = video if provider else mini
            message = by_name[failed]["error"]
            culprit = "dinkster-image" if provider else mini
            assert (
                f"pack {culprit} dependency conflict" in message and "numpy" in message.lower()
            ), message
            assert not (directory / failed / "locks").exists()
            if provider:
                assert len(rows) == 1 and culprit in rows[0]["validation"]
                continue
            conflicts.append(result)
            assert len(rows) == 2 and len(by_name[video]["locks"]) == 5
            for wheel in (directory / video / "sources").glob("*.whl"):
                assert wheel.read_bytes() == (inputs / "sources" / wheel.name).read_bytes()
            for name in by_name[video]["locks"]:
                path = directory / video / "locks" / name
                if first == mini:
                    shutil.copyfile(path, evidence / name)
                else:
                    assert path.read_bytes() == (evidence / name).read_bytes()
        conflicts[0].check_returncode()
    finally:
        git("update-ref", "--no-deref", "HEAD", head)


if __name__ == "__main__":
    run()
