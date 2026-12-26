"""Build an isolated release range from committed files on each native host."""

import os
import subprocess
from pathlib import Path

from scripts.check_native_candidates import native_candidates


def fixture(root: Path) -> tuple[str, str]:
    def git(*args, data=None):
        return subprocess.check_output(["git", *args], input=data, cwd=root)

    before = git("rev-parse", "HEAD").decode().strip()
    lock = git("show", "HEAD:uv.lock")
    for pack, old, new in (("video", "0.0.29", "0.0.30"), ("minimax", "0.0.39", "0.0.40")):
        for filename in ("pyproject.toml", "dinkster-pack.toml"):
            path = f"packages/dinkster-nodes-{pack}/{filename}"
            source = git("show", "HEAD:" + path)
            version = f'version = "{old}"'.encode()
            assert source.count(version) == 1
            modified = source.replace(version, f'version = "{new}"'.encode())
            if pack == "minimax" and filename == "dinkster-pack.toml":
                assert modified.count(b'"numpy>=1.26"') == 1
                modified = modified.replace(b'"numpy>=1.26"', b'"numpy>=1.26,<1"')
            (root / path).write_bytes(modified)
            git("add", path)
        entry = f'name = "dinkster-{pack}"\nversion = "{old}"'.encode()
        assert lock.count(entry) == 1
        lock = lock.replace(entry, entry.replace(old.encode(), new.encode()))
    (root / "uv.lock").write_bytes(lock)
    git("add", "uv.lock")
    headers = git("cat-file", "commit", before).split(b"\n\n")[0]
    identity = b"\n".join(
        line for line in headers.splitlines() if line.startswith((b"author ", b"committer "))
    )
    tree = git("write-tree").strip().decode()
    data = f"tree {tree}\nparent {before}\n".encode() + identity + b"\n\nDisposable fixture\n"
    head = git("hash-object", "-w", "-t", "commit", "--stdin", data=data).strip().decode()
    git("checkout", "--detach", head)
    return before, head


if __name__ == "__main__":
    root = Path.cwd()
    inputs = root / ".admission-inputs"
    variant = os.environ["VARIANT"]
    before, head = fixture(root)
    print(before, head, flush=True)
    rows = native_candidates(
        root,
        before,
        root / "isolated",
        release=inputs / "engine",
        manifest=inputs / "bases" / variant / "manifest.json",
        engine_identity=os.environ["ENGINE_IDENTITY"],
        runtime=(root / "admission-runtime").resolve(),
    )
    print(rows, flush=True)
    mini, video = rows
    assert "pack dinkster-minimax dependency conflict" in str(mini["error"])
    assert video["releases"] == (("dinkster-video",),)
    assert isinstance(video["locks"], list) and len(video["locks"]) == 5
