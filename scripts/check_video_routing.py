"""Replay Trim Video in a disposable registry, separate from full admission."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from dinkster_registry import Lockfile

from dinkster.registries import NamedRegistry, RegistryPublishError
from scripts.check_disposable_publication import check_publication, verify_active
from scripts.publish_official_packs import publish_official_packs


def route(root: Path, before: str, registry: str, attempt: str) -> None:
    # Relay only public GETs to the actual isolated registry, without any token.
    class Relay(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            assert self.path.startswith("/v1/packs/")
            payload = subprocess.check_output(
                [
                    "docker",
                    "exec",
                    registry,
                    "python",
                    "-c",
                    "import sys,urllib.request,urllib.error\n"
                    'try: r=urllib.request.urlopen("http://127.0.0.1:8000"+sys.argv[1],timeout=10)\n'
                    "except urllib.error.HTTPError as e: r=e\n"
                    'sys.stdout.buffer.write(str(r.status).encode()+b"\\n"+r.read())',
                    self.path,
                ],
                timeout=20,
            )
            status, body = payload.split(b"\n", 1)
            self.send_response(int(status))
            self.end_headers()
            self.wfile.write(body)

    order = os.environ["ORDER"]
    expected = {
        "solo": ["dinkster-video"],
        "minimax-first": ["dinkster-minimax", "dinkster-video"],
        "video-first": ["dinkster-video", "dinkster-minimax"],
    }[order]
    output = root / ("routing-" + attempt)
    with HTTPServer(("127.0.0.1", 0), Relay) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.check_release_candidates",
                    "--before",
                    before,
                    "--inputs",
                    str(root / ".admission-inputs"),
                    "--output",
                    str(output),
                    "--registry",
                    f"http://127.0.0.1:{server.server_port}",
                    "--first",
                    expected[0],
                ],
                timeout=240,
            )
        finally:
            server.shutdown()
            thread.join()
    rows = json.loads((output / "results.json").read_text())
    assert result.returncode == int(order != "solo")
    assert [r["directory"] for r in rows] == expected
    for row in rows:
        if row["directory"] == "dinkster-minimax":
            assert (
                "dinkster-missing-provider" in row["error"] and "no matching pack" in row["error"]
            )
        else:
            assert row["unpublished"] == (["dinkster-video"] if attempt == "submitted" else [])
            staged = root / ".video-inputs" / "sources"
            for wheel in staged.iterdir():
                assert (
                    output / "dinkster-video" / "sources" / wheel.name
                ).read_bytes() == wheel.read_bytes()


def prepare(root: Path, before: str, inputs: Path, verified: Path) -> dict:
    from scripts.prepare_official_publication import prepare_inputs
    from scripts.select_official_packs import publication_plan

    start = time.monotonic()
    plan = publication_plan(root, before, pack="dinkster-video")
    providers = ("dinkster-image", "dinkster-pack-helpers", "dinkster-utilities")
    consumer = ("dinkster-void",)
    assert plan.releases == (("dinkster-video",),)
    assert plan.validation == providers + plan.releases[0] + consumer
    bases = prepare_inputs(root, inputs, list(plan.validation))
    assert len(bases) == 10
    for directory in ("engine", "bases", "sources"):
        for path in (inputs / directory).rglob("*"):
            if path.is_file() and path.name != "official-packs.lock":
                assert path.read_bytes() == (verified / path.relative_to(inputs)).read_bytes(), path
    catalog = Lockfile.from_record_json((inputs / "sources/official-packs.lock").read_text())
    assert {p.pack for p in catalog.packs} == set(plan.validation)
    assert any(p.pack == "dinkster-video" and p.version == "0.0.29" for p in catalog.packs)
    locks = inputs / "locks"
    locks.mkdir()
    for role, names in (
        ("providers", providers),
        ("release", plan.releases[0]),
        ("consumer", consumer),
    ):
        sources = inputs / role / "sources"
        sources.mkdir(parents=True)
        subset = Lockfile.of([p for p in catalog.packs if p.pack in names])
        (sources / "official-packs.lock").write_text(subset.record_json())
        for pack in subset.packs:
            wheel = f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
            shutil.copyfile(inputs / "sources" / wheel, sources / wheel)
            for base in bases:
                name = f"{pack.pack}-{pack.version}-{base['variant']}.pack-lock.json"
                shutil.copyfile(verified / "locks" / name, locks / name)
    return {
        "releases": plan.releases,
        "validation": plan.validation,
        "preparationSeconds": time.monotonic() - start,
    }


def exercise(inputs: Path, output: Path, *, replay: bool) -> list[dict]:
    registry = NamedRegistry("", "http://registry:8000", token_env="DINKSTER_REGISTRY_TOKEN")
    bases = sorted(inputs.glob("bases/*/manifest.json"))

    def submit(role: str, destination: str, *, omit_lock: bool = False) -> list[dict]:
        sources = inputs / role / "sources"
        catalog = Lockfile.from_record_json((sources / "official-packs.lock").read_text())
        locks = [
            path
            for p in catalog.packs
            for path in (inputs / "locks").glob(f"{p.pack}-{p.version}-*.pack-lock.json")
        ]
        rows = publish_official_packs(
            inputs / "engine",
            sources,
            bases,
            locks[1:] if omit_lock else locks,
            output / destination,
            registry=registry,
            activation_timeout=120 if role == destination else 3,
        )
        verify_active(inputs / role, rows, 30)
        for row in rows:
            assert bool(row.get("candidateId")) != replay
            row["role"] = role
        return rows

    if output.name == "seed":
        try:
            submit("release", "missing-lock", omit_lock=True)
        except ValueError as exc:
            assert "dependency lock coverage mismatch" in str(exc)
        else:
            raise AssertionError("accepted incomplete native coverage")
        try:
            submit("release", "missing-provider")
        except RegistryPublishError as exc:
            assert "activation timed out (not retried): no active public version" in str(exc)
            assert not (output / "missing-provider/result.json").exists()
        else:
            raise AssertionError("submitted Video without active providers")
        return submit("providers", "providers")
    providers = submit("providers", "providers") if replay else []
    release = submit("release", "release")
    assert [row["pack"] for row in release] == ["dinkster-video"]
    return providers + release + submit("consumer", "consumer")


if __name__ == "__main__":
    if sys.argv[1] in ("seed", "submitted", "already-active"):
        print(
            json.dumps(
                exercise(
                    Path("/inputs"),
                    Path("/tmp") / sys.argv[1],
                    replay=sys.argv[1] == "already-active",
                )
            )
        )
    else:
        from scripts.stage_publication_probe_index import stage_runtime

        root = Path.cwd()
        inputs = root / ".video-inputs"
        runtime = root / ".video-runtime"
        result = prepare(root, sys.argv[1], inputs, root / ".admission-inputs")
        stage_runtime(
            inputs / "engine",
            inputs / "bases",
            inputs / "locks",
            runtime,
            sources=inputs / "sources",
        )
        result.update(
            check_publication(
                root,
                inputs,
                root / ".probe-index",
                "dinkster-disposable-registry:local",
                "dinkster-disposable-publisher:local",
                runtime=runtime,
                before=sys.argv[1],
            )
        )
        (root / "video-routing.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
