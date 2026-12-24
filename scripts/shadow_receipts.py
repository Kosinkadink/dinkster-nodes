"""Compare same-run scanner, native and installed evidence before evaluating eligibility."""

import json
import os
import subprocess
import sys
from pathlib import Path

from blake3 import blake3
from dinkster_supervisor.environment_state import content_digest

from scripts.build_official_packs import build
from scripts.rehearse_native import git, provenance, tree

root = Path.cwd()
out = root / "receipts"
out.mkdir()
inputs = root / ".admission-inputs"
engine = inputs / "engine/release-manifest.json"
variants = json.loads(engine.read_bytes())["dependencies"]
assert len(variants) == 10
origin = provenance()
jobs = {k: v["result"] for k, v in json.loads(os.environ["GATE_RESULTS"]).items()}
assert len(jobs) == 10 and set(jobs.values()) == {"success"}
video = "dinkster-video"
mini = "dinkster-minimax"
scan = json.loads(Path("video-routing.json").read_bytes())
validation = scan["validation"]
assert scan["externalNetworkDenied"] and scan["releases"] == [[video]]
assert json.loads(Path("scoped/stage.json").read_bytes()) == {
    "packs": [p for p in validation if p != "dinkster-pack-helpers"],
    "errors": [],
}
assert not json.loads(Path("scoped/doctor.json").read_bytes())["changes"]
assert "Trim passed" in Path("installed.log").read_text()
first, again = scan["submissions"]
assert len({r["candidateId"] for r in first}) == 5 and not any(r.get("candidateId") for r in again)
assert all(r["state"] == "published" for r in first + again)
assert all(sorted(r["pack"] for r in rows) == validation for rows in (first, again))
bindings = {}
for name in validation:
    index = Path("packs", name, "index.json")
    assert (Path("scoped/static") / index).read_bytes() == (
        Path("stock/static") / index
    ).read_bytes()
    (item,) = json.loads((Path("scoped/static") / index).read_bytes())["items"]
    (wheel,) = item["wheels"]
    archive = inputs / "sources" / f"{name.replace('-', '_')}-{item['version']}-py3-none-any.whl"
    assert archive.read_bytes() == (Path("scoped/static") / wheel["url"]).read_bytes()
    assert wheel["digest"] == "blake3:" + blake3(archive.read_bytes()).hexdigest()
    assert item["installLocks"].keys() == variants.keys()
    for v in variants:
        binding = item["installLocks"][v]
        assert (
            binding["baseId"] == variants[v]["base"]
            and binding["artifactDigest"] == wheel["digest"]
        )
        data = (Path("scoped/static") / binding["url"]).read_bytes()
        assert binding["digest"] == "blake3:" + blake3(data).hexdigest()
        file = f"{name}-{item['version']}-{v}.pack-lock.json"
        stock = Path("stock-locks", f"native-pack-locks-{v}", file)
        assert stock.read_bytes() == (inputs / "locks" / file).read_bytes()
        assert json.loads(data) == json.loads(stock.read_bytes())
        bindings[file] = content_digest(stock)
assert len(bindings) == 50
evidence = {
    "origin": origin,
    "jobs": jobs,
    "bindings": bindings,
    "files": {
        p: content_digest(Path(p))
        for p in [
            "installed-selection.json",
            "installed.log",
            "scoped/doctor.json",
            "scoped/stage.json",
            "video-routing.json",
            "full/disposable-publication.json",
            ".admission-inputs/sources/official-packs.lock",
        ]
    },
}
(out / "evidence.json").write_text(json.dumps(evidence, indent=2))
os.environ["GIT_INDEX_FILE"] = str(root / "receipt.index")
ref = "refs/fixtures/receipts"
head = origin["merge"]


def evaluate(case, replay=False):
    provider = case == "provider"
    failure = case != "solo"
    before = tree(head, "image" if provider else "", True)
    source = tree(head, "image" if provider else "minimax") if failure else head
    git("update-ref", ref, source)
    git("symbolic-ref", "HEAD", ref)
    native = root / "shadow/cases" / case
    reports = {}
    for variant in variants:
        stamp = json.loads(Path("shadow", variant, case + ".json").read_bytes())
        stamp.pop("seconds")
        reports[variant] = content_digest(native / variant / "results.json")
        assert stamp == dict(
            origin=origin,
            before=before,
            source=source,
            variant=variant,
            engine=content_digest(engine),
            digest=reports[variant],
            exit=int(failure),
        )
        if not provider:
            for path in (native / variant / video / "locks").glob("*.pack-lock.json"):
                assert content_digest(path) == bindings[path.name]
    verified = inputs
    if failure:
        verified = root / ("verified-" + case)
        verified.mkdir()
        for name in ["engine", "bases"]:
            (verified / name).symlink_to(inputs / name)
        build(root, verified / "sources", packs=validation)
        if not provider:
            for path in (verified / "sources").glob("*.whl"):
                assert path.read_bytes() == (inputs / "sources" / path.name).read_bytes()
    states = next(r["preflight"] for r in (again if replay else first) if r["pack"] == video)
    assert all(states[p] == "active" for p in validation[:3])
    pending = [video] if states[video] == "absent" else []
    gates = dict(
        head=source,
        before=before,
        engineRelease=content_digest(engine),
        native=reports,
        evidence=content_digest(out / "evidence.json"),
        shared=dict(sources="pass", contracts="pass", tests="pass"),
        groups={}
        if provider
        else {
            video: dict(
                validation=validation,
                unpublished=pending,
                providers="pass",
                scanner="pass",
                installed="pass",
                preflight="pass",
            )
        },
    )
    label = "replay" if replay else case
    path = out / (label + ".gates.json")
    path.write_text(json.dumps(gates, indent=2))
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.check_candidate_receipts",
            "--before",
            before,
            "--inputs",
            verified,
            "--native",
            native,
            "--gates",
            path,
        ],
        stdout=subprocess.PIPE,
    )
    (out / (label + ".json")).write_bytes(run.stdout)
    result = json.loads(run.stdout)
    print(label, run.returncode, result, flush=True)
    assert result["failed"] == failure and run.returncode == int(failure)
    assert result["gatesDigest"] == content_digest(path)
    assert [p for group in result["groups"] for p in group["eligible"]] == (
        [] if provider or replay else [video]
    )
    if failure:
        (failed,) = [g for g in result["groups"] if g["errors"]]
        assert (
            failed["releases"] == [[video if provider else mini]]
            and failed["errors"].keys() == variants.keys()
        )


try:
    for case in ["solo", mini, video, "provider"]:
        evaluate(case)
    evaluate("solo", True)
finally:
    git("update-ref", "--no-deref", "HEAD", head)
