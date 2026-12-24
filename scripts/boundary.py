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
from scripts.retained_snapshot import check_helper, helper, preflight

root = Path.cwd()
out = root / "receipts"
out.mkdir()
inputs = root / ".admission-inputs"
engine = inputs / "engine/release-manifest.json"
variants = json.loads(engine.read_bytes())["dependencies"]
assert len(variants) == 10
origin = provenance()
jobs = {k: v["result"] for k, v in json.loads(os.environ["GATE_RESULTS"]).items()}
assert len(jobs) == 10 and jobs["shadow-native"] == "failure"
assert all(v == "success" for k, v in jobs.items() if k != "shadow-native")
assert not os.getenv("DINKSTER_REGISTRY_TOKEN")
video = "dinkster-video"
mini = "dinkster-minimax"
scan = json.loads(Path("full/disposable-publication.json").read_bytes())
validation = ["dinkster-image", helper, "dinkster-utilities", video, "dinkster-void"]
assert scan["externalNetworkDenied"]
assert json.loads(Path("scoped/stage.json").read_bytes()) == {
    "packs": [p for p in validation if p != "dinkster-pack-helpers"],
    "errors": [],
}
assert not json.loads(Path("scoped/doctor.json").read_bytes())["changes"]
assert "Trim passed" in Path("installed.log").read_text()
first, again = scan["submissions"]
assert len({r["candidateId"] for r in first}) == 37 and not any(r.get("candidateId") for r in again)
assert all(r["state"] == "published" for r in first + again)
selection = {
    p["pack"]: p["version"]
    for p in json.loads((inputs / "sources/official-packs.lock").read_bytes())["packs"]
}
assert all({r["pack"]: r["version"] for r in rows} == selection for rows in (first, again))
registries = {}
for variant in variants:
    retained = json.loads(Path("retained", variant, "catalog.lock").read_bytes())["packs"]
    registry = retained[0]["source"].removeprefix("registry:")
    registries[variant] = registry
    assert registry.startswith("http://127.0.0.1:")
    assert all(p["source"] == "registry:" + registry for p in retained)
    assert {p["pack"]: p["version"] for p in retained} == {
        k: v for k, v in selection.items() if k != helper
    }
items = {}
locks = []
helper_count = 0
bindings = {}
for name in [helper, *sorted(set(selection) - {helper})]:
    index = Path("packs", name, "index.json")
    (item,) = json.loads((Path("scoped/static") / index).read_bytes())["items"]
    items[name] = item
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
        locks.append(stock)
        if name != helper:
            registry = registries[v]
            chosen = json.loads(Path("retained", v, "locks", name + ".pack-lock.json").read_bytes())
            expected = json.loads(data)
            outer = {k: wheel[k] for k in ("filename", "sha256", "size")}
            outer.update(registry=registry, url=registry + "/static/" + wheel["url"])
            expected["packages"].append(dict(name=name, version=item["version"], wheels=[outer]))
            expected["indexes"] = [registry + "/static/" + v + "/simple/"]
            assert chosen == expected, (name, v)
            helper_count += check_helper(chosen, items[helper]["wheels"][0], selection[helper])
        assert json.loads(data) == json.loads(stock.read_bytes())
        bindings[file] = content_digest(stock)
assert len(bindings) == 370 and helper_count == 310
checks = preflight(inputs, items, locks)
print(checks, flush=True)
evidence = {
    "retained": selection,
    "helperBindings": helper_count,
    "preflight": checks,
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
    before = tree(head, "image" if provider else "", True)
    source = tree(head, "image" if provider else "minimax")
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
            exit=1,
        )
        rows = json.loads((native / variant / "results.json").read_bytes())
        (failed_row,) = [r for r in rows if "error" in r]
        culprit = "dinkster-image" if provider else mini
        assert failed_row["error"].startswith("pack " + culprit + " dependency conflict")
        assert "numpy" in failed_row["error"].lower()
        if not provider:
            broken = json.loads(
                (native / variant / mini / "sources/official-packs.lock").read_bytes()
            )
            assert any(p["pack"] == mini and p["version"] == "0.0.40" for p in broken["packs"])
            for path in (native / variant / video / "locks").glob("*.pack-lock.json"):
                assert content_digest(path) == bindings[path.name]
    verified = root / ("verified-" + case)
    if not replay:
        verified.mkdir()
        for name in ["engine", "bases"]:
            (verified / name).symlink_to(inputs / name)
        build(root, verified / "sources", packs=validation)
        if not provider:
            for path in (verified / "sources").glob("*.whl"):
                assert path.read_bytes() == (inputs / "sources" / path.name).read_bytes()
    pending = checks["results"]["replay" if replay else "candidate"]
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
    assert result["failed"] and run.returncode == 1
    assert result["gatesDigest"] == content_digest(path)
    assert [p for group in result["groups"] for p in group["eligible"]] == (
        [] if provider or replay else [video]
    )
    (failed,) = [g for g in result["groups"] if g["errors"]]
    assert failed["releases"] == [[video if provider else mini]]
    assert failed["errors"].keys() == variants.keys()


try:
    for case in [mini, video, "provider"]:
        evaluate(case)
    evaluate(mini, True)
finally:
    git("update-ref", "--no-deref", "HEAD", head)
