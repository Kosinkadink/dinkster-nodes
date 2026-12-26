"""Evaluate trusted check results and native artifacts offline. Never submit releases."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from dinkster_registry import Lockfile
from dinkster_supervisor.environment_artifacts import validate_manifest
from dinkster_supervisor.environment_state import content_digest
from dinkster_workers.provision import ProvisionError

from scripts.check_native_candidates import native_evidence
from scripts.publish_official_packs import publish_official_packs
from scripts.select_official_packs import PublicationPlan, UnmetRequirement, candidate_groups


def _read(path: Path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"duplicate field in {path.name}")
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def _group_checks(plan: PublicationPlan, evidence: dict) -> dict:
    gates = ("providers", "preflight", "scanner", "installed")
    if set(evidence) != {"validation", "unpublished", *gates}:
        raise ValueError("incomplete or unexpected group checks")
    pending = evidence["unpublished"]
    ordered = [name for group in plan.releases for name in group]
    if (
        evidence["validation"] != list(plan.validation)
        or not isinstance(pending, list)
        or pending != [name for name in ordered if name in pending]
    ):
        raise ValueError("invalid preflight selection")
    if any(evidence[gate] not in ("pass", "fail") for gate in gates):
        raise ValueError("invalid group check result")
    errors = {gate: "failed" for gate in gates if evidence[gate] == "fail"}
    return {"eligible": [] if errors else pending, "errors": errors}


def check_receipts(root: Path, before: str, inputs: Path, native: Path, gates: Path) -> dict:
    """An explicit group failure is local. Missing or contradictory provenance is global."""
    checks = _read(gates)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if checks["head"] != head or checks["before"] != before:
        raise ValueError("gate results belong to a different source range")
    if checks["shared"] != {"sources": "pass", "contracts": "pass", "tests": "pass"}:
        raise ValueError("shared gates did not all pass")
    release = inputs / "engine"
    engine: dict = validate_manifest(
        (release / "release-manifest.json").read_bytes(), checks["engineRelease"], None
    )
    variants = engine["dependencies"]
    if not variants or set(variants) != {p.name for p in native.iterdir()}:
        raise ValueError("native variants differ from the verified engine")
    manifests = [inputs / "bases" / name / "manifest.json" for name in variants]
    digests = {v: content_digest(native / v / "results.json") for v in variants}
    if checks["native"] != digests:
        raise ValueError("native results differ from the gate evidence")
    verified = Lockfile.from_record_json((inputs / "sources/official-packs.lock").read_text())
    expected = {p.pack: p for p in verified.packs}
    catalog = candidate_groups(root, before)
    batches = (
        {"shared": catalog.releases} if catalog.shared else {g[0]: (g,) for g in catalog.releases}
    )
    reports = {}
    for variant in variants:
        rows = _read(native / variant / "results.json")
        indexed = {row["directory"]: row for row in rows}
        if len(rows) != len(indexed) or indexed.keys() != batches.keys():
            raise ValueError(f"{variant}: missing, unexpected or duplicate candidate group")
        reports[variant] = indexed

    receipts = []
    completed = set()
    for key, batch in batches.items():
        releases = [list(group) for group in batch]
        rows = {v: report[key] for v, report in reports.items()}
        if any(row["releases"] != releases for row in rows.values()):
            raise ValueError(f"{key}: inconsistent release group")
        errors = {v: r["error"] for v, r in rows.items() if "error" in r}
        for variant, error in errors.items():
            if (
                not isinstance(error, str)
                or not error.strip()
                or set(rows[variant]) - {"directory", "releases", "validation", "error"}
            ):
                raise ValueError(f"{key}: invalid native failure")
        receipt = {"releases": releases, "eligible": [], "errors": errors}
        receipts.append(receipt)
        try:
            plan = catalog.plan(None if catalog.shared else key, engine=engine)
        except UnmetRequirement as exc:
            if all(
                row.get("error") == str(exc) and "validation" not in row for row in rows.values()
            ):
                receipt["unmetRequirement"] = str(exc)
                continue
            raise
        if any(row.get("validation") != list(plan.validation) for row in rows.values()):
            raise ValueError(f"{key}: inconsistent validation scope")
        receipt["validation"] = list(plan.validation)
        locks = []
        catalogs = set()
        for variant, row in rows.items():
            if variant in errors:
                continue
            directory = native / variant / key
            sources = directory / "sources"
            metadata = _read(directory / "locks/engine.json")
            if metadata != {
                "packSourceCommit": head,
                "engineRelease": checks["engineRelease"],
                "engineVersion": engine["version"],
                "engineCommit": engine["commit"],
                "variant": variant,
                "baseId": variants[variant]["base"],
            }:
                raise ValueError(f"{key}: inconsistent native build identity for {variant}")
            source_lock = sources / "official-packs.lock"
            digest = content_digest(source_lock)
            catalogs.add(digest)
            packs = Lockfile.from_record_json(source_lock.read_text()).packs
            if sorted(p.pack for p in packs) != list(plan.validation) or len(catalogs) != 1:
                raise ValueError(f"{key}: inconsistent native source selection")
            for pack in packs:
                wheel = f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
                if (
                    pack.version != catalog.versions[pack.pack]
                    or pack != expected[pack.pack]
                    or pack.source != f"git:Kosinkadink/dinkster-nodes@{head}"
                    or (sources / wheel).read_bytes() != (inputs / "sources" / wheel).read_bytes()
                ):
                    raise ValueError(
                        f"{key}: native wheel differs from verified source: {pack.pack}"
                    )
            files = tuple((directory / "locks").glob("*.pack-lock.json"))
            if row != {
                "directory": key,
                "releases": releases,
                "validation": list(plan.validation),
                **native_evidence(variant, source_lock, files),
            }:
                raise ValueError(f"{key}: native receipt mismatch for {variant}")
            locks.extend(files)
        if errors:
            continue
        # Reuse the publisher's complete archive/base/binding checks without an endpoint.
        with tempfile.TemporaryDirectory() as work:
            publish_official_packs(
                release,
                native / next(iter(variants)) / key / "sources",
                manifests,
                locks,
                Path(work) / "maps",
            )
        completed.add(key)
        receipt.update(_group_checks(plan, checks["groups"][key]))
        receipt["catalogDigest"] = catalogs.pop()
    if checks["groups"].keys() != completed:
        raise ValueError("gate results do not match completed groups")
    return {
        "head": head,
        "before": before,
        "engineRelease": checks["engineRelease"],
        "gatesDigest": content_digest(gates),
        "native": digests,
        "groups": receipts,
        "failed": any(r["errors"] for r in receipts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--gates", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = check_receipts(
            Path(__file__).resolve().parents[1], args.before, args.inputs, args.native, args.gates
        )
    except (
        ValueError,
        ProvisionError,
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        subprocess.CalledProcessError,
    ) as exc:
        result = {"failed": True, "groups": [], "error": str(exc)}
    print(json.dumps(result, indent=2))
    raise SystemExit(int(result["failed"]))
