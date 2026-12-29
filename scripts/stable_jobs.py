"""Direct GitHub job outputs for credential-free Stable publication review."""

import json
import os
from pathlib import Path

from dinkster_supervisor.environment_state import content_digest

from scripts.check_candidate_receipts import _read
from scripts.check_native_candidates import native_candidates
from scripts.prepare_admission_engine import prepare_engine
from scripts.prepare_stable_selection import admission_proof, prepare_selection, scan_selection
from scripts.protected_publication import (
    job_proof,
    qualification_digest,
    review_main,
    validation_shards,
)
from scripts.stage_publication_probe_index import stage_index


def slot(job: str) -> str:
    if job.startswith("tests-"):
        return job.replace("-", "/")
    for prefix in ("native-publication-contracts", "native-pack-locks", "admission"):
        if job.startswith(prefix + "-"):
            return prefix + "/" + job.removeprefix(prefix + "-")
    return job.removeprefix("stable-")


def review(root: Path, bundle: Path, jobs: dict, allowance: str) -> dict:
    """Only accept direct conclusions and the proof emitted by each individual job."""
    needs = {}
    for job, row in jobs.items():
        if (
            job.startswith("admission-")
            and row["result"] == "skipped"
            and job in {f"admission-{i}" for i in range(1, 8)}
        ):
            # The publisher independently derives and requires every occupied slot.
            continue
        key = slot(job)
        if key in needs or "/" in job:
            raise ValueError("invalid direct job slot")
        needs[key] = dict(result=row["result"], outputs=json.loads(row["outputs"]["proof"]))
    return review_main(root, bundle, needs, allowance)


def run_job(root: Path, bundle: Path, job: str) -> dict:
    inputs = bundle / "inputs"
    release = inputs / "engine"
    runtime = root / "admission-runtime"
    before = _read(Path(os.environ["GITHUB_EVENT_PATH"]))["before"]
    job = slot(job)
    if job == "checks" or job.startswith(("tests/", "native-publication-contracts/")):
        return job_proof(job)
    if job == "published-inputs":
        return job_proof(job, qualification_digest(root / ".admission-inputs"))
    if job == "disposable-registry-image":
        return job_proof(
            job,
            qualification_digest(root / ".admission-inputs"),
            qualification_digest(bundle / job),
        )
    if job == "disposable-probe-inputs":
        prepare_selection(root, before, bundle)
        stage_index(bundle / "selected/sources", bundle / job, engine=release)
        return job_proof(job, qualification_digest(inputs), qualification_digest(bundle / job))
    if job == "admission-prepare":
        shards = validation_shards(bundle)
        if len(shards) > 7:
            raise ValueError("too many admission shards")
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            print(f"count={len(shards)}", file=stream)
        return job_proof(job, qualification_digest(bundle))
    if job == "disposable-publication":
        return scan_selection(
            root,
            bundle,
            bundle / "disposable-probe-inputs",
            root / ".disposable-runtime",
            "dinkster-disposable-registry:local",
            "dinkster-disposable-publisher:local",
        )

    native = job.startswith("native-pack-locks/")
    variant = job.removeprefix("native-pack-locks/") if native else "linux-cpu"
    manifest = inputs / "bases" / variant / "manifest.json"
    identity = content_digest(release / "release-manifest.json")
    prepare_engine(release, runtime, root / ".admission-store", manifest, engine_identity=identity)
    if native:
        output = bundle / "native" / variant
        output.parent.mkdir()
        rows = native_candidates(
            root,
            before,
            output,
            release=release,
            manifest=manifest,
            engine_identity=identity,
            runtime=runtime,
        )
        return job_proof(
            f"native-pack-locks/{variant}",
            qualification_digest(inputs),
            qualification_digest(output),
            conflict=any("error" in r for r in rows),
        )
    return admission_proof(bundle, runtime, int(job.removeprefix("admission/")))


if __name__ == "__main__":
    root = Path.cwd()
    bundle = root / "stable-bundle"
    job = os.environ["GITHUB_JOB"]
    if job == "stable-review":
        result = review(
            root,
            bundle,
            json.loads(os.environ["DIRECT_JOBS"]),
            os.environ["REVIEWED_ALLOWANCE"],
        )
        print(json.dumps(result))
        raise SystemExit(int(result["failed"]))
    proof = run_job(root, bundle, job)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print("proof=" + json.dumps(proof), file=stream)
