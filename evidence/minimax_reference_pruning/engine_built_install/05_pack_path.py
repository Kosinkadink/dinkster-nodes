"""Installs the changed MiniMax pack on the staged engine the way the engine does.

Run from a dinkster-nodes checkout with its locked tooling environment, after
scripts.prepare_admission_engine and scripts.check_default_pack_admission
--prepare-output. It rebinds the prepared dependency locks to the prepared
archives as check_default_pack_admission does, lets dinkster_workers provision the
pack environment from its lock, runs ordinary_install_check.py with that
environment's Python, and then runs the repository's selected tests for the pack.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from dinkster_registry import Lockfile, unpack_artifact
from dinkster_store import pack_archive_path
from dinkster_workers import load_manifest
from dinkster_workers.pack_environment import fetch_pack_wheels, provision_pack
from dinkster_workers.pack_lock import (
    GenerationPackages,
    LockedDistribution,
    LockedWheel,
    PackLock,
    plan_pack,
)
from dinkster_workers.pack_wheel import pack_manifest_path

from scripts.prepare_admission_engine import read_runtime
from scripts.run_selected_pack_tests import run_selected_tests

PACK = "dinkster-minimax"


def main() -> int:
    lane, identity, check = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    runtime, prepared, work = lane / "admission-runtime", lane / "prepared", lane / "pack-path"
    work.mkdir()
    python, base_id, _, variant = read_runtime(runtime, identity)
    engine = json.loads((prepared / "engine.json").read_text())
    if engine["engineRelease"] != identity or engine["baseId"] != base_id:
        raise ValueError("prepared sources belong to another engine or base")
    catalog = Lockfile.from_record_json((prepared / "catalog.lock").read_text())
    artifacts = prepared / "artifacts"
    entries = {pack.pack: pack for pack in catalog.packs}
    locks: dict[str, PackLock] = {}
    for pack in catalog.packs:
        lock = PackLock.read(prepared / "pack-locks" / f"{pack.pack}.json")
        archive = pack_archive_path(artifacts, pack.artifact_digest)
        payload = archive.read_bytes()
        wheel = LockedWheel(
            f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl",
            len(payload),
            hashlib.sha256(payload).hexdigest(),
            archive.resolve().as_uri(),
        )
        locks[pack.pack] = replace(
            lock,
            packages=(
                *(item for item in lock.packages if item.name != pack.pack),
                LockedDistribution(pack.pack, pack.version, (wheel,)),
            ),
        )

    selected = entries[PACK]
    source = unpack_artifact(
        pack_archive_path(artifacts, selected.artifact_digest),
        work / "sources" / PACK,
        selected.artifact_digest,
    )
    manifest = load_manifest(pack_manifest_path(source).parent / "dinkster-pack.toml")
    # A pack imports the packs it depends on from their own installed roots.
    dependency_roots = [
        str(
            unpack_artifact(
                pack_archive_path(artifacts, entries[dependency.pack].artifact_digest),
                work / "sources" / dependency.pack,
                entries[dependency.pack].artifact_digest,
            )
        )
        for dependency in manifest.dependencies
    ]
    plan = plan_pack(
        locks[PACK],
        GenerationPackages.inspect(python),
        variant=variant,
        own_environment_size=0,
        wheel_store=work / "wheels",
    )
    fetch_pack_wheels(plan, work / "wheels")
    pack_python = provision_pack(
        plan,
        generation_python=python,
        packs=work / "packs",
        wheel_store=work / "wheels",
        uv_cache=work / "uv-cache",
        variant=variant,
        offline=True,
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}
    }
    completed = subprocess.run(
        [
            str(pack_python),
            "-I",
            "-c",
            "import runpy, sys; "
            f"sys.path.extend({dependency_roots!r}); "
            f"runpy.run_path({str(check)!r}, run_name='__main__')",
        ],
        env=environment,
        capture_output=True,
        text=True,
    )
    (work / "check.json").write_text(completed.stdout)
    (work / "check.stderr").write_text(completed.stderr)
    summary: dict[str, object] = {
        "engine": engine,
        "generationPython": str(python),
        "packPython": str(pack_python),
        "pack": {
            "name": PACK,
            "version": selected.version,
            "artifactDigest": selected.artifact_digest,
            "source": selected.source,
            "wheelSha256": next(item for item in locks[PACK].packages if item.name == PACK)
            .wheels[0]
            .sha256,
        },
        "packDependencies": {
            dependency.pack: [entries[dependency.pack].version, entries[dependency.pack].source]
            for dependency in manifest.dependencies
        },
        "checkExit": completed.returncode,
    }
    print(json.dumps(summary, indent=1), flush=True)
    if completed.returncode:
        print(completed.stderr[-3000:], flush=True)
        return 1
    tested = run_selected_tests(
        Path.cwd(),
        catalog,
        artifacts,
        generation_python=python,
        locks=locks,
        variant=variant,
        test_packs=(PACK,),
    )
    print(json.dumps({"selectedTests": tested}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
