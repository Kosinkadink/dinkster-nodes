"""Prepare and preflight independent candidate groups without submitting anything."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from dinkster_registry import Lockfile
from dinkster_workers.provision import ProvisionError

from dinkster.registries import RegistryPublishError
from scripts.prepare_official_publication import prepare_inputs
from scripts.publish_official_packs import publish_official_packs
from scripts.select_official_packs import PublicationPlan, candidate_groups


def check_group(
    root: Path, plan: PublicationPlan, inputs: Path, output: Path, registry: str
) -> list[str]:
    bases = prepare_inputs(root, output, list(plan.validation))
    sources = output / "sources"
    catalog = Lockfile.from_record_json((sources / "official-packs.lock").read_text())
    if sorted(p.pack for p in catalog.packs) != list(plan.validation):
        raise ValueError("prepared sources differ from candidate validation scope")
    manifests = sorted(output.glob("bases/*/manifest.json"))
    for path in [output / "engine/release-manifest.json", *manifests, *sources.glob("*.whl")]:
        if path.read_bytes() != (inputs / path.relative_to(output)).read_bytes():
            raise ValueError(f"native lock inputs differ from candidate bytes: {path.name}")
    locks = [
        inputs / "locks" / f"{pack.pack}-{pack.version}-{base['variant']}.pack-lock.json"
        for pack in catalog.packs
        for base in bases
    ]
    releases = frozenset(name for group in plan.releases for name in group)
    rows = publish_official_packs(
        output / "engine",
        sources,
        manifests,
        locks,
        output / "preflight",
        preflight_registry=registry,
        candidate_releases=releases,
    )
    absent = {row["pack"] for row in rows if row["state"] == "absent"}
    return [name for group in plan.releases for name in group if name in absent]


def check_candidates(
    root: Path, before: str, inputs: Path, output: Path, registry: str, *, first: str | None = None
) -> list[dict[str, object]]:
    def preflight(plan: PublicationPlan, directory: Path) -> dict[str, object]:
        return {"unpublished": check_group(root, plan, inputs, directory, registry)}

    return run_groups(root, before, output, preflight, first=first)


def run_groups(
    root: Path,
    before: str,
    output: Path,
    check: Callable[[PublicationPlan, Path], dict[str, object]],
    *,
    first: str | None = None,
    engine: dict | None = None,
) -> list[dict[str, object]]:
    # Catalog errors are global. Never infer independence from a partial manifest graph.
    catalog = candidate_groups(root, before)
    groups = list(catalog.releases)
    if first is not None:
        if not any(first in group for group in groups):
            raise ValueError(f"{first} is not a changed release candidate")
        groups.sort(key=lambda group: first not in group)
    output.mkdir()
    results: list[dict[str, object]] = []
    # Shared inputs have one broad gate, including when no pack changed.
    batches = [catalog.releases] if catalog.shared else [(group,) for group in groups]
    for batch in batches:
        key = "shared" if catalog.shared else batch[0][0]
        row: dict[str, object] = {"releases": batch, "directory": key}
        try:
            plan = catalog.plan(None if catalog.shared else key, engine=engine)
            row["validation"] = plan.validation
            row.update(check(plan, output / key))
        except (
            ValueError,
            OSError,
            RegistryPublishError,
            ProvisionError,
            subprocess.CalledProcessError,
        ) as exc:
            row["error"] = str(exc)
        results.append(row)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--first", help="Check this changed pack's group first, then all others")
    args = parser.parse_args()
    results = check_candidates(
        Path(__file__).resolve().parents[1],
        args.before,
        args.inputs.resolve(),
        args.output.resolve(),
        args.registry,
        first=args.first,
    )
    print(json.dumps(results))
    raise SystemExit(int(any("error" in row for row in results)))
