"""Resolve one native variant per candidate group without publishing or reusing locks."""

import argparse
import json
from pathlib import Path

from dinkster_registry import Lockfile
from dinkster_supervisor.environment_artifacts import validate_manifest
from dinkster_supervisor.environment_state import content_digest

from scripts.build_official_packs import build
from scripts.build_release_pack_locks import build_locks
from scripts.check_release_candidates import run_groups
from scripts.select_official_packs import PublicationPlan


def native_evidence(variant: str, source_lock: Path, locks: tuple[Path, ...]) -> dict[str, object]:
    catalog = Lockfile.from_record_json(source_lock.read_text())
    expected = {f"{p.pack}-{p.version}-{variant}.pack-lock.json" for p in catalog.packs}
    if {path.name for path in locks} != expected:
        raise ValueError("incomplete candidate native lock coverage")
    return {
        "variant": variant,
        "locks": sorted(expected),
        "lockDigests": {path.name: content_digest(path) for path in locks},
        "catalogDigest": content_digest(source_lock),
    }


def native_candidates(
    root: Path,
    before: str,
    output: Path,
    *,
    release: Path,
    manifest: Path,
    engine_identity: str,
    runtime: Path,
    first: str | None = None,
) -> list[dict[str, object]]:
    def resolve(plan: PublicationPlan, directory: Path) -> dict[str, object]:
        sources = directory / "sources"
        build(root, sources, packs=plan.validation)
        catalog = Lockfile.from_record_json((sources / "official-packs.lock").read_text())
        if sorted(p.pack for p in catalog.packs) != list(plan.validation):
            raise ValueError("native sources differ from candidate validation scope")
        locks = build_locks(
            root,
            release,
            manifest,
            directory / "locks",
            sources=sources,
            engine_identity=engine_identity,
            runtime=runtime,
        )
        variant = json.loads(manifest.read_bytes())["variant"]
        return native_evidence(variant, sources / "official-packs.lock", locks)

    engine = validate_manifest(
        (release / "release-manifest.json").read_bytes(), engine_identity, None
    )
    return run_groups(root, before, output, resolve, first=first, engine=engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--engine-identity", required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first")
    args = parser.parse_args()
    results = native_candidates(
        Path(__file__).resolve().parents[1],
        args.before,
        args.output.resolve(),
        release=args.release.resolve(),
        manifest=args.base_manifest.resolve(),
        engine_identity=args.engine_identity,
        runtime=args.runtime.resolve(),
        first=args.first,
    )
    print(json.dumps(results))
    raise SystemExit(int(any("error" in row for row in results)))
