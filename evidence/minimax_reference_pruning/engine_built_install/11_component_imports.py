"""Unpacks the catalog packs node_path_gpu.py imports and reports whether the
provisioned MiniMax pack environment can import them from their own roots.

Run from a dinkster-nodes checkout with its tooling environment after
05_pack_path.py: python 11_component_imports.py <work root>. It prints the roots
as one os.pathsep-joined line for PYTHONPATH and the result of each import.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from dinkster_registry import Lockfile, unpack_artifact
from dinkster_store import pack_archive_path

PACKS = ("dinkster-models", "dinkster-sampling", "dinkster-video", "dinkster-image")
IMPORTS = (
    "dinkster_api.v1",
    "dinkster_assets",
    "dinkster_minimax.minimax_h3_reference",
    "dinkster_models.model_file_loaders",
    "dinkster_models.model_selections",
    "dinkster_pack_helpers.sampling_boundary",
    "dinkster_sampling.cfg_guiders",
    "dinkster_sampling.custom_sampling",
    "dinkster_sampling.noise",
    "dinkster_sampling.sampler_factories",
    "dinkster_sampling.sigma_schedulers",
    "dinkster_video.video_load",
)


def main() -> int:
    work = Path(sys.argv[1])
    prepared = work / "prepared"
    catalog = Lockfile.from_record_json((prepared / "catalog.lock").read_text())
    entries = {pack.pack: pack for pack in catalog.packs}
    roots = []
    for name in PACKS:
        pack = entries[name]
        target = work / "component-roots" / name
        if not target.exists():
            unpack_artifact(
                pack_archive_path(prepared / "artifacts", pack.artifact_digest),
                target,
                pack.artifact_digest,
            )
        roots.append(str(target))
        print(name, pack.version, pack.source)
    print("PYTHONPATH=" + os.pathsep.join(roots))
    python = work / "pack-path/packs/dinkster-minimax/bin/python"
    code = (
        "import importlib, json, sys\n"
        f"sys.path.extend({roots!r})\n"
        "out = {}\n"
        f"for name in {IMPORTS!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "        out[name] = 'ok'\n"
        "    except Exception as error:\n"
        "        out[name] = type(error).__name__ + ': ' + str(error)[:200]\n"
        "print(json.dumps(out, indent=1))\n"
    )
    environment = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    done = subprocess.run(
        [str(python), "-I", "-c", code], env=environment, capture_output=True, text=True
    )
    print(done.stdout)
    print(done.stderr[-1500:])
    return 1 if '": "ok"' not in done.stdout or "Error" in done.stdout else 0


if __name__ == "__main__":
    raise SystemExit(main())
