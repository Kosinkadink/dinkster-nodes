import hashlib
import json
import shutil
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

root = Path.cwd()
runtime = json.loads((root / "runtime/runtime.json").read_text())
py = runtime["python"]
generation = root / "runtime/generation"
packs = ["dinkster-image", "dinkster-utilities", "dinkster-video", "dinkster-void"]


def execute(out, *args):
    with out.open("w") as stream:
        subprocess.run([py, "-I", "-B", "-m", *args], stdout=stream, check=True)
    return json.loads(out.read_text())


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kw):
        super().__init__(*args, directory=str(root / "serve"), **kw)


def resolve(name, variant, base, selection):
    dest = root / name
    dest.mkdir(parents=True)
    receipt = root / "full/disposable-publication.json"
    snapshot = receipt.parent / json.loads(receipt.read_bytes())["staticSnapshot"]
    (dest / "static").symlink_to(snapshot)
    link = root / "serve/static"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(dest / "static")
    args = [
        "--catalog-lock",
        dest / "catalog.lock",
        "--variant",
        variant,
        "--base-id",
        base,
        "--index-snapshot",
        dest / "index",
    ]
    manager = ["dinkster.manager", "--root", dest / "project", "--registry", endpoint]
    rows = execute(
        dest / "resolve.json",
        *manager,
        "prepare-registry-sources",
        *args,
        "--artifacts",
        dest / "artifacts",
        *(arg for k, v in selection.items() for arg in ("--minimum", k + "@" + v)),
    )
    assert (
        sorted(rows["packs"]) == sorted(selection)
        and not rows["unavailable"]
        and not rows["skippedPackVersions"]
    ), rows
    execute(
        dest / "locks.json",
        *manager,
        "prepare-registry-locks",
        *args,
        "--output",
        dest / "locks",
    )
    files = list((dest / "locks").glob("*.json"))
    assert len(files) == len(selection)
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in [dest / "catalog.lock", *files]
    }


def install():
    dest = root / "scoped"
    shutil.copytree(dest / "static/wheels", root / "wheels", dirs_exist_ok=True)
    args = [
        "--generation",
        generation,
        "--generation-python",
        py,
        "--constraints",
        generation / "constraints.txt",
        "--variant",
        "linux-cpu",
        "--worker-protocol",
        "15",
        "--wheel-store",
        root / "wheels",
        "--uv-cache",
        root / "uv-cache",
        "--own-environment-size",
        "0",
    ]
    locks = [arg for f in (dest / "locks").glob("*.json") for arg in ("--lock", f)]
    execute(
        dest / "rebuild.json",
        "dinkster_workers.pack_environment",
        "rebuild",
        *args,
        *locks,
    )
    stage = execute(
        dest / "stage.json",
        "dinkster.generation_packs",
        "--generation",
        generation,
        "--catalog-lock",
        dest / "catalog.lock",
        "--artifacts",
        dest / "artifacts",
        "--json",
    )
    doctor = execute(dest / "doctor.json", "dinkster_workers.pack_environment", "doctor", *args)
    assert (
        len(stage["packs"]) == len(doctor["packs"]) == 4
        and not stage["errors"]
        and not doctor["changes"]
    )
    subprocess.run(
        [
            py,
            "-I",
            "-B",
            "-c",
            """
from dinkster.generation_packs import generation_pack_specs
from pathlib import Path
import os,subprocess
specs=generation_pack_specs(Path('runtime/generation').resolve())
seen=[]
for s in specs:
    for name in ('dinkster-video','dinkster-void'):
        if name not in s.packs:continue
        script="import dinkster_void;print(dinkster_void.__file__)"
        if name=='dinkster-video':
            script=("import runpy,dinkster_video;print(dinkster_video.__file__);"
                    "import importlib.metadata as m;"
                    "assert m.version('dinkster-pack-helpers')=='0.0.34';"
                    "runpy.run_path('packages/dinkster-nodes-video/tests/test_trim_video.py')"
                    "['test_trim_video_keeps_the_frames_worked_out_by_hand']();"
                    "print('Trim passed')")
        subprocess.run([s.python,'-B','-P','-s','-c',script],env={**os.environ,**s.env},check=True)
        seen.append(name)
assert sorted(seen)==['dinkster-video','dinkster-void']
""",
        ],
        check=True,
    )


(root / "serve").mkdir(exist_ok=True)
with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
    endpoint = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    inputs = root / ".admission-inputs"
    catalog = json.loads((inputs / "sources/official-packs.lock").read_bytes())["packs"]
    selection = {p["pack"]: p["version"] for p in catalog if p["pack"] != "dinkster-pack-helpers"}
    assert len(selection) == 36 and selection["dinkster-minimax"] == "0.0.39"
    variants = json.loads((inputs / "engine/release-manifest.json").read_bytes())["dependencies"]
    scoped = {v: resolve("retained/" + v, v, b["base"], selection) for v, b in variants.items()}
    scoped["affected"] = resolve(
        "scoped", "linux-cpu", runtime["baseId"], {k: selection[k] for k in packs}
    )
    install()
    Path("installed-selection.json").write_text(json.dumps(scoped, indent=2))
    server.shutdown()
