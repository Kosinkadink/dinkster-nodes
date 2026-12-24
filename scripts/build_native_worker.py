# /// script
# requires-python = ">=3.12"
# dependencies = ["packaging>=24", "tomli-w==1.2.0"]
# ///
"""Build the private Rust add-on of an ordinary install, or isolated native worker wheels."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZipFile

import tomli_w
from packaging.utils import parse_wheel_filename

PACKAGES = Path(__file__).resolve().parents[1] / "packages"
RUNTIME = "dinkster-runtime[text]==0.1.7"
# The runtime library links cuBLAS 13, which the NVIDIA driver does not ship. Only the
# add-on asks for it, and the range takes the copy a CUDA build of Torch already installed.
CUBLAS = "nvidia-cublas>=13,<14; sys_platform != 'darwin'"
CATALOGS = {
    "models": {
        "ExecutionPreferences": "execution_preferences",
        "LoraLoaderModelOnly": "lora_loader_model_only",
        "ModelAttentionBackend": "model_attention_backend",
        "MultiGPUWorkUnits": "multi_gpu_work_units",
    },
    "conditioning": {"CLIPTextEncode": "clip_text_encode"},
    "sampling": {"KSampler": "k_sampler"},
    "minimax": {
        "ApplyMiniMaxH3ControlLatent": "apply_h3_control_latent",
        "DecodeMiniMaxH3Audio": "decode_h3_audio",
        "DecodeMiniMaxH3Video": "decode_h3_video",
        "LoadNativeMiniMaxH3": "load_native_h3",
        "EmptyMiniMaxH3LatentAV": "empty_mini_max_h3_latent_av",
        "MiniMaxH3ContextWindows": "mini_max_h3_context_windows",
        "MiniMaxH3Continue": "continue_h3",
        "MiniMaxH3Join": "join_h3",
        "MiniMaxH3ImageToVideo": "mini_max_h3_image_to_video",
        "MiniMaxH3AddGuide": "mini_max_h3_add_guide",
        "MiniMaxH3ReferenceToVideo": "mini_max_h3_reference_to_video",
    },
}


# Routes an add-on can turn on, as the ordinary packs offer them to the helper library.
ROUTES = ("minimax-h3",)


def build_digest(runtime: Path) -> str:
    """Name the wheel's bindings and library as native_runtime.build_digest names an install."""
    with ZipFile(runtime) as wheel:
        record = next(n for n in wheel.namelist() if n.endswith(".dist-info/RECORD"))
        rows = csv.reader(wheel.read(record).decode().splitlines())
        own = sorted(
            f"{r[0]},{r[1]}" for r in rows if r[0].startswith("dinkster_runtime/") and r[1]
        )
    return hashlib.sha256("\n".join(own).encode()).hexdigest()


def addon(output: Path, runtime: Path, routes: tuple[str, ...]) -> None:
    """Build the private wheel that turns Rust routes on for an ordinary install.

    Packs and their catalogs stay as published. The add-on lists the routes and pins the
    runtime wheel it was built for, so installing, replacing or removing it with the
    runtime is the whole difference between a Python and a Rust install.
    """
    unknown = sorted(set(routes) - set(ROUTES))
    if unknown or not routes:
        raise SystemExit(f"choose routes from {', '.join(ROUTES)}; unknown: {unknown}")
    name, version, _, _ = parse_wheel_filename(runtime.name)
    if name != "dinkster-runtime":
        raise SystemExit(f"not a dinkster-runtime wheel: {runtime.name}")
    listed = tuple(sorted(set(routes)))
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory)
        package = stage / "src/dinkster_native_addon"
        package.mkdir(parents=True)
        digest = hashlib.sha256(runtime.read_bytes()).hexdigest()
        build = build_digest(runtime)
        (package / "__init__.py").write_text(
            f"RUNTIME = {str(version)!r}\nRUNTIME_SHA256 = {digest!r}\n"
            f"RUNTIME_BUILD = {build!r}\nROUTES = {listed!r}\n"
        )
        # Runtime builds can share a version, so the wheel's bytes name the add-on too.
        label = ".".join((*(route.replace("-", ".") for route in listed), f"r{digest[:12]}"))
        project = {
            "name": "dinkster-native-addon",
            "version": f"{version}+{label}",
            "description": "Rust routes of a private Dinkster install",
            "requires-python": ">=3.12",
            "dependencies": [f"dinkster-runtime[text]=={version}", CUBLAS],
            "classifiers": ["Private :: Do Not Upload"],
        }
        config = {
            "project": project,
            "build-system": {"requires": ["hatchling"], "build-backend": "hatchling.build"},
            "tool": {
                "hatch": {
                    "build": {"targets": {"wheel": {"packages": ["src/dinkster_native_addon"]}}}
                }
            },
        }
        (stage / "pyproject.toml").write_text(tomli_w.dumps(config))
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(output), str(stage)], check=True)


def build(output: Path) -> None:
    # Parts share one installed distribution. Use separate environments because
    # the full catalogs also expose nodes that need Torch at execution time.
    versions: dict[str, str] = {}
    for name in ("pack-helpers", *CATALOGS):
        source = PACKAGES / (
            f"dinkster-nodes-{name}" if name in CATALOGS else "dinkster-pack-helpers"
        )
        config = tomllib.loads((source / "pyproject.toml").read_text())
        project = config["project"]
        module = project["name"].replace("-", "_")
        project["version"] += "+native"
        project["classifiers"] = ["Private :: Do Not Upload"]
        versions[name] = f"{project['name']}=={project['version']}"
        requirements = ["dinkster-api>=0.0.21,<0.1"]
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            package = stage / "src" / module
            shutil.copytree(
                source / "src" / module, package, ignore=shutil.ignore_patterns("__pycache__")
            )
            if name in CATALOGS:
                manifest = tomllib.loads((source / "dinkster-pack.toml").read_text())["pack"]
                manifest["requires"] = [versions["pack-helpers"]]
                if name == "sampling":
                    # The restricted native interface exposes only KSampler.
                    del manifest["blueprints"]
                    del config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"][
                        "blueprints"
                    ]
                requirements.extend(manifest["requires"])
                if name == "minimax":
                    requirements.append(versions["models"])
                    # Its template uses nodes outside the restricted native interface.
                    del manifest["templates"]
                    del config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"][
                        "templates"
                    ]
                if name == "conditioning":
                    # Only the Torch reference-conditioning nodes use the latent pack.
                    del manifest["dependencies"]
                if name == "models":
                    del manifest["entry"]["choices"], manifest["entry"]["telemetry"]
                manifest["entry"]["nodes"] = f"{module}.native_catalog:NODES"
                exports = ", ".join(CATALOGS[name])
                (package / "native_catalog.py").write_text(
                    f"from . import {exports}\nNODES = ({exports},)\n"
                )
                (stage / "dinkster-pack.toml").write_text(tomli_w.dumps({"pack": manifest}))
                node_ids = {f"dinkster.{name}.{suffix}" for suffix in CATALOGS[name].values()}
                (stage / "locales").mkdir()
                for path in (source / "locales").glob("*.json"):
                    locale = json.loads(path.read_bytes())
                    native_names = source / f"native-{path.name}"
                    if native_names.is_file():
                        locale["nodes"].update(json.loads(native_names.read_bytes()))
                    for key in ("nodes", "searchTerms"):
                        if key in locale:
                            locale[key] = {k: v for k, v in locale[key].items() if k in node_ids}
                    (stage / "locales" / path.name).write_text(json.dumps(locale))
            else:
                requirements.extend([RUNTIME, "numpy>=1.26", "pillow>=11.3"])
            project["dependencies"] = requirements
            config["tool"].pop("uv", None)
            (stage / "pyproject.toml").write_text(tomli_w.dumps(config))
            subprocess.run(
                ["uv", "build", "--wheel", "--out-dir", str(output), str(stage)], check=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--addon", type=Path, metavar="RUNTIME_WHEEL", help=addon.__doc__)
    parser.add_argument(
        "--route", action="append", choices=ROUTES, help="A route the add-on turns on."
    )
    args = parser.parse_args()
    if args.addon is not None:
        addon(args.output.resolve(), args.addon.resolve(), tuple(args.route or ()))
    else:
        build(args.output.resolve())
