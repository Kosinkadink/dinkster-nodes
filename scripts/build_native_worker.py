# /// script
# requires-python = ">=3.12"
# dependencies = ["tomli-w==1.2.0"]
# ///
"""Prepare a managed MiniMax, Flux, Wan or Qwen source, or isolated native worker wheels."""

import argparse
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

import tomli_w

PACKAGES = Path(__file__).resolve().parents[1] / "packages"
RUNTIME = "dinkster-runtime[text]==0.1.7"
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


# Nodes each managed pack adds to its ordinary catalog, and the loader it installs.
MANAGED = {
    "minimax": (("ApplyMiniMaxH3ControlLatent",), "load_h3"),
    "flux": ((), "load_flux"),
    "wan": ((), "load_wan"),
    "qwen": ((), "load_qwen_image"),
}


def managed_source(output: Path, pack: str = "minimax") -> None:
    """Keep all ordinary nodes and pin the runtime in the managed pack lock."""
    source = PACKAGES / f"dinkster-nodes-{pack}"
    module = f"dinkster_{pack}"
    additional, loader = MANAGED[pack]
    output.mkdir()
    shutil.copytree(source / "src", output / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(source / "locales", output / "locales")
    if (source / "templates").is_dir():
        shutil.copytree(source / "templates", output / "templates")
    if additional:
        english = output / "locales/en.json"
        locale = json.loads(english.read_bytes())
        extras = json.loads((source / "native-en.json").read_bytes())
        for name in additional:
            key = f"dinkster.{pack}.{CATALOGS[pack][name]}"
            locale["nodes"][key] = extras[key]
        english.write_text(json.dumps(locale))
    config = tomllib.loads((source / "pyproject.toml").read_text())
    config["project"]["dependencies"].append(RUNTIME)
    config["project"]["classifiers"] = ["Private :: Do Not Upload"]
    config["tool"].pop("uv", None)
    (output / "pyproject.toml").write_text(tomli_w.dumps(config))
    manifest = tomllib.loads((source / "dinkster-pack.toml").read_text())
    manifest["pack"]["requires"].append(RUNTIME)
    manifest["pack"]["entry"]["nodes"] = f"{module}.managed_catalog:NODES"
    # The catalog installs its loader in the models pack's loader nodes.
    models = tomllib.loads((PACKAGES / "dinkster-nodes-models/dinkster-pack.toml").read_text())
    manifest["pack"].setdefault("dependencies", {})["dinkster-models"] = (
        f">={models['pack']['version']}"
    )
    (output / "dinkster-pack.toml").write_text(tomli_w.dumps(manifest))
    names = "".join(f", {name}" for name in additional)
    (output / f"src/{module}/managed_catalog.py").write_text(
        "from dinkster_models.model_selections import native_loaders\n"
        f"from . import NODES as STANDARD{names}\n"
        f"from .native import {loader}\n"
        f"native_loaders.append({loader})\n"
        f"NODES = STANDARD + ({names.removeprefix(', ')}{',' if additional else ''})\n"
    )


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
        [api] = [dep for dep in project["dependencies"] if dep.startswith("dinkster-api>")]
        requirements = [api]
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
    parser.add_argument("--managed-source", action="store_true", help=managed_source.__doc__)
    parser.add_argument(
        "--pack", choices=tuple(MANAGED), default="minimax", help="The managed source's pack."
    )
    args = parser.parse_args()
    if args.managed_source:
        managed_source(args.output.resolve(), args.pack)
    else:
        build(args.output.resolve())
