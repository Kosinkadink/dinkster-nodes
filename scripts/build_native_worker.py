# /// script
# requires-python = ">=3.12"
# dependencies = ["tomli-w==1.2.0"]
# ///
"""Prepare managed model families or isolated native worker wheels."""

import argparse
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

import tomli_w

PACKAGES = Path(__file__).resolve().parents[1] / "packages"
RUNTIME = "dinkster-runtime[text]==0.1.6"
NATIVE_PACKS = {
    "core": ("models", "conditioning", "sampling"),
    "model-families": ("minimax",),
}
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


def managed_source(output: Path) -> None:
    """Keep all ordinary nodes and pin the runtime in the managed pack lock."""
    source = PACKAGES / "dinkster-nodes-model-families"
    output.mkdir()
    shutil.copytree(source / "src", output / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(source / "locales", output / "locales")
    shutil.copytree(source / "templates", output / "templates")
    english = output / "locales/en.json"
    locale = json.loads(english.read_bytes())
    extras = json.loads((source / "native-en.json").read_bytes())
    additional = ("ApplyMiniMaxH3ControlLatent",)
    for name in additional:
        key = f"dinkster.minimax.{CATALOGS['minimax'][name]}"
        locale["nodes"][key] = extras[key]
    english.write_text(json.dumps(locale))
    config = tomllib.loads((source / "pyproject.toml").read_text())
    # Only the managed catalog registers load_h3 with the Models loader.
    config["project"]["dependencies"].extend([RUNTIME, "dinkster-core>=0.0.1"])
    config["project"]["classifiers"] = ["Private :: Do Not Upload"]
    config["tool"].pop("uv", None)
    (output / "pyproject.toml").write_text(tomli_w.dumps(config))
    manifest = tomllib.loads((source / "dinkster-pack.toml").read_text())
    manifest["pack"]["requires"].append(RUNTIME)
    manifest["pack"].setdefault("dependencies", {})["dinkster-core"] = ">=0.0.1"
    manifest["pack"]["entry"]["nodes"] = "dinkster_model_families.minimax.managed_catalog:NODES"
    (output / "dinkster-pack.toml").write_text(tomli_w.dumps(manifest))
    (output / "src/dinkster_model_families/minimax/managed_catalog.py").write_text(
        "from dinkster_core.models.model_selections import native_loaders\n"
        "from .. import NODES as STANDARD\n"
        f"from . import {', '.join(additional)}\n"
        "from .native import load_h3\n"
        "native_loaders.append(load_h3)\n"
        f"NODES = STANDARD + ({', '.join(additional)},)\n"
    )


def build(output: Path) -> None:
    # Parts share one installed distribution. Use separate environments because
    # the full catalogs also expose nodes that need Torch at execution time.
    versions: dict[str, str] = {}
    for name in ("pack-helpers", *NATIVE_PACKS):
        source = PACKAGES / (
            f"dinkster-nodes-{name}" if name in NATIVE_PACKS else "dinkster-pack-helpers"
        )
        config = tomllib.loads((source / "pyproject.toml").read_text())
        project = config["project"]
        module = project["name"].replace("-", "_")
        project["version"] += "+native"
        project["classifiers"] = ["Private :: Do Not Upload"]
        versions[name] = f"{project['name']}=={project['version']}"
        requirements = [r for r in project["dependencies"] if r.startswith("dinkster-api")]
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            package = stage / "src" / module
            shutil.copytree(
                source / "src" / module, package, ignore=shutil.ignore_patterns("__pycache__")
            )
            if name in NATIVE_PACKS:
                manifest = tomllib.loads((source / "dinkster-pack.toml").read_text())["pack"]
                manifest["requires"] = [versions["pack-helpers"]]
                requirements.extend(manifest["requires"])
                # Both resources use nodes outside the restricted native interface.
                resource = "blueprints" if name == "core" else "templates"
                del manifest[resource]
                del config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"][resource]
                if name == "core":
                    del manifest["entry"]["choices"], manifest["entry"]["telemetry"]
                # Sampling and MiniMax detect their native signatures by this sibling module.
                owner = "sampling" if name == "core" else "minimax"
                manifest["entry"]["nodes"] = f"{module}.{owner}.native_catalog:NODES"
                imports = []
                exports = []
                node_ids = set()
                for part in NATIVE_PACKS[name]:
                    catalog = CATALOGS[part]
                    imports.append(f"from ..{part} import {', '.join(catalog)}\n")
                    exports.extend(catalog)
                    node_ids.update(f"dinkster.{part}.{suffix}" for suffix in catalog.values())
                (package / owner / "native_catalog.py").write_text(
                    "".join(imports) + f"NODES = ({', '.join(exports)},)\n"
                )
                (stage / "dinkster-pack.toml").write_text(tomli_w.dumps({"pack": manifest}))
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
    args = parser.parse_args()
    (managed_source if args.managed_source else build)(args.output.resolve())
