# /// script
# requires-python = ">=3.12"
# dependencies = ["tomli-w==1.2.0"]
# ///
"""Build local wheels for an isolated native worker, never the registry packs."""

import argparse
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

import tomli_w

PACKAGES = Path(__file__).resolve().parents[1] / "packages"
CATALOGS = {
    "models": ("LoraLoaderModelOnly",),
    "conditioning": ("CLIPTextEncode",),
    "sampling": ("KSampler",),
    "minimax": (
        "LoadNativeMiniMaxH3",
        "EmptyMiniMaxH3LatentAV",
        "MiniMaxH3ContextWindows",
        "MiniMaxH3Continue",
        "MiniMaxH3Join",
        "MiniMaxH3ImageToVideo",
        "MiniMaxH3AddGuide",
        "MiniMaxH3ReferenceToVideo",
    ),
}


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
                requirements.extend(manifest["requires"])
                if name == "minimax":
                    requirements.append(versions["models"])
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
                shutil.copytree(source / "locales", stage / "locales")
            else:
                requirements.extend(
                    ["dinkster-runtime[text]==0.1.0", "numpy>=1.26", "pillow>=11.3"]
                )
            project["dependencies"] = requirements
            config["tool"].pop("uv", None)
            (stage / "pyproject.toml").write_text(tomli_w.dumps(config))
            subprocess.run(
                ["uv", "build", "--wheel", "--out-dir", str(output), str(stage)], check=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output.resolve())
