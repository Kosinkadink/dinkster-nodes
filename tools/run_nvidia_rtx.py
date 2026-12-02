"""Run real RTX effects and compare their tensors with the pinned NVIDIA node source.

Run through the workspace GPU claim tool. The reference adapter substitutes only
ComfyUI device selection and NodeOutput packaging; NVIDIA effects and tensor
operations execute unchanged from the source checkout.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REFERENCE_COMMIT = "38d790ded00650681fa3645362efe28c8560cf40"


def reference_nodes(source: Path) -> dict[str, Any]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if head != REFERENCE_COMMIT:
        raise ValueError(f"reference must be {REFERENCE_COMMIT}, got {head}")
    tree = ast.parse((source / "__init__.py").read_text())
    names = {"RTXVideoSuperResolution", "RTXTrueHDR", "RTXVideoFrameGeneration"}
    tree.body = [
        statement
        for statement in tree.body
        if not (
            isinstance(statement, ast.Import)
            and any(alias.name.startswith("comfy") for alias in statement.names)
            or isinstance(statement, ast.ImportFrom)
            and statement.module
            in (
                "comfy_api.latest",
                "typing_extensions",
            )
            or isinstance(statement, (ast.ClassDef, ast.AsyncFunctionDef))
            and statement.name
            in (
                "NVVFXVideoExtension",
                "comfy_entrypoint",
            )
        )
    ]
    # Postponed annotations leave source TypedDict and NodeOutput annotations intact.
    tree.body.insert(
        0, ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0)
    )
    ast.fix_missing_locations(tree)
    import torch

    namespace: dict[str, Any] = {
        "io": SimpleNamespace(ComfyNode=object, NodeOutput=lambda *values: values),
        "comfy": SimpleNamespace(
            model_management=SimpleNamespace(
                get_torch_device=lambda: torch.device("cuda", torch.cuda.current_device()),
            )
        ),
    }
    exec(compile(tree, str(source / "__init__.py"), "exec"), namespace)
    return {name: namespace[name] for name in names}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    import importlib.metadata

    import numpy as np
    import torch
    from dinkster_api.v1 import Record
    from dinkster_nvidia_rtx import RTXTrueHDR, RTXVideoFrameGeneration, RTXVideoSuperResolution
    from PIL import Image, ImageDraw

    reference = reference_nodes(args.source)
    pictures = []
    for offset in (0, 21, 39):
        canvas = Image.new("RGB", (384, 256))
        y, x = np.mgrid[:256, :384]
        pixels = np.stack((x / 383, y / 255, (x % 31) / 30), axis=-1)
        canvas = Image.fromarray((pixels * 255).astype(np.uint8))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle(
            (71 + offset, 64, 159 + offset, 156), fill="yellow", outline="black", width=3
        )
        draw.ellipse((220 - offset, 144, 280 - offset, 204), fill="blue", outline="white", width=3)
        draw.text(
            (16, 20),
            "NVIDIA RTX video effects - 0123456789",
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
        pictures.append(np.array(canvas).astype(np.float32) / 255)
    rgb = torch.from_numpy(np.stack(pictures))
    alpha = torch.linspace(0.13, 0.91, 384).reshape(1, 1, 384, 1).expand(3, 256, 384, 1)
    rgba = torch.cat((rgb, alpha), dim=-1)
    images = rgba[:2]
    cases: list[tuple[str, Any, dict[str, Any]]] = []
    for label, resize, quality, encoding in (
        ("upscale", {"resize_type": "scale by multiplier", "scale": 1.63}, "ULTRA", "8-bit RGB"),
        (
            "upscale-10bit",
            {"resize_type": "target dimensions", "width": 488, "height": 328},
            "HIGH",
            "10-bit RGB (RGB10A2)",
        ),
        (
            "denoise",
            {"resize_type": "scale by multiplier", "scale": 3.0},
            "DENOISE_MEDIUM",
            "8-bit RGB",
        ),
        (
            "deblur",
            {"resize_type": "target dimensions", "width": 640, "height": 480},
            "DEBLUR_HIGH",
            "8-bit RGB",
        ),
    ):
        cases.append(
            (
                label,
                RTXVideoSuperResolution,
                dict(
                    images=images,
                    resize_type=resize,
                    quality=quality,
                    strength=0.73,
                    image_encoding=encoding,
                ),
            )
        )
    for color in ("HDR", "HDR PQ"):
        cases.append(
            (
                "hdr-hlg" if color == "HDR" else "hdr-pq",
                RTXTrueHDR,
                dict(
                    images=images,
                    contrast=113,
                    saturation=87,
                    middle_gray=42,
                    luminance=1200,
                    debanding=False,
                    output_colorspace=color,
                ),
            )
        )
    for label, generation, encoding, shot in (
        (
            "frames",
            {"generation_type": "frame rate multiplier", "multiplier": 3},
            "8-bit RGB",
            False,
        ),
        (
            "frames-timestep-10bit",
            {"generation_type": "specific timestep", "timestep": 0.31},
            "10-bit RGB (RGB10A2)",
            False,
        ),
        (
            "frames-shot-change",
            {"generation_type": "frame rate multiplier", "multiplier": 2},
            "8-bit RGB",
            True,
        ),
    ):
        cases.append(
            (
                label,
                RTXVideoFrameGeneration,
                dict(
                    images=rgba,
                    generation_type=generation,
                    mode="MEDIUM",
                    automatic_shot_change_detection=False,
                    shot_change=shot,
                    image_encoding=encoding,
                ),
            )
        )
    receipt: dict[str, Any] = {
        "source": REFERENCE_COMMIT,
        "torch": torch.__version__,
        "nvidia-vfx": importlib.metadata.version("nvidia-vfx"),
        "gpu": torch.cuda.get_device_name(),
        "cases": [],
    }
    Image.fromarray((pictures[0] * 255).astype(np.uint8)).save(args.output / "input.png")
    for label, node, original in cases:
        values = dict(original)
        for choice in ("resize_type", "generation_type"):
            if choice in values:
                selection = values[choice]
                values[choice] = Record(
                    selection[choice],
                    {key: value for key, value in selection.items() if key != choice},
                )
        print(f"Running {label}", flush=True)
        actual = next(iter(node.execute(**values).values()))
        expected = reference[node.__name__].execute(**original)[0]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if node is RTXVideoFrameGeneration:
            stride = original["generation_type"].get("multiplier", 2)
            torch.testing.assert_close(actual[::stride], rgb, atol=0, rtol=0)
        elif node is RTXTrueHDR:
            torch.testing.assert_close(actual[..., 3:4], images[..., 3:4], atol=0, rtol=0)
        assert torch.isfinite(actual).all()
        tensor_path = args.output / f"{label}.npy"
        np.save(tensor_path, actual.cpu().numpy())
        selected = actual[1 if node is RTXVideoFrameGeneration else 0, ..., :3]
        Image.fromarray((selected.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(
            args.output / f"{label}.png"
        )
        receipt["cases"].append(
            {
                "name": label,
                "shape": list(actual.shape),
                "maxAbsoluteError": 0,
                "min": actual.min().item(),
                "max": actual.max().item(),
                "sha256": hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
            }
        )
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
