"""Generate with local GGUF files through the ordinary model loader nodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("flux", "wan"), required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--clip2", type=Path)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()

    import numpy as np
    import torch
    from dinkster_assets import MountDef, MountTable
    from dinkster_inference import model_management, sample, sd
    from dinkster_models.model_file_loaders import CLIPLoader, DualCLIPLoader, UNETLoader
    from dinkster_models.model_selections import VAELoader
    from PIL import Image

    args.output.mkdir()
    snapshot = args.output.resolve() / "mounts.json"
    mounts = MountTable(snapshot)
    os.environ["DINKSTER_MOUNTS_SNAPSHOT"] = str(snapshot)
    files: dict[str, dict[str, object]] = {}

    def asset(path: Path, kind: str) -> object:
        path = path.resolve(strict=True)
        mounts.add(MountDef(id=f"weights-{len(files)}", path=path.parent), kind=kind)
        bound = mounts.bind_relative_file(kind, path.parent, path.name)
        if bound.local_path() != path:
            raise ValueError(f"Model binding differs from the requested file: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files[str(path)] = {"bytes": path.stat().st_size, "sha256": digest}
        return bound

    diffusion = asset(args.diffusion, "model/diffusion")
    text = asset(args.clip, "model/text-encoder")
    text2 = asset(args.clip2, "model/text-encoder") if args.clip2 else None
    vae_asset = asset(args.vae, "model/vae")
    timings: dict[str, float] = {}
    device = model_management.get_torch_device()
    started = time.monotonic()

    def mark(stage: str) -> None:
        nonlocal started
        model_management.synchronize()
        timings[stage] = time.monotonic() - started
        started = time.monotonic()
        print(f"{stage}: {timings[stage]:.3f} seconds", flush=True)

    with torch.inference_mode():
        model = UNETLoader.execute(unet_name=diffusion, weight_dtype="default")["MODEL"]
        if text2 is None:
            clip = CLIPLoader.execute(clip_name=text, type=args.family)["CLIP"]
        else:
            clip = DualCLIPLoader.execute(clip_name1=text, clip_name2=text2, type=args.family)[
                "CLIP"
            ]
        vae = VAELoader.execute(vae_name=vae_asset)["VAE"]
        mark("load")
        prompt = "A red fox beside a blue ceramic teapot, detailed photograph, soft morning light"
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        negative = clip.encode_from_tokens_scheduled(
            clip.tokenize("blurry, distorted, low quality")
        )
        if args.family == "flux":
            positive = [[value, {**metadata, "guidance": 3.5}] for value, metadata in positive]
        mark("encode")
        latent = torch.zeros((1, 16, 64, 64) if args.family == "flux" else (1, 16, 3, 24, 40))
        latent = sample.fix_empty_latent_channels(model, latent)
        seed = 459
        result = sample.sample(
            model,
            sample.prepare_noise(latent, seed),
            args.steps,
            1.0 if args.family == "flux" else 6.0,
            "euler",
            "normal",
            positive,
            negative,
            latent,
            seed=seed,
            disable_pbar=True,
        )
        mark("sample")
        images = vae.decode(result).detach().cpu().float().numpy()
        mark("decode")
    if not np.isfinite(images).all() or not torch.isfinite(result).all():
        raise ValueError("Non-finite generated output")
    pixels = np.clip(images * 255.0, 0, 255).astype(np.uint8)
    image_hashes = []
    for index, image in enumerate(pixels.reshape(-1, *pixels.shape[-3:])):
        path = args.output / f"frame-{index:04d}.png"
        Image.fromarray(image).save(path)
        image_hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    receipt = {
        "family": args.family,
        "commit": subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "inference_commit": subprocess.check_output(
            ["git", "-C", str(Path(sd.__file__).resolve().parents[1]), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "inference_source": sd.__file__,
        "torch": torch.__version__,
        "device": str(device),
        "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "files": files,
        "prompt": prompt,
        "seed": seed,
        "steps": args.steps,
        "sampler": "euler",
        "scheduler": "normal",
        "timings_seconds": timings,
        "latent_shape": list(result.shape),
        "image_shape": list(images.shape),
        "image_sha256": image_hashes,
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
