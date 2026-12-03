"""Import, compile and execute the tracked ComfyUI-GGUF Wan workflow."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", type=Path, required=True)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--diffusion", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()

    from dinkster_api.v1 import (
        materialize_image,
        register_inference_types,
        resolve_asset_selection,
        schema_to_wire,
    )
    from dinkster_assets import AssetRef, MountDef, MountTable, register_asset_type
    from dinkster_assets.integrity import digest_file_with_record
    from dinkster_assets.model import AssetResolution
    from dinkster_caches import MemoryLRUCache
    from dinkster_conditioning.clip import CLIPTextEncode
    from dinkster_engine import Engine
    from dinkster_graph import graph_from_wire
    from dinkster_hunyuan.video_latent import EmptyHunyuanLatentVideo
    from dinkster_latent.vae import VAEDecode
    from dinkster_models.model_file_loaders import CLIPLoader, UNETLoader
    from dinkster_models.model_selections import VAELoader
    from dinkster_sampling.standard_sampling import KSampler
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import TypeRegistry, register_core_types
    from dinkster_workers import InProcessWorker

    args.output.mkdir()
    output = args.output.resolve()
    mounts = MountTable(output / "mounts.json")
    mounts.add(MountDef(id="vae", path=args.vae.resolve(strict=True).parent), kind="model/vae")
    mounts.bind_relative_file("model/vae", args.vae.resolve().parent, args.vae.name)
    mounts.write_snapshot()
    os.environ["DINKSTER_MOUNTS_SNAPSHOT"] = str(output / "mounts.json")
    selected_vae = resolve_asset_selection("model/vae", args.vae.name)
    if (
        selected_vae is None
        or isinstance(selected_vae, tuple)
        or selected_vae.local_path() != args.vae.resolve()
    ):
        raise ValueError("VAE selection differs from the requested file")
    resolutions: dict[str, AssetResolution] = {}
    bindings: dict[str, dict[str, object]] = {}

    class Resolver:
        def resolve(self, digest: str) -> Path | None:
            resolution = self.resolve_asset(digest)
            return None if resolution is None else resolution.path

        def resolve_asset(self, digest: str) -> AssetResolution | None:
            return resolutions.get(digest)

    resolver = Resolver()
    for model in (args.diffusion, args.clip, args.vae):
        path = model.resolve(strict=True)
        digest, verification = digest_file_with_record(path)
        resolutions[digest] = AssetResolution(path, verification)
        ref = AssetRef(
            digest=digest,
            name=path.name,
            size=path.stat().st_size,
            media_type="application/octet-stream",
            virtual_path=f"acceptance/{path.name}",
            resolver=resolver,
        )
        if ref.local_path() != path:
            raise ValueError(f"Model binding differs from requested file: {path}")
        bindings[path.name] = ref.to_wire()
    nodes = [
        UNETLoader,
        CLIPLoader,
        VAELoader,
        CLIPTextEncode,
        EmptyHunyuanLatentVideo,
        KSampler,
        VAEDecode,
    ]
    schemas = build_schemas(nodes)
    (output / "catalog.json").write_text(
        json.dumps(
            {"schemaVersion": 2, "nodes": {k: schema_to_wire(v) for k, v in schemas.items()}}
        )
    )
    (output / "bindings.json").write_text(json.dumps(bindings, indent=2) + "\n")
    subprocess.run(
        [
            str(args.node.resolve()),
            "--import",
            "tsx",
            "scripts/import-gguf-workflow.mts",
            str(output / "catalog.json"),
            str(Path(__file__).parent / "data/gguf-wan-workflow.json"),
            str(output / "bindings.json"),
            str(output / "imported.json"),
        ],
        cwd=args.frontend,
        check=True,
    )
    imported = json.loads((output / "imported.json").read_text())
    graph = graph_from_wire(imported["graph"])
    targets = imported["targets"]
    if len(graph.nodes) != 8 or targets != ["n8"]:
        raise ValueError(f"Unexpected imported graph: {len(graph.nodes)} nodes, targets {targets}")
    registry = TypeRegistry()
    register_core_types(registry)
    register_asset_type(registry, resolver)
    register_inference_types(registry)
    if args.prepare_only:
        print("Imported, bound and compiled eight nodes; native graph decoded")
        return

    async def run() -> None:
        import numpy as np
        import torch
        from PIL import Image

        events = []
        worker = InProcessWorker(build_node_types(nodes), registry)
        try:
            engine = Engine(
                schemas=schemas,
                worker=worker,
                registry=registry,
                cache=MemoryLRUCache(),
                on_event=events.append,
            )
            result = await engine.run(graph, targets, cache_enabled=False)
            images = (
                materialize_image(result.outputs["n8"]["IMAGE"].resolve())
                .detach()
                .cpu()
                .float()
                .numpy()
            )
            if images.shape != (9, 192, 320, 3) or not np.isfinite(images).all():
                raise ValueError(f"Unexpected decoded frames: {images.shape}")
            hashes = []
            for index, image in enumerate(np.clip(images * 255, 0, 255).astype(np.uint8)):
                path = output / f"frame-{index:04d}.png"
                Image.fromarray(image).save(path)
                hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            receipt = {
                "bindings": bindings,
                "nodes_commit": subprocess.check_output(
                    ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                    text=True,
                ).strip(),
                "frontend_commit": subprocess.check_output(
                    ["git", "-C", str(args.frontend), "rev-parse", "HEAD"], text=True
                ).strip(),
                "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "image_shape": list(images.shape),
                "image_sha256": hashes,
                "torch": torch.__version__,
                "node_durations_ms": {
                    event.node_id: event.detail["duration_ms"]
                    for event in events
                    if event.kind == "node_finished"
                },
            }
            (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(json.dumps(receipt, indent=2))
        finally:
            await worker.close()

    asyncio.run(run())


if __name__ == "__main__":
    main()
