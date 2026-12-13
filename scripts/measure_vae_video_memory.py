"""Fresh-process Load Video -> VAE Encode memory and old-code spread measurements.

Preparation smoke (no pretrained checkpoint or GPU):
    CUDA_VISIBLE_DEVICES='' DINKSTER_ACCELERATOR=cpu python scripts/measure_vae_video_memory.py \
        smoke --data-path /absolute/unused/lane/smoke --old-sd /lane/old-sd.py

Final measurements require the owner's integrated nodes/engine head. Example:
    python scripts/measure_vae_video_memory.py measure --data-path /lane/results \
        --video /lane/long-1080p.mkv --model /readonly/sd-vae-ft-mse.safetensors \
        --old-sd /lane/old-sd.py --device cuda --dtype float32 --counts 24 120 600

Run device commands ONLY inside the assigned gpu-claim command. This script does
not claim hardware, download weights, start an engine or change product code.
Use --numerics separately for the unaccepted GPU three-frame spread cell; do not
repeat the accepted CPU pretrained comparison. No numerical tolerance is added.
Old sd.py is the unchanged file at inference commit OLD_COMMIT, obtained with
git show; its digest is checked. Only batch_number=max(...) is replaced in the
forced chunk cells. Old methods execute with the installed sd module's globals.
The old worker's image_input normalization precedes whole materialization.
Load Video and current VAE Encode run through InProcessWorker.invoke. The
observer at node entry rejects worker-side whole materialization/normalization;
it delegates unchanged to the actual VAEEncode method and inherits its schema.
The CPU smoke supplies compact-storage and edited controls for both capabilities.

Host peaks are sampled summed process-tree RSS/PSS, not an exact allocation
trace. RSS double-counts shared pages; PSS avoids that. Short-lived descendants
can escape the sampler. Child ru_maxrss is also reported. Device peaks cover
PyTorch allocations, not total driver/NVML usage. Residency snapshots and
peak-minus-residency estimates are reported separately; they are not disjoint
allocation accounting. Outputs stay resident during the post-encode snapshot.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import importlib.metadata
import itertools
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from types import MethodType
from typing import Any, cast

OLD_COMMIT = "5128f2e6c4551799a72e77375455455ba73af322"
OLD_SHA256 = "8c4ba23e7645486d2587d77e32f9e4fc3417aa88957d83d9fa6f948af8654a65"
MODEL_SHA256 = "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815"
MODEL_BYTES = 334643276


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def old_method(sd: Any, name: str, chunk: int) -> Any:
    source = Path(os.environ["VAE_MEASURE_OLD_SD"])
    if digest(source) != OLD_SHA256:
        raise ValueError("old sd.py does not match the pinned historical source")
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VAE")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    replaced = 0
    if chunk:
        for node in ast.walk(method):
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "batch_number" for t in node.targets)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "max"
            ):
                node.value = ast.Constant(chunk)
                replaced += 1
        if replaced != 1:
            raise ValueError(f"expected one old {name} chunk assignment, got {replaced}")
    namespace = dict(vars(sd))
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
            f"{OLD_COMMIT}-{name}-chunk-{chunk or 'auto'}",
            "exec",
        ),
        namespace,
    )
    return namespace[name]


def worker_execute(
    node: Any,
    registry: Any,
    inputs: dict[str, tuple[str, Any]],
    *,
    variants: dict[str, str] | None = None,
    needed: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Exercise declaration-driven conversion and output wrapping, not execute alone."""
    from dinkster_protocol import Invocation
    from dinkster_schema import elaborate
    from dinkster_workers import InProcessWorker

    schema = node.define_schema()
    effective = elaborate(schema, {k: v for k, (_, v) in inputs.items()}, slot_variants=variants)

    async def invoke() -> dict[str, Any]:
        worker = InProcessWorker({schema.node_type: node}, registry)
        try:
            result = await worker.invoke(
                Invocation(
                    invocation_id="vae-memory",
                    node_id="measurement",
                    node_type=schema.node_type,
                    inputs={k: registry.wrap(t, v) for k, (t, v) in inputs.items()},
                    effective_schema=effective,
                    needed_outputs=needed,
                )
            )
            if result.error is not None:
                raise RuntimeError(f"worker invocation failed: {result.error.message}")
            if result.outputs is None:
                raise RuntimeError("worker invocation returned no outputs")
            return {k: v.resolve() for k, v in result.outputs.items()}
        finally:
            await worker.close()

    return asyncio.run(invoke())


def child(spec: dict[str, Any], output: Path) -> None:
    # All state paths are set before importing first-party or inference modules.
    import numpy as np
    import psutil
    import torch
    from dinkster_api.v1 import (
        ASSET_TYPE,
        IMAGE_TYPE,
        VAE_TYPE,
        initialize_inference_process,
        materialize_image,
    )
    from dinkster_assets import MountDef, MountTable
    from dinkster_inference_wire import register_inference_types
    from dinkster_latent.vae import VAEDecode, VAEEncode
    from dinkster_schema.reporting import use_reporter
    from dinkster_values import (
        TypeRegistry,
        edited_image_from_array,
        image_input,
        is_edited_image,
        register_core_types,
    )
    from dinkster_values.storage import image_storage_input, storage_dtype
    from dinkster_video.video_load import LoadVideo

    torch.manual_seed(2492)
    torch.set_num_threads(spec["threads"])
    initialize_inference_process()
    from dinkster_inference import model_management, sd

    registry = TypeRegistry()
    register_core_types(registry)
    register_inference_types(registry)

    device = torch.device(spec["device"])
    dtype = getattr(torch, spec["dtype"])
    if spec["smoke"]:
        vae = sd.VAE(
            sd={},
            device=device,
            dtype=dtype,
            config={
                "params": {
                    "embed_dim": 4,
                    "ddconfig": {
                        "double_z": True,
                        "z_channels": 4,
                        "resolution": 16,
                        "in_channels": 3,
                        "out_ch": 3,
                        "ch": 32,
                        "ch_mult": [1, 2],
                        "num_res_blocks": 1,
                        "attn_resolutions": [],
                        "dropout": 0.0,
                    },
                }
            },
        )
        generator = torch.Generator().manual_seed(2492)
        with torch.no_grad():
            for name, parameter in cast(Any, vae.first_stage_model).named_parameters():
                if parameter.ndim == 1 and name.endswith("weight"):
                    parameter.fill_(1)
                else:
                    parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.02)
    else:
        from safetensors.torch import load_file

        vae = sd.VAE(sd=load_file(spec["model"]), device=device, dtype=dtype)
    if not vae.encode_independent_images:
        raise ValueError("measurement requires an explicitly eligible independent-picture VAE")

    events: list[dict[str, Any]] = []
    tiled_calls: list[dict[str, Any]] = []
    for name in (
        "encode_tiled",
        "decode_tiled",
        "encode_tiled_",
        "decode_tiled_",
        "encode_tiled_3d",
        "decode_tiled_3d",
        "encode_tiled_1d",
        "decode_tiled_1d",
        "_encode_tiled_owned",
        "_decode_tiled_owned",
    ):
        if not hasattr(vae, name):
            continue
        original = getattr(vae, name)

        def tiled(*args: Any, _name: str = name, _fn: Any = original, **kwargs: Any) -> Any:
            tiled_calls.append({"method": _name, "settings": kwargs})
            return _fn(*args, **kwargs)

        setattr(vae, name, tiled)
    if spec["mode"] == "old":
        vae.encode = MethodType(old_method(sd, "encode", spec["chunk"]), vae)
        vae.decode = MethodType(old_method(sd, "decode", spec["decode_chunk"]), vae)

    encode_inputs: dict[str, int] = {}
    encode_method = vae.encode

    def measured_encode(pixel_samples: Any, **kwargs: Any) -> Any:
        descriptor = json.dumps(
            {"shape": list(pixel_samples.shape), "dtype": str(pixel_samples.dtype)}
        )
        encode_inputs[descriptor] = encode_inputs.get(descriptor, 0) + 1
        return encode_method(pixel_samples, **kwargs)

    vae.encode = measured_encode

    bounded_inputs: list[dict[str, Any]] = []
    expected_pixels: Any = None

    class ObservedVAEEncode(VAEEncode):
        @classmethod
        def execute(cls, *, vae: Any, pixels: object, **kwargs: Any) -> Any:
            before_edit, after_edit = is_edited_image(expected_pixels), is_edited_image(pixels)
            before_dtype = None if before_edit else storage_dtype(expected_pixels)
            after_dtype = None if after_edit else storage_dtype(pixels)
            preserved = (before_edit == after_edit) and (before_dtype == after_dtype)
            bounded_inputs.append(
                {
                    "source_type": type(expected_pixels).__name__,
                    "node_input_type": type(pixels).__name__,
                    "source_edited": before_edit,
                    "node_input_edited": after_edit,
                    "source_storage_dtype": before_dtype,
                    "node_input_storage_dtype": after_dtype,
                    "preserved_without_whole_conversion": preserved,
                }
            )
            write_json(output / "bounded-inputs.json", bounded_inputs)
            if not preserved:
                raise ValueError(
                    "worker materialized or normalized the whole VAE input before execution"
                )
            return VAEEncode.execute(vae=vae, pixels=pixels, **kwargs)

    def load_frames(count: int) -> dict[str, Any]:
        loaded = worker_execute(
            LoadVideo,
            registry,
            {"file": (ASSET_TYPE, asset), "frames.frame_count": ("INT", count)},
            variants={
                "frames": "on",
                "frames.pick": "every-nth",
                "frames.fit_to": "nothing",
                "frames.load_as": "images",
            },
            needed=("frames.images", "frames.frame_count", "frames.fps"),
        )
        return {key.removeprefix("frames."): value for key, value in loaded.items()}

    def fixed_encode(source: Any) -> Any:
        nonlocal expected_pixels
        expected_pixels = source
        return worker_execute(
            ObservedVAEEncode,
            registry,
            {"vae": (VAE_TYPE, vae), "pixels": (IMAGE_TYPE, source)},
            needed=("LATENT",),
        )["LATENT"]

    def snapshot() -> dict[str, Any]:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        memory = psutil.Process().memory_full_info()
        result: dict[str, Any] = {"rss_bytes": memory.rss, "pss_bytes": getattr(memory, "pss", 0)}
        if device.type == "cuda":
            result.update(
                allocated_bytes=torch.cuda.memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            )
        return result

    def phase(name: str) -> dict[str, Any]:
        value = snapshot()
        write_json(output / "phase.json", {"name": name, "snapshot": value})
        return value

    constructed = snapshot()
    model_management.load_models_gpu([vae.patcher])
    resident = phase("model_resident")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    table = MountTable(output / "mounts.json", index_root=output / "index")
    table.add(MountDef(id="clip", path=Path(spec["video"]).parent), kind="media/video")
    table.scan("clip")
    asset = table.bind_name(Path(spec["video"]).name, "media/video")
    started = time.monotonic()
    phase("loading_video")
    frames = load_frames(spec["count"])
    if frames["frame_count"] != spec["count"]:
        raise ValueError(f"requested {spec['count']} frames, got {frames['frame_count']}")
    pixels = frames["images"]
    loaded_snapshot = phase("loaded")
    if spec["mode"] == "old":
        # The old worker normalized IMAGE inputs before the node materialized them.
        phase("whole_materializing")
        pixels = materialize_image(image_input(pixels))
        materialized = phase("whole_materialized")
    else:
        materialized = None

    def capture(name: str, data: Any, blob: Any) -> None:
        if name == "log":
            events.append(dict(data))

    phase("encoding")
    with use_reporter(capture), torch.inference_mode():
        if spec["mode"] == "old":
            from dinkster_pack_helpers.latent_scale import encoded_latent

            latent = encoded_latent(vae.encode(pixels), vae)
        else:
            latent = fixed_encode(pixels)
    elapsed = time.monotonic() - started
    encoded = phase("encoded_output_resident")
    samples = cast(Any, latent)["samples"]
    if samples.shape[0] != spec["count"]:
        raise ValueError("output does not contain one latent per requested picture")
    np.save(output / "latent.npy", samples.detach().cpu().numpy())
    numerical: dict[str, Any] = {}
    if spec["numerics"]:
        with torch.inference_mode(), use_reporter(capture):
            if spec["mode"] == "old":
                decoded = vae.decode(samples)
            else:
                decoded = torch.cat(
                    [
                        cast(Any, VAEDecode.execute(vae=vae, samples={"samples": part[None]}))[
                            "IMAGE"
                        ]
                        for part in samples
                    ]
                )
                repeat = fixed_encode(pixels)["samples"]
                prefix = fixed_encode(load_frames(1)["images"])["samples"]
                numerical.update(
                    repeat_exact=torch.equal(samples, repeat),
                    prefix_exact=torch.equal(samples[:1], prefix),
                )
            np.save(output / "decoded.npy", decoded.detach().cpu().numpy())
    if spec["smoke"] and spec["mode"] == "fixed":
        # Both controls stay small and outside the encode measurement phases.
        storage = image_storage_input(frames["images"])
        storage_result = fixed_encode(storage)["samples"]
        if not torch.equal(samples, storage_result):
            raise ValueError("compact-storage worker input changes the fixed output")
        edited_result = fixed_encode(edited_image_from_array(storage))["samples"]
        if not torch.equal(samples, edited_result):
            raise ValueError("edited worker input changes the fixed output")
    final = phase("finished")
    output_bytes = samples.numel() * samples.element_size()
    result = {
        "spec": spec,
        "constructed": constructed,
        "model_resident": resident,
        "loaded": loaded_snapshot,
        "whole_materialized": materialized,
        "encoded_output_resident": encoded,
        "finished": final,
        "encode_seconds": elapsed,
        "output_shape": list(samples.shape),
        "output_dtype": str(samples.dtype),
        "output_device": str(samples.device),
        "output_bytes": output_bytes,
        "model_parameter_bytes": sum(
            p.numel() * p.element_size() for p in cast(Any, vae.first_stage_model).parameters()
        ),
        "runtime": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "device": str(device),
            "model_dtype": str(vae.vae_dtype),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "source_frames_type": type(frames["images"]).__name__,
        "worker_boundary": "InProcessWorker.invoke",
        "bounded_inputs": bounded_inputs,
        "encode_input_descriptors_and_call_counts": encode_inputs,
        "fps": frames["fps"],
        "tiled_calls": tiled_calls,
        "log_events": events,
        "canonical_fallback_free": not tiled_calls,
        "numerical": numerical,
        "child_ru_maxrss_bytes": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            if sys.platform == "linux"
            else None
        ),
    }
    if device.type == "cuda":
        result["device_encode_peak_above_model_allocated_bytes"] = (
            encoded["peak_allocated_bytes"] - resident["allocated_bytes"]
        )
        result["device_encode_peak_above_model_reserved_bytes"] = (
            encoded["peak_reserved_bytes"] - resident["reserved_bytes"]
        )
    write_json(output / "result.json", result)


def run_cell(spec: dict[str, Any], output: Path, timeout: float) -> dict[str, Any]:
    import psutil

    output.mkdir()
    home = output / "home"
    home.mkdir()
    (home / "model-settings.json").write_text('{"version":1,"locations":{}}\n')
    env = dict(os.environ)
    env.update(
        DINKSTER_HOME=str(home),
        XDG_DATA_HOME=str(output / "registry"),
        DINKSTER_DATA_PATH=str(output / "data"),
        DINKSTER_ASSET_VAULT=str(output / "vault"),
        DINKSTER_PACK_SCRATCH=str(output / "scratch"),
        VAE_MEASURE_OLD_SD=spec["old_sd"],
    )
    write_json(output / "spec.json", spec)
    peaks: dict[str, dict[str, int]] = {}
    deadline = time.monotonic() + timeout
    started = time.monotonic()
    with (output / "process.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "_child", str(output)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        root = psutil.Process(process.pid)
        timed_out = False
        while process.poll() is None:
            phase = "startup"
            if (output / "phase.json").exists():
                try:
                    phase = json.loads((output / "phase.json").read_text())["name"]
                except json.JSONDecodeError:
                    pass
            rss = pss = 0
            try:
                descendants = [root, *root.children(recursive=True)]
            except psutil.NoSuchProcess:
                descendants = []
            for item in descendants:
                try:
                    info = item.memory_full_info()
                    rss += info.rss
                    pss += getattr(info, "pss", 0)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            for key in ("all", phase):
                peak = peaks.setdefault(key, {"rss_bytes": 0, "pss_bytes": 0})
                peak["rss_bytes"] = max(peak["rss_bytes"], rss)
                peak["pss_bytes"] = max(peak["pss_bytes"], pss)
            if time.monotonic() > deadline:
                process.terminate()
                timed_out = True
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                break
            time.sleep(0.02)
        process.wait()
    result_path = output / "result.json"
    result: dict[str, Any] = (
        json.loads(result_path.read_text()) if result_path.exists() else {"spec": spec}
    )
    result.update(
        exit_code=process.returncode,
        timed_out=timed_out,
        process_seconds=time.monotonic() - started,
        sampled_process_tree_peaks=peaks,
        sample_interval_seconds=0.02,
    )
    pipeline_phases = (
        "loading_video",
        "loaded",
        "whole_materializing",
        "whole_materialized",
        "encoding",
    )
    result["sampled_pipeline_peak"] = {
        key: max((peaks.get(p, {}).get(key, 0) for p in pipeline_phases), default=0)
        for key in ("rss_bytes", "pss_bytes")
    }
    if "model_resident" in result:
        cpu_output = result["output_bytes"] if result["output_device"] == "cpu" else 0
        result["host_input_and_scratch_above_model_and_output_estimate"] = {
            key: max(0, peak - result["model_resident"][key] - cpu_output)
            for key, peak in result["sampled_pipeline_peak"].items()
        }
    write_json(output / "result.json", result)
    if process.returncode or timed_out:
        raise RuntimeError(f"cell failed: {output}; see process.log and result.json")
    return result


def metrics(
    left: Path, right: Path, *, decoded: bool = False, prefix: bool = False
) -> dict[str, Any]:
    import numpy as np

    a, b = (np.load(path, mmap_mode="r") for path in (left, right))
    if prefix:
        b = b[: a.shape[0]]
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    maximum = relative = 0.0
    changed = flips = code_max = 0
    for x, y in zip(a, b, strict=True):
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite output cannot pass a numerical comparison")
        delta = np.abs(x.astype(np.float64) - y.astype(np.float64))
        maximum = max(maximum, float(delta.max()))
        relative = max(relative, float((delta / np.maximum(np.abs(y), 1e-38)).max()))
        changed += int(np.count_nonzero(x != y))
        if decoded:
            codes = np.abs(np.floor(x * 255 + 0.5) - np.floor(y * 255 + 0.5))
            flips += int(np.count_nonzero(codes))
            code_max = max(code_max, int(codes.max()))
    result = {"max_absolute": maximum, "max_relative_to_right": relative, "changed": changed}
    if decoded:
        result.update(rounded_channel_flips=flips, max_rounded_code_difference=code_max)
    return result


def smoke_video(path: Path) -> None:
    import av
    import numpy as np

    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=30)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "bgr0"
        y, x = np.indices((24, 32))
        for frame in range(5):
            pixels = np.stack(
                [
                    (x * 7 + frame * 13) % 256,
                    (y * 9 + frame * 17) % 256,
                    (x * 3 + y * 5 + frame * 19) % 256,
                ],
                axis=-1,
            ).astype(np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("_child", help=argparse.SUPPRESS)
    worker.add_argument("output", type=Path)
    for command in ("smoke", "measure"):
        p = sub.add_parser(command)
        p.add_argument(
            "--data-path", type=Path, required=True, help="unused output directory in lane"
        )
        p.add_argument("--old-sd", type=Path, required=True)
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--timeout", type=float, default=7200, help="seconds per fresh child")
        if command == "measure":
            p.add_argument("--video", type=Path, required=True)
            p.add_argument("--model", type=Path, required=True)
            p.add_argument("--device", choices=("cpu", "cuda"), required=True)
            p.add_argument("--dtype", choices=("float32", "float16"), default="float32")
            p.add_argument("--counts", type=int, nargs="+", default=[24, 120, 600])
            p.add_argument(
                "--numerics", action="store_true", help="also run the 3-frame old spread grid"
            )
    args = parser.parse_args()
    if args.command == "_child":
        child(json.loads((args.output / "spec.json").read_text()), args.output)
        return
    smoke = args.command == "smoke"
    if (smoke or args.device == "cpu") and (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("DINKSTER_ACCELERATOR") != "cpu"
    ):
        parser.error("CPU runs require CUDA_VISIBLE_DEVICES='' and DINKSTER_ACCELERATOR=cpu")
    if (
        not smoke
        and args.device == "cuda"
        and (
            not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-66e690fe")
            or os.environ.get("DINKSTER_ACCELERATOR") == "cpu"
        )
    ):
        parser.error("device runs require the RipperPC GPU2 claim's UUID visibility")
    if args.threads < 1 or args.timeout <= 0 or (not smoke and min(args.counts) < 1):
        parser.error("threads, timeout and counts must be positive")
    old_sd = args.old_sd.resolve(strict=True)
    if digest(old_sd) != OLD_SHA256:
        parser.error("--old-sd digest does not match pinned historical source")
    model = None if smoke else args.model.resolve(strict=True)
    if model and (model.stat().st_size != MODEL_BYTES or digest(model) != MODEL_SHA256):
        parser.error("checkpoint size/SHA256 differs from official reference")
    output = args.data_path.resolve()
    output.mkdir()  # Refuse reuse rather than overwriting an earlier measurement.
    video = output / "smoke.mkv" if smoke else args.video.resolve(strict=True)
    if smoke:
        smoke_video(video)
    import av

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        dimensions = [stream.width, stream.height]
    if not smoke and dimensions != [1920, 1080]:
        parser.error(f"criterion 3 requires 1920x1080, got {dimensions}")
    versions = {}
    for name in (
        "dinkster",
        "dinkster-api",
        "dinkster-engine",
        "dinkster-supervisor",
        "dinkster-inference",
        "torch",
        "av",
        "numpy",
        "psutil",
    ):
        dist = importlib.metadata.distribution(name)
        versions[name] = {"version": dist.version, "direct_url": dist.read_text("direct_url.json")}
    report: dict[str, Any] = {
        "purpose": "CPU wiring only, not acceptance" if smoke else "criterion 3 measurement",
        "nodes_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "nodes_dirty": subprocess.check_output(["git", "status", "--porcelain"], text=True),
        "script_sha256": digest(Path(__file__)),
        "versions": versions,
        "video": {
            "path": str(video),
            "sha256": digest(video),
            "bytes": video.stat().st_size,
            "dimensions": dimensions,
        },
        "model": {"path": str(model), "sha256": digest(model)} if model else {"seeded_tiny": 2492},
        "old_source": {"commit": OLD_COMMIT, "sha256": digest(old_sd)},
        "cells": {},
    }
    base = {
        "video": str(video),
        "model": str(model),
        "old_sd": str(old_sd),
        "smoke": smoke,
        "threads": args.threads,
        "device": "cpu" if smoke else args.device,
        "dtype": "float32" if smoke else args.dtype,
        "numerics": False,
        "chunk": 0,
        "decode_chunk": 0,
    }
    for count in [3, 5] if smoke else args.counts:
        for mode in ("old", "fixed"):
            name = f"{mode}-{count}"
            report["cells"][name] = run_cell(
                {**base, "mode": mode, "count": count}, output / name, args.timeout
            )
            write_json(output / "report.json", report)
    report["memory_cell_latent_comparisons"] = {
        str(count): metrics(
            output / f"fixed-{count}/latent.npy", output / f"old-{count}/latent.npy"
        )
        for count in ([3, 5] if smoke else args.counts)
    }
    counts = sorted(set([3, 5] if smoke else args.counts))
    report["fixed_length_prefix_exact"] = {
        f"{a}:{b}": metrics(
            output / f"fixed-{a}/latent.npy", output / f"fixed-{b}/latent.npy", prefix=True
        )["changed"]
        == 0
        for a, b in itertools.combinations(counts, 2)
    }
    # The spread grid runs separately from the memory cells, so output decoding
    # and comparison allocations cannot inflate the encode memory measurements.
    if smoke or args.numerics:
        names = []
        for encode, decode in itertools.product((1, 2, 3), repeat=2):
            name = f"spread-old-{encode}-{decode}"
            names.append(name)
            report["cells"][name] = run_cell(
                {
                    **base,
                    "mode": "old",
                    "count": 3,
                    "chunk": encode,
                    "decode_chunk": decode,
                    "numerics": True,
                },
                output / name,
                args.timeout,
            )
            write_json(output / "report.json", report)
        fixed = "spread-fixed"
        report["cells"][fixed] = run_cell(
            {**base, "mode": "fixed", "count": 3, "numerics": True}, output / fixed, args.timeout
        )
        spread: dict[str, Any] = {}
        for filename, decoded, keys in (
            ("latent.npy", False, ("max_absolute",)),
            (
                "decoded.npy",
                True,
                ("max_absolute", "rounded_channel_flips", "max_rounded_code_difference"),
            ),
        ):
            pairs = {
                f"{a}:{b}": metrics(output / a / filename, output / b / filename, decoded=decoded)
                for a, b in itertools.combinations(names, 2)
            }
            baseline = {key: max(row[key] for row in pairs.values()) for key in keys}
            comparisons = {
                name: metrics(output / fixed / filename, output / name / filename, decoded=decoded)
                for name in names
            }
            spread[filename] = {
                "old_pairs": pairs,
                "old_maximum_pairwise_spread": baseline,
                "fixed_vs_old": comparisons,
                "within_spread": all(
                    row[key] <= baseline[key] for row in comparisons.values() for key in keys
                ),
            }
        fallback_free = all(c["canonical_fallback_free"] for c in report["cells"].values())
        exact = report["cells"][fixed]["numerical"]
        report["spread"] = spread
        report["canonical_pass"] = (
            fallback_free
            and all(exact.values())
            and all(report["fixed_length_prefix_exact"].values())
            and all(s["within_spread"] for s in spread.values())
        )
        report["recovery_results_are_separate"] = not fallback_free
    write_json(output / "report.json", report)
    print(output / "report.json")
    if report.get("canonical_pass") is False:
        raise SystemExit("canonical comparison did not pass; inspect report, do not relax bounds")


if __name__ == "__main__":
    main()
