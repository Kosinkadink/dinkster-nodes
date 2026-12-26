"""Write the workflow benchmark's inputs for the Wan 2.2 TI2V 5B template comparison.

    python prepare_inputs.py MODELS OUT

MODELS is the models folder of the isolated Dinkster installation, holding the three
files of the template under their ComfyUI category folders. OUT receives the ComfyUI API
graph and changed text beside this script, the artifact manifest, the native Dinkster job
requests and the provenance that binds them. Run it with an interpreter that has blake3,
such as the installation's snapshot interpreter.

The native requests are written by hand from the same eleven nodes as the API graph, with
the same node ids, so the benchmark renames no input. K Sampler is submitted as the K
Sampler node, which is the node the native handles run.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "wan22-ti2v-5b-api.json"
CHANGED_TEXT = "changed-text.json"
SEED = 2374
# Comfy-Org/workflow_templates revision whose template the API graph was written from.
TEMPLATE = {
    "template_commit": "e0f557447323530e50be99fc3b2208a275d9ae78",
    "template_path": "templates/video_wan2_2_5B_ti2v.json",
    "template_sha256": "53241db4041f6d181f929281dfe9678a92802a4c10208b7d6230985d8c810b78",
    "exporter": (
        "Written by hand from the template: its eleven executed nodes with their widget "
        "values and links, the bypassed Load Image and its start_image link left out as "
        "the ComfyUI frontend exports a bypassed node, and seed 2374 in place of the "
        "template's random seed."
    ),
}
FILES = {
    "wan2.2_ti2v_5B_fp16.safetensors": "diffusion_models",
    "umt5_xxl_fp8_e4m3fn_scaled.safetensors": "text_encoders",
    "wan2.2_vae.safetensors": "vae",
}
# The Dinkster node that replaces each ComfyUI node, and its output.
NODES = {
    "UNETLoader": ("dinkster.models.unet_loader", "MODEL"),
    "CLIPLoader": ("dinkster.models.load_clip", "CLIP"),
    "VAELoader": ("dinkster.models.vae_loader", "VAE"),
    "ModelSamplingSD3": ("dinkster.models.model_sampling_sd3", "MODEL"),
    "CLIPTextEncode": ("dinkster.conditioning.clip_text_encode", "CONDITIONING"),
    "Wan22ImageToVideoLatent": ("dinkster.wan.wan22_image_to_video_latent", "LATENT"),
    "KSampler": ("dinkster.sampling.k_sampler", "LATENT"),
    "VAEDecode": ("dinkster.latent.vae_decode", "IMAGE"),
    "CreateVideo": ("dinkster.video.create_video", "video"),
    "SaveVideo": ("dinkster.video.save_video", "result"),
}
ORIGIN = (
    "Written by prepare_inputs.py from the ComfyUI API graph: each node as the Dinkster "
    "node that replaces it, with the same node ids, input names and values, model files "
    "by BLAKE3 digest, and K Sampler submitted as K Sampler. Not a frontend compiler export."
)


def json_digest(value: object) -> str:
    # The benchmark's canonical form of a graph.
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def digests(path: Path) -> tuple[str, str]:
    """SHA-256 and BLAKE3 of a file, read once."""
    from blake3 import blake3

    sha, blake = hashlib.sha256(), blake3()
    with path.open("rb") as stream:
        while block := stream.read(1 << 24):
            sha.update(block)
            blake.update(block)
    return sha.hexdigest(), blake.hexdigest()


def native_graph(source: dict, assets: dict[str, dict[str, object]]) -> dict[str, object]:
    nodes: dict[str, object] = {}
    for node_id, node in source.items():
        kind = node["class_type"]
        inputs: dict[str, object] = {}
        for name, value in node["inputs"].items():
            if isinstance(value, list):
                output = NODES[source[value[0]]["class_type"]][1]
                inputs[name] = {"$link": {"node": value[0], "output": output}}
            else:
                inputs[name] = value
        entry: dict[str, object] = {"nodeType": NODES[kind][0], "inputs": inputs}
        if kind == "UNETLoader":
            inputs["unet_name"] = assets[node["inputs"]["unet_name"]]
        elif kind == "CLIPLoader":
            # Load CLIP takes its encoders as an ordered group.
            inputs["encoders.1"] = assets[inputs.pop("clip_name")]
        elif kind == "SaveVideo":
            # The video input is a typed slot and the container a choice; both are stored
            # beside the inputs. The automatic container picks its codec, as the
            # template's automatic codec does.
            entry["slotVariants"] = {"video": "video", "format": inputs.pop("format")}
            del inputs["codec"]
        nodes[node_id] = entry
    return {"nodes": nodes}


def main() -> int:
    models, out = (Path(argument).resolve() for argument in sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    for name in (API, CHANGED_TEXT):
        shutil.copyfile(HERE / name, out / name)
    api_bytes = (out / API).read_bytes()
    source = json.loads(api_bytes)
    artifacts, assets = [], {}
    for name, category in FILES.items():
        path = models / category / name
        sha256, blake = digests(path)
        artifacts.append({"path": str(path), "category": category, "name": name, "sha256": sha256})
        assets[name] = {
            "digest": f"blake3:{blake}",
            "name": name,
            "size": path.stat().st_size,
            "mediaType": "application/octet-stream",
            "virtualPath": "",
        }
    jobs = []
    for index, edits in enumerate([{}, *json.loads((out / CHANGED_TEXT).read_text())]):
        graph = copy.deepcopy(source)
        graph["3"]["inputs"]["seed"] = SEED + index
        for binding, text in edits.items():
            node_id, _, name = binding.rpartition(".")
            graph[node_id]["inputs"][name] = text
        jobs.append(
            {
                "seed": SEED + index,
                "source_graph_sha256": json_digest(graph),
                "request": {"graph": native_graph(graph, assets), "targets": ["58"]},
            }
        )
    api_sha256 = hashlib.sha256(api_bytes).hexdigest()
    native = json.dumps(
        {"api_sha256": api_sha256, "origin": ORIGIN, "jobs": jobs}, indent=1, sort_keys=True
    )
    (out / "native-jobs.json").write_text(native + "\n")
    provenance = {
        **TEMPLATE,
        "api_sha256": api_sha256,
        "native_jobs_sha256": hashlib.sha256((native + "\n").encode()).hexdigest(),
    }
    (out / "artifacts.json").write_text(json.dumps(artifacts, indent=1) + "\n")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
