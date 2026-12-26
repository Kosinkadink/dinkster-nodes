"""CPU check of MiniMax H3 reference pruning in an installed Dinkster environment.

Run it with the Python of the environment under test. It prints one JSON document
and exits 0 when the environment behaves as its dinkster-inference version should:

- with the selector module (dinkster-inference 0.1.21 or later), CodecOPSD marks
  the video reference and the installed library packs fewer reference rows, each
  at its dense position;
- without it, CodecOPSD with a video reference stops with the explicit error and
  everything else runs unchanged.

The text encoder and the VAE are stand-ins, so no model weights are loaded and no
GPU is used. This shows that the installed pack and the installed library agree on
pruning. It does not show that a sampled video is right; that needs a GPU run.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("DINKSTER_ACCELERATOR", "cpu")

import hashlib
import json
import math
import sys
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import torch

SELECTOR = "dinkster_inference.ldm.minimax.reference_pruning"
REFUSAL = "The installed dinkster-inference cannot prune MiniMax H3 references"
RATIO = 0.7
PACKAGES = (
    "dinkster",
    "dinkster-api",
    "dinkster-engine",
    "dinkster-inference",
    "dinkster-minimax",
    "dinkster-models",
    "dinkster-pack-helpers",
    "comfy-kitchen",
    "comfy-aimdo",
    "torch",
)


def installed(name: str) -> dict[str, Any]:
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return {"version": None}
    direct = dist.read_text("direct_url.json")
    editable = bool(direct and json.loads(direct).get("dir_info", {}).get("editable"))
    return {"version": dist.version, "editable": editable}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Clip:
    def tokenize(self, prompt: str, **_kwargs: Any) -> str:
        return prompt

    def encode_from_tokens_scheduled(self, tokens: str) -> list[list[object]]:
        return [[tokens, {}]]


class Vae:
    """Deterministic stand-in: 16x spatial and 4x temporal reduction, 24 channels."""

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        count, height, width, _ = pixels.shape
        frames = 1 + (count - 1) // 4
        gray = pixels.to(torch.float32).mean(dim=-1)
        # one latent frame per group of pixel frames, one value per 16x16 pixel block
        picked = gray[torch.linspace(0, count - 1, frames).round().long()]
        coarse = torch.nn.functional.avg_pool2d(picked.unsqueeze(1), 16).squeeze(1)
        scale = torch.linspace(0.5, 2.0, 24).reshape(1, 24, 1, 1, 1)
        return coarse.reshape(1, 1, frames, height // 16, width // 16) * scale


def reference_frames() -> np.ndarray:
    """17 frames of 128x192 with a bright square moving over fixed noise."""
    rng = np.random.default_rng(2374)
    frames = np.repeat(rng.integers(0, 64, (1, 128, 192, 3), dtype=np.uint8), 17, axis=0)
    for index in range(17):
        left = 8 * index
        frames[index, 32:80, left : left + 48] = 255
    return frames


def blocks(optimization: Any, video: Any) -> list[dict[str, Any]]:
    from dinkster_api.v1 import Item, Members
    from dinkster_minimax.minimax_h3_reference import MiniMaxH3ReferenceToVideo

    result: Any = MiniMaxH3ReferenceToVideo.execute(
        clip=Clip(),
        vae=Vae(),
        prompt="check",
        width=192,
        height=128,
        length=17,
        reference_optimization=optimization,
        ref_images=Members((Item("ref_image_0", torch.rand(1, 128, 192, 3)),)),
        ref_videos=Members(() if video is None else (Item("ref_video_0", video),)),
        ref_video_audios=Members(()),
        ref_audios=Members(()),
    )
    return result["positive"][0][1]["minimax_refs"]


def library_check(dense_blocks: list[dict], pruned_blocks: list[dict]) -> dict[str, Any]:
    from dinkster_inference.ldm.minimax import reference_pruning
    from dinkster_inference.ldm.minimax.model import PackedLayout

    video = next(b for b in pruned_blocks if b["kind"].startswith("video"))
    latent = video["latent"]
    total = latent.shape[2] * (latent.shape[3] // 2) * (latent.shape[4] // 2)
    keep = reference_pruning.kept_reference_rows(video)
    expected = math.floor(total * (1.0 - RATIO) + 0.5)
    dense = PackedLayout(10, 5, 8, 12, 12, refs=dense_blocks)
    sparse = PackedLayout(10, 5, 8, 12, 12, refs=pruned_blocks)
    kinds = [kind for _, _, kind in dense.segments]
    reference = [i for i, kind in enumerate(kinds) if kind == "ref_img"]
    # the picture comes first, then the video
    video_segment = reference[1]
    positions_kept = keep is not None
    for i, ((a, b, _), (c, d, _)) in enumerate(zip(dense.segments, sparse.segments, strict=True)):
        rows = dense.position_ids[a:b]
        wanted = rows[keep] if i == video_segment and keep is not None else rows
        positions_kept = positions_kept and torch.equal(sparse.position_ids[c:d], wanted)
    return {
        "reference_latent_shape": list(latent.shape),
        "dense_reference_rows": total,
        "kept_reference_rows": None if keep is None else int(keep.shape[0]),
        "expected_kept_rows": expected,
        "dense_sequence_rows": int(dense.seq_len),
        "pruned_sequence_rows": int(sparse.seq_len),
        "segment_kinds_unchanged": [k for _, _, k in sparse.segments] == kinds,
        "kept_rows_keep_dense_positions": bool(positions_kept),
        "kept_rows_sha256": None
        if keep is None
        else hashlib.sha256(np.asarray(keep.tolist(), dtype="<i4").tobytes()).hexdigest(),
    }


def main() -> int:
    import dinkster_inference
    import dinkster_minimax
    from dinkster_api.v1 import Record, assemble_video

    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "packages": {name: installed(name) for name in PACKAGES},
        "dinkster_minimax_path": str(Path(dinkster_minimax.__file__).parent),
        "dinkster_inference_path": str(Path(next(iter(dinkster_inference.__path__)))),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    selector = find_spec(SELECTOR) is not None
    report["selector_module_present"] = selector
    if selector:
        origin = find_spec(SELECTOR).origin
        report["selector_module_sha256"] = sha256(Path(origin))

    frames = reference_frames()
    images = torch.from_numpy(frames).to(torch.float32) / 255.0
    failures: list[str] = []

    plain = blocks(Record("none", {}), images)
    absent = blocks(None, images)
    zero = blocks(Record("CodecOPSD", {"prune_ratio": 0.0}), images)
    report["off"] = {
        "kinds": [b["kind"] for b in plain],
        "ratio_keys": [
            sum("sparse_prune_ratio" in b for b in group) for group in (plain, absent, zero)
        ],
    }
    if report["off"]["ratio_keys"] != [0, 0, 0]:
        failures.append("a request with pruning off carries a ratio")

    chosen = Record("CodecOPSD", {"prune_ratio": RATIO})
    pictures_only = blocks(chosen, None)
    report["codec_opsd_pictures_only"] = [b.get("sparse_prune_ratio") for b in pictures_only]
    if any(b.get("sparse_prune_ratio") for b in pictures_only):
        failures.append("a picture reference carries a ratio")

    try:
        pruned = blocks(chosen, images)
        from_video = blocks(chosen, assemble_video(frames))
    except ValueError as error:
        report["codec_opsd_video"] = {"refused": str(error)}
        if selector or str(error) != REFUSAL:
            failures.append("unexpected refusal: " + str(error))
    else:
        ratios = [b.get("sparse_prune_ratio") for b in pruned]
        report["codec_opsd_video"] = {
            "ratios_from_images": ratios,
            "ratios_from_video": [b.get("sparse_prune_ratio") for b in from_video],
        }
        if not selector:
            failures.append("pruning was accepted without the selector module")
        elif ratios != [None, RATIO] or report["codec_opsd_video"]["ratios_from_video"] != ratios:
            failures.append("the ratio is not on the video reference only")
        else:
            library = library_check(plain, pruned)
            report["library"] = library
            removed = library["dense_reference_rows"] - library["expected_kept_rows"]
            if library["kept_reference_rows"] != library["expected_kept_rows"]:
                failures.append("the library kept a different number of rows")
            if library["dense_sequence_rows"] - library["pruned_sequence_rows"] != removed:
                failures.append("the packed sequence did not shrink by the pruned rows")
            if not (
                library["segment_kinds_unchanged"] and library["kept_rows_keep_dense_positions"]
            ):
                failures.append("kept rows moved or segments changed")

    report["outcome"] = (
        "pruning works in this environment"
        if selector and not failures
        else "pruning is refused in this environment"
        if not selector and not failures
        else "FAILED"
    )
    report["failures"] = failures
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
