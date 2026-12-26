"""Stock ComfyUI text encode and KSampler for one Wan text-to-video sample, saved for
sample_managed.py to be compared with.

    python sample_stock.py COMFYUI OUT DIFFUSION UMT5 [--sampler NAME] [--dtype bfloat16]

Run it with the interpreter of the ComfyUI checkout. OUT receives the two prompts' UMT5
states (positive.stock.npy, negative.stock.npy) and the sampled latent (latent.TAG.npy).
A second run with --dtype bfloat16 --tag stock-bfloat16 gives the distance between two
weight precisions of ComfyUI itself, which is the scale a difference from the runtime is
read against: at CFG 5 a few steps already separate the two by several percent.
"""

from __future__ import annotations

import argparse
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("comfyui")
parser.add_argument("out")
parser.add_argument("diffusion")
parser.add_argument("umt5")
parser.add_argument("--shape", type=int, nargs=4, default=[48, 5, 20, 36])
parser.add_argument("--steps", type=int, default=6)
parser.add_argument("--cfg", type=float, default=5.0)
parser.add_argument("--shift", type=float, default=8.0)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--sampler", default="uni_pc")
parser.add_argument("--dtype", default="default")
parser.add_argument("--tag", default="stock")
parser.add_argument("--reserve-vram", type=float, help="GiB ComfyUI leaves unused on the device")
parser.add_argument("--positive", default="a red fox runs through fresh snow at dawn, cinematic")
parser.add_argument("--negative", default="blurry, low quality, static")
args = parser.parse_args()
# ComfyUI parses the command line when it is imported.
sys.argv = sys.argv[:1]
if args.reserve_vram is not None:
    sys.argv += ["--reserve-vram", str(args.reserve_vram)]
sys.path.insert(0, args.comfyui)

import comfy.model_sampling  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)

clip = comfy.sd.load_clip(ckpt_paths=[args.umt5], clip_type=comfy.sd.CLIPType.WAN)
conds = {}
for name in ("positive", "negative"):
    conds[name] = clip.encode_from_tokens_scheduled(clip.tokenize(getattr(args, name)))
    np.save(f"{args.out}/{name}.stock.npy", conds[name][0][0][0].float().cpu().numpy())

options = {} if args.dtype == "default" else {"dtype": getattr(torch, args.dtype)}
model = comfy.sd.load_diffusion_model(args.diffusion, model_options=options)
print("dtype", model.model.get_dtype(), "manual cast", model.model.manual_cast_dtype, flush=True)


class ModelSamplingAdvanced(
    comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST
):
    """What the Model Sampling SD3 node patches in."""


sampling = ModelSamplingAdvanced(model.model.model_config)
sampling.set_parameters(shift=args.shift, multiplier=1000)
model = model.clone()
model.add_object_patch("model_sampling", sampling)

latent = torch.zeros(1, *args.shape)
noise = comfy.sample.prepare_noise(latent, args.seed)
started = time.perf_counter()
samples = comfy.sample.sample(
    model,
    noise,
    args.steps,
    args.cfg,
    args.sampler,
    "simple",
    conds["positive"],
    conds["negative"],
    latent,
    denoise=1.0,
    seed=args.seed,
)
print(
    f"sampled {tuple(samples.shape)} in {time.perf_counter() - started:.2f} s, "
    f"device peak {torch.cuda.max_memory_allocated() >> 20} MiB allocated",
    flush=True,
)
np.save(f"{args.out}/latent.{args.tag}.npy", samples.float().cpu().numpy())
