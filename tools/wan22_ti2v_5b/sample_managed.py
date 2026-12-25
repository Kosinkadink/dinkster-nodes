"""The runtime's Wan sampler and decoder under one device grant, compared with what
sample_stock.py saved.

    python sample_managed.py OUT DIFFUSION VAE [--sampler NAME] [--device-mib N]

Run it after sample_stock.py with the same arguments, with an interpreter that has the
dinkster-runtime wheel. Sampling starts from ComfyUI's text states, so the sampler is
compared alone. It samples twice (the load, then the loaded model), prints the distance
of each latent from ComfyUI's and the digest of the latent, and decodes both latents.

--device-mib is the device memory every call is granted. Running it at several sizes
shows whether the result depends on where the weights are: the digest must not change.
A grant too small for the call's own working memory is refused by the pool.
"""

from __future__ import annotations

import argparse
import hashlib
import time

import dinkster_runtime as rt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("diffusion")
parser.add_argument("vae")
parser.add_argument("--shape", type=int, nargs=4, default=[48, 5, 20, 36])
parser.add_argument("--steps", type=int, default=6)
parser.add_argument("--cfg", type=float, default=5.0)
parser.add_argument("--shift", type=float, default=8.0)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--sampler", default="uni_pc")
parser.add_argument("--device-mib", type=int, default=14336)
args = parser.parse_args()
budget = args.device_mib << 20
backend = rt.DinksterBackend(budget_gib=budget / 2**30)


def distance(name: str, mine: np.ndarray, stock: np.ndarray) -> None:
    mine, stock = mine.astype(np.float64), stock.astype(np.float64)
    cosine = float((mine * stock).sum() / (np.linalg.norm(mine) * np.linalg.norm(stock)))
    print(
        f"{name}: mean abs {np.abs(mine - stock).mean():.6f} stock std {stock.std():.4f} "
        f"cosine {cosine:.6f}",
        flush=True,
    )


stock = {
    name: np.load(f"{args.out}/{name}.stock.npy") for name in ("positive", "negative", "latent")
}
channels, frames, height, width = args.shape
weights = [{"kind": "wan.diffusion", "path": args.diffusion}]
conditioning = {
    "cfg": args.cfg,
    "positive": {"shape": list(stock["positive"].shape), "dtype": "F32"},
    "negative": {"shape": list(stock["negative"].shape), "dtype": "F32"},
}
sampler = None
latent = np.zeros(0)
for attempt in ("cold", "warm"):
    with rt.managed_grant(
        weights,
        models=[sampler] if sampler else [],
        schedule=(args.steps, args.sampler),
        conditioning=conditioning,
        latent=[1, *args.shape],
    ) as grant:
        grant.assign(backend, budget)
        started = time.perf_counter()
        if sampler is None:
            sampler = rt.DinksterWanSampler(args.diffusion, backends=(backend,), grant=grant)
            grant.loaded(sampler)
        ticks: list[float] = []
        latent = np.asarray(
            sampler.sample(
                memoryview(stock["positive"]),
                memoryview(stock["negative"]),
                channels=channels,
                frames=frames,
                height=height,
                width=width,
                seed=args.seed,
                steps=args.steps,
                cfg=args.cfg,
                shift=args.shift,
                sampler=args.sampler,
                backends=(backend,),
                grant=grant,
                progress=lambda step, total, ticks=ticks: ticks.append(time.perf_counter()),
            )
        )
        step = (ticks[-1] - ticks[0]) / (len(ticks) - 1) if len(ticks) > 1 else float("nan")
        print(
            f"{attempt}: {time.perf_counter() - started:.2f} s, {step:.3f} s a step, "
            f"{sampler.mapped_bytes_by_rank()[0] >> 20} MiB of weights on the device, "
            f"device peak {backend.peak_vmm_bytes >> 20} MiB, "
            f"latent sha256 {hashlib.sha256(latent.tobytes()).hexdigest()[:16]}",
            flush=True,
        )
        distance(f"latent {attempt}", latent, stock["latent"])
np.save(f"{args.out}/latent.managed.npy", latent)
assert sampler is not None
sampler.park_rank(0)

videos = {}
for name in ("stock", "managed"):
    video = np.load(f"{args.out}/latent.{name}.npy")[0]
    weights = [{"kind": "wan.video_decoder", "path": args.vae, "latent": list(video.shape[1:])}]
    with rt.managed_grant(weights) as grant:
        grant.assign(backend, budget)
        vae = rt.DinksterWanVideoVae(backend, args.vae, grant=grant)
        pixels = np.asarray(vae.decode(memoryview(np.ascontiguousarray(video)), grant=grant))
        videos[name] = np.clip((pixels.astype(np.float64) + 1) / 2, 0, 1)
        vae.close()
mse = ((videos["stock"] - videos["managed"]) ** 2).mean()
print(f"decoded video of both latents: PSNR {10 * np.log10(1 / mse):.2f} dB", flush=True)
