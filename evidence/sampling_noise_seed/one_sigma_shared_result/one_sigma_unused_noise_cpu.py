"""CPU probe: what the shared sampler hands a node after a one-sigma sampling.

For each library noise scaling, runs the shared guider with one sigma and with two, at two
seeds, and records everything the caller receives: the return value's type, the callback
calls, and whether the result depends on the seed. Then runs the sampling pack's nodes on
the same inputs and records the seed mark they write. The tensor comparisons here are the
probe's own measurement; the nodes make none.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import torch


def main() -> int:
    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()
    from dinkster_inference import model_sampling, samplers
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_sampling import custom_sampling
    from dinkster_sampling.noise import RandomNoise

    class LatentFormat:
        latent_channels = 1
        latent_dimensions = 2
        spacial_downscale_ratio = 8
        temporal_downscale_ratio = 1

        def fix_empty_latent(self, samples: torch.Tensor) -> torch.Tensor:
            return samples

    def scaling(base: type) -> object:
        class Scaling(base):  # type: ignore[misc, valid-type]
            sigma_max = 1.0
            sigma_data = 1.0

        return Scaling()

    class Model(torch.nn.Module):
        def __init__(self, base: type) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))
            self.latent_format = LatentFormat()
            self.model_sampling = scaling(base)

        def get_dtype(self) -> torch.dtype:
            return torch.float32

        def get_writable_model(self, *_args: object) -> None:
            return None

        def get_model_object(self, name: str) -> object:
            return getattr(self, name)

        def memory_required(self, *_args: object, **_kwargs: object) -> int:
            return 0

        def extra_conds(self, **_kwargs: object) -> dict[str, object]:
            return {}

        def scale_latent_inpaint(self, **values: torch.Tensor) -> torch.Tensor:
            return values["latent_image"]

        def process_latent_in(self, samples: torch.Tensor) -> torch.Tensor:
            return samples

        def process_latent_out(self, samples: torch.Tensor) -> torch.Tensor:
            return samples

        def apply_model(
            self, samples: torch.Tensor, _sigma: torch.Tensor, **_kwargs: object
        ) -> torch.Tensor:
            return samples * 0.25

    samples = torch.tensor([[[[2.0, -4.0]]], [[[8.0, 1.0]]]])
    seeds = (7, 41)
    names = ("EPS", "CONST", "COSMOS_RFLOW", "IMG_TO_IMG_FLOW", "IMG_TO_IMG_VELOCITY")
    rows: list[dict[str, Any]] = []
    for name in names:
        patcher = ModelPatcher(
            Model(getattr(model_sampling, name)), torch.device("cpu"), torch.device("cpu")
        )
        patcher.model.current_patcher = patcher
        for sigmas in ([0.5], [0.5, 0.25]):
            shared: list[dict[str, Any]] = []
            marks: list[dict[str, Any]] = []
            for seed in seeds:
                guider = samplers.CFGGuider(patcher)
                guider.set_conds([], [])
                calls: list[int] = []
                noise = torch.randn(samples.shape, generator=torch.Generator().manual_seed(seed))
                result = guider.sample(
                    noise,
                    samples.clone(),
                    samplers.ksampler("euler"),
                    torch.tensor(sigmas),
                    callback=lambda step, x0, x, total, calls=calls: calls.append(step),
                    disable_pbar=True,
                    seed=seed,
                )
                shared.append(
                    {"type": type(result).__name__, "callbacks": len(calls), "value": result}
                )
                for node in ("SamplerCustom", "SamplerCustomAdvanced"):
                    latent = {"samples": samples.clone(), "sampling_noise_seed": 91}
                    if node == "SamplerCustom":
                        out = custom_sampling.SamplerCustom.execute(
                            model=patcher,
                            add_noise=True,
                            noise_seed=seed,
                            cfg=1.0,
                            positive=[],
                            negative=[],
                            sampler=samplers.ksampler("euler"),
                            sigmas=torch.tensor(sigmas),
                            latent_image=latent,
                        )
                    else:
                        guider = samplers.CFGGuider(patcher)
                        guider.set_conds([], [])
                        out = custom_sampling.SamplerCustomAdvanced.execute(
                            noise=RandomNoise.execute(noise_seed=seed)["NOISE"],
                            guider=guider,
                            sampler=samplers.ksampler("euler"),
                            sigmas=torch.tensor(sigmas),
                            latent_image=latent,
                        )
                    marks.append(
                        {
                            "node": node,
                            "seed": seed,
                            "mark": out["output"].get("sampling_noise_seed"),
                            "output_keys": sorted(k for k in out["output"] if k != "samples"),
                            "denoised_is_output": torch.equal(
                                out["denoised_output"]["samples"], out["output"]["samples"]
                            ),
                            "matches_shared": torch.equal(out["output"]["samples"], result),
                        }
                    )
            rows.append(
                {
                    "noise_scaling": name,
                    "sigmas": sigmas,
                    "shared_return_types": sorted({item["type"] for item in shared}),
                    "shared_callback_calls": [item["callbacks"] for item in shared],
                    "result_depends_on_seed": not torch.equal(
                        shared[0]["value"], shared[1]["value"]
                    ),
                    "result_finite": bool(
                        all(torch.isfinite(item["value"]).all() for item in shared)
                    ),
                    "node_marks": marks,
                }
            )
    json.dump({"torch": torch.__version__, "rows": rows}, sys.stdout, indent=1)
    sys.stdout.write("\n")
    for row in rows:
        marks = {item["mark"] for item in row["node_marks"]}
        sys.stderr.write(
            f"{row['noise_scaling']:20} sigmas={row['sigmas']!s:12} "
            f"callbacks={row['shared_callback_calls']} types={row['shared_return_types']} "
            f"seed_dependent={row['result_depends_on_seed']} marks={sorted(marks)}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
