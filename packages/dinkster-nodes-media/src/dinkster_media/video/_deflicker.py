"""Multigrid-preconditioned temporal screened Poisson solve."""

import importlib
import math
from typing import Any

from dinkster_api.v1 import report_progress
from dinkster_pack_helpers.batch_resize import match_image_channels
from dinkster_pack_helpers.optical_flow import RaftOpticalFlow

torch = importlib.import_module("torch")
functional = importlib.import_module("torch.nn.functional")
management = importlib.import_module("dinkster_inference.model_management")

RAFT_MAX_PIXELS = 768 * 768
LAPLACIAN = ((0.0, -1.0, 0.0), (-1.0, 4.0, -1.0), (0.0, -1.0, 0.0))


def warp(x: Any, flow: Any, grid: Any, norm: Any) -> Any:
    return functional.grid_sample(
        x,
        torch.addcmul(grid, flow.movedim(1, -1), norm).clamp_(-1, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


def gaussian_blur(x: Any, kernel: Any) -> Any:
    radius = kernel.shape[-1] // 2
    x = functional.conv2d(functional.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel)
    return functional.conv2d(
        functional.pad(x, (0, 0, radius, radius), mode="replicate"), kernel.transpose(-1, -2)
    )


def restrict(x: Any) -> Any:
    return functional.avg_pool2d(functional.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2)), 2)


def residual(op: Any, x: Any, r: Any) -> Any:
    stencil, diag, _ = op
    ax = functional.conv2d(x, stencil, padding=1, groups=x.shape[1]).addcmul_(diag, x)
    return torch.sub(r, ax, out=ax)


def vcycle(ops: Any, r: Any, k: int = 0) -> Any:
    wminv = ops[k][2]
    x = r * wminv
    if k == len(ops) - 1:
        for _ in range(3):
            x.addcmul_(residual(ops[k], x, r), wminv)
        return x
    coarse = vcycle(ops, restrict(residual(ops[k], x, r)), k + 1)
    x += functional.interpolate(coarse, scale_factor=2, mode="nearest")[
        ..., : r.shape[-2], : r.shape[-1]
    ]
    return x.addcmul_(residual(ops[k], x, r), wminv)


def screened_poisson(levels: Any, d: Any, r: Any, iters: int = 100, tol: float = 1e-6) -> Any:
    ops: list[Any] = []
    for i, (stencil, fold) in enumerate(levels):
        if i:
            d = restrict(d)
        diag = fold + d
        ops.append((stencil, diag, diag.add(stencil[0, 0, 1, 1]).reciprocal_().mul_(0.8)))
    x = torch.zeros_like(r)
    p = vcycle(ops, r)
    rz = torch.dot(r.view(-1), p.view(-1))
    stop = rz * tol
    for _ in range(iters):
        if rz <= stop:
            break
        ap = functional.conv2d(p, levels[0][0], padding=1, groups=r.shape[1]).addcmul_(ops[0][1], p)
        alpha = rz / torch.dot(p.view(-1), ap.view(-1))
        x.addcmul_(p, alpha)
        r.addcmul_(ap, alpha, value=-1)
        z = vcycle(ops, r)
        rz, rz_prev = torch.dot(r.view(-1), z.view(-1)), rz
        p = z.addcmul_(p, rz / rz_prev)
    return x


def deflicker(
    optical_flow: Any,
    images: Any,
    strength: float,
    direction: str,
    threshold: float,
    guide: Any = None,
) -> Any:
    if guide is None:
        guide = images
    height, width = images.shape[1:3]
    scale = min(1.0, math.sqrt(RAFT_MAX_PIXELS / (guide.shape[1] * guide.shape[2])))
    fh, fw = round(guide.shape[1] * scale / 8) * 8, round(guide.shape[2] * scale / 8) * 8
    management.load_models_gpu(
        [optical_flow],
        memory_required=3 * 4 * (fh * fw // 64) ** 2 + 36 * 4 * height * width,
    )
    device = optical_flow.load_device
    raft = RaftOpticalFlow(optical_flow.model)
    eye = torch.eye(2, 3, device=device)[None]
    grid = functional.affine_grid(eye, (1, 1, height, width), align_corners=True)
    grid_flow = functional.affine_grid(eye, (1, 1, fh, fw), align_corners=True)
    norm = torch.tensor(
        [2 / (width - 1) * width / fw, 2 / (height - 1) * height / fh], device=device
    )
    norm_flow = torch.tensor([2 / (fw - 1), 2 / (fh - 1)], device=device)
    # Neumann boundaries fold missing neighbours onto the diagonal.
    mu = strength / 4
    levels: list[Any] = []
    size, scale = (height, width), 1.0
    while True:
        stencil = (
            torch.tensor(LAPLACIAN, device=device).mul_(scale).expand(images.shape[-1], 1, 3, 3)
        )
        levels.append(
            (
                stencil,
                functional.conv2d(
                    torch.ones((1, 1, *size), device=device), stencil[:1], padding=1
                ).neg_(),
            )
        )
        if 8 * scale <= mu or min(size) < 32:
            break
        size, scale = ((size[0] + 1) // 2, (size[1] + 1) // 2), scale / 4
    blur = torch.exp(-torch.arange(-6, 7, device=device, dtype=torch.float32).square() / 8)
    blur = (blur / blur.sum()).view(1, 1, 1, -1)

    def guide_frame(t: int, frame: Any) -> Any:
        if guide is not images:
            frame = guide[t].to(device, torch.float32).movedim(-1, 0)[None]
        color = match_image_channels([frame.movedim(1, -1)], kind="color", node="Video deflicker")[
            0
        ].movedim(-1, 1)
        return functional.interpolate(color, size=(fh, fw), mode="area")

    def deflicker_pass(order: range) -> Any:
        prev = images[order[0]].to(device, torch.float32).movedim(-1, 0)[None]
        g_prev = guide_frame(order[0], prev)
        yield order[0], prev
        for t in order[1:]:
            frame = images[t].to(device, torch.float32, copy=True).movedim(-1, 0)[None]
            g = guide_frame(t, frame)
            flow = raft(g[0], g_prev[0])[None]
            lw = (
                warp(g_prev, flow, grid_flow, norm_flow)
                .sub_(g)
                .square_()
                .sum(1, keepdim=True)
                .mul_(-50)
                .exp_()
            )
            lw = functional.interpolate(lw, size=(height, width), mode="bilinear").mul_(strength)
            diff = warp(
                prev,
                functional.interpolate(flow, size=(height, width), mode="bilinear"),
                grid,
                norm,
            ).sub_(frame)
            if threshold > 0:
                lw.mul_(
                    gaussian_blur(torch.linalg.vector_norm(diff, 1, dim=1, keepdim=True), blur)
                    .div_(threshold * diff.shape[1])
                    .square_()
                    .add_(1)
                    .reciprocal_()
                )
            b = diff.mul_(lw)
            prev = frame.add_(screened_poisson(levels, lw.add_(mu), b)).clamp_(0, 1)
            g_prev = g
            yield t, prev

    count = min(images.shape[0], guide.shape[0])
    out = torch.empty(
        images.shape, dtype=management.intermediate_dtype(), device=management.intermediate_device()
    )
    out[count:].copy_(images[count:])
    pinned = management.pin_memory(out, evict_active=False)
    non_blocking = pinned and management.device_supports_non_blocking(device)
    bidirectional = direction == "bidirectional"
    total = count * (2 if bidirectional else 1)
    step = 0
    try:
        for t, frame in deflicker_pass(range(count)):
            out[t].copy_(frame[0].movedim(0, -1), non_blocking=non_blocking)
            step += 1
            report_progress(step, total, text="Video deflicker forward")
        if bidirectional:
            for t, frame in deflicker_pass(range(count)[::-1]):
                mean = (
                    out[t]
                    .to(device, torch.float32, non_blocking=non_blocking)
                    .add_(frame[0].movedim(0, -1))
                    .mul_(0.5)
                )
                out[t].copy_(mean, non_blocking=non_blocking)
                step += 1
                report_progress(step, total, text="Video deflicker backward")
    finally:
        if pinned:
            management.synchronize()
            management.unpin_memory(out)
    return out
