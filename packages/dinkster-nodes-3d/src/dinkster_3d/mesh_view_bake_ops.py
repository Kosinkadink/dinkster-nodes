"""Visibility-gated projection of camera images into a mesh UV atlas."""

from __future__ import annotations

import importlib
import math
from typing import Any

from dinkster_api.v1 import report_progress

from .mesh_bake_ops import fill_gutters, rasterize_uv
from .mesh_render_ops import build_bvh, closest_hit, view_camera, view_rays
from .mesh_texture import normalize_uvs

torch = importlib.import_module("torch")
F = importlib.import_module("torch.nn.functional")


def _views_depth(tri: Any, bvh: Any, views: Any, height: int, width: int, tick: Any) -> Any:
    per = max(1, (1 << 22) // (height * width))
    out: list[Any] = []
    for start in range(0, len(views), per):
        rays = [
            view_rays(eye, f, r, u, fov, height, width, oh)
            for eye, f, r, u, fov, oh in views[start : start + per]
        ]
        distance, _, hit = closest_hit(
            torch.cat([ray[0] for ray in rays]), torch.cat([ray[1] for ray in rays]), tri, bvh
        )
        out.append(torch.where(hit, distance, float("inf")).view(-1, height, width))
        tick(len(rays))
    return torch.cat(out)


def _surface_sample(
    view: Any, depth: Any, fx: Any, fy: Any, distance: Any, tolerance: Any, keep: Any
) -> tuple[Any, Any]:
    """Use bicubic only on a clean surface footprint, otherwise gated bilinear taps."""
    height, width, channels = view.shape
    dh, dw = depth.shape
    flat, dflat = view.reshape(-1, channels), depth.reshape(-1)
    kflat = keep.reshape(-1) if keep is not None else None
    x0, y0 = fx.floor(), fy.floor()
    tx, ty = fx - x0, fy - y0
    x0, y0 = x0.long(), y0.long()

    def cubic(t: Any) -> Any:
        a = -0.75
        w0 = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a
        w1 = ((a + 2) * t - (a + 3)) * t * t + 1
        w2 = ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1
        return w0, w1, w2, 1 - w0 - w1 - w2

    cx, cy = cubic(tx), cubic(ty)
    bic = torch.zeros((fx.shape[0], channels), device=view.device)
    lin = torch.zeros_like(bic)
    coverage = torch.zeros_like(fx)
    clean = torch.ones_like(fx, dtype=torch.bool)
    cols: list[tuple[Any, Any]] = []
    for ox in (-1, 0, 1, 2):
        ix = (x0 + ox).clamp(0, width - 1)
        cols.append((ix, ((ix + 0.5) * (dw / width)).long().clamp_(max=dw - 1)))
    for j, oy in enumerate((-1, 0, 1, 2)):
        iy = (y0 + oy).clamp(0, height - 1)
        row = iy * width
        drow = ((iy + 0.5) * (dh / height)).long().clamp_(max=dh - 1) * dw
        for k, (ix, dx) in enumerate(cols):
            same = (dflat[drow + dx] - distance).abs() <= tolerance
            if kflat is not None:
                same &= kflat[row + ix]
            value = flat[row + ix]
            bic.addcmul_((cy[j] * cx[k])[:, None], value)
            clean &= same
            if j in (1, 2) and k in (1, 2):
                weight = (ty if oy else 1 - ty) * (tx if k == 2 else 1 - tx) * same
                lin.addcmul_(weight[:, None], value)
                coverage += weight
    return torch.where(clean[:, None], bic, lin / coverage.clamp_min(1e-6)[:, None]), coverage


def _depth_edges(depth: Any, pixel_size: Any) -> Any:
    edge = ~torch.isfinite(depth)
    jump_y = (depth[:, 1:] - depth[:, :-1]).abs() > 8.0 * torch.maximum(
        pixel_size[:, 1:], pixel_size[:, :-1]
    )
    jump_x = (depth[:, :, 1:] - depth[:, :, :-1]).abs() > 8.0 * torch.maximum(
        pixel_size[:, :, 1:], pixel_size[:, :, :-1]
    )
    edge[:, 1:] |= jump_y
    edge[:, :-1] |= jump_y
    edge[:, :, 1:] |= jump_x
    edge[:, :, :-1] |= jump_x
    return edge


def _background_rim_keep(view: Any, outside: Any, edge: Any, rim: float = 0.012) -> Any:
    height, width, _ = view.shape
    if not bool(outside.any()) or bool(outside.all()):
        return None
    k = 2 * max(1, round(rim * outside.shape[0])) + 1

    def near(mask: Any) -> Any:
        mask = F.max_pool2d(mask[None, None].float(), (k, 1), stride=1, padding=(k // 2, 0))
        mask = F.max_pool2d(mask, (1, k), stride=1, padding=(0, k // 2))
        return F.interpolate(mask, size=(height, width), mode="nearest")[0, 0] > 0

    out = F.interpolate(outside[None, None].float(), size=(height, width), mode="nearest")[0, 0] > 0
    ring = view[near(~outside) & out]
    background = ring.median(0).values
    if float(((ring - background).abs().amax(-1) < 0.1).float().mean()) < 0.75:
        return None
    return ~(near(edge) & ~out & ((view - background).abs().amax(-1) < 0.1))


def _edge_fade(edge: Any, width: int) -> Any:
    expanded = edge[:, None].float()
    acc = torch.zeros_like(expanded)
    for _ in range(width):
        expanded = F.max_pool2d(expanded, 3, stride=1, padding=1)
        acc += 1.0 - expanded
    weight = acc[:, 0] / width
    return weight * weight * (3.0 - 2.0 * weight)


def _fill_vertex_colors(vertices: Any, faces: Any, colors: Any, known: Any) -> tuple[Any, Any]:
    lo = vertices.amin(0)
    q = (
        ((vertices - lo) / (float((vertices.amax(0) - lo).max().clamp_min(1e-9)) * 1e-5))
        .round()
        .long()
    )
    _, group = torch.unique(q, dim=0, return_inverse=True)
    count = int(group.max()) + 1
    n = torch.bincount(group[known], minlength=count).float()
    col = torch.zeros((count, 3), device=vertices.device).index_add_(0, group[known], colors[known])
    col /= n.clamp_min(1.0)[:, None]
    seen = n > 0
    edges = group[faces]
    src = torch.cat([edges[:, 0], edges[:, 1], edges[:, 2], edges[:, 1], edges[:, 2], edges[:, 0]])
    dst = torch.cat([edges[:, 1], edges[:, 2], edges[:, 0], edges[:, 0], edges[:, 1], edges[:, 2]])
    while True:
        keep = ~seen[dst]
        src, dst = src[keep], dst[keep]
        ready = seen[src]
        if not bool(ready.any()):
            break
        s, d = src[ready], dst[ready]
        n = torch.bincount(d, minlength=count).float()
        acc = torch.zeros((count, 3), device=vertices.device).index_add_(0, d, col[s])
        new = n > 0
        col = torch.where(new[:, None], acc / n.clamp_min(1.0)[:, None], col)
        seen |= new
    return col[group], seen[group]


def bake_views(
    vertices: Any,
    faces: Any,
    uv: Any,
    normals: Any,
    base_texture: Any,
    base_colors: Any,
    images: Any,
    masks: Any,
    cameras: Any,
    resolution: int,
    blend_exponent: float,
    chunk: int = 1 << 22,
    depth_res: int = 2048,
) -> tuple[Any, Any]:
    device = vertices.device
    steps, done = 2 * len(cameras) + 2, 0

    def tick(n: int = 1) -> None:
        nonlocal done
        done += n
        report_progress(done, steps)

    uv_normalized = torch.from_numpy(normalize_uvs(uv.cpu().numpy())).to(device)
    face_index, bary, covered = rasterize_uv(faces, uv_normalized, resolution)
    tick()
    fv: Any = faces[face_index[covered]]
    weights: Any = bary[covered][:, :, None]
    del face_index, bary
    positions = (weights * vertices[fv]).sum(1)
    directions = F.normalize((weights * normals[fv]).sum(1), dim=-1, eps=1e-6)
    texel_count = positions.shape[0]
    if base_texture is not None or base_colors is not None:
        if base_texture is not None:
            grid = ((weights * uv[fv]).sum(1) * 2.0 - 1.0).view(1, 1, -1, 2)
            base = F.grid_sample(
                base_texture.permute(2, 0, 1)[None].float(),
                grid,
                mode="bilinear",
                align_corners=False,
                padding_mode="border",
            )[0, :, 0, :].t()
        else:
            base = (weights * base_colors[fv]).sum(1)
        fv = weights = None
    else:
        base = None
        positions = torch.cat([positions, vertices])
        directions = torch.cat([directions, F.normalize(normals, dim=-1, eps=1e-6)])
    count = positions.shape[0]
    numerator = torch.zeros((count, 3), device=device)
    denominator = torch.zeros(count, device=device)
    alpha = torch.zeros(count, device=device)
    confidence = torch.zeros(count, device=device)
    tri = vertices[faces]
    bvh = build_bvh(tri)
    height, width = int(images.shape[1]), int(images.shape[2])
    views = [view_camera(camera, device) for camera in cameras]
    scale = min(1.0, depth_res / max(height, width))
    dh, dw = max(1, round(height * scale)), max(1, round(width * scale))
    depth = _views_depth(tri, bvh, views, dh, dw, tick)
    pixel_size = torch.stack(
        [
            d * (2.0 * math.tan(0.5 * fov) / dh)
            if oh is None
            else torch.full_like(d, 2.0 * oh / dh)
            for d, (_, _, _, _, fov, oh) in zip(depth, views, strict=True)
        ]
    )
    edges = _depth_edges(depth, pixel_size)
    fades = _edge_fade(edges, 12).clamp_min_(1e-3)
    for i, (eye, forward, right, up, fov, ortho_half) in enumerate(views):
        tangent = math.tan(0.5 * fov)
        view = images[i, ..., :3].to(device).float()
        keep = _background_rim_keep(view, ~torch.isfinite(depth[i]), edges[i])
        if masks is not None:
            mask = F.interpolate(
                masks[i][None, None].to(device).float(), size=(height, width), mode="bilinear"
            )
            view = torch.cat([view, mask[0, 0, :, :, None]], dim=-1)
        for start in range(0, count, chunk):
            end = min(start + chunk, count)
            relative = positions[start:end] - eye
            z = relative @ forward
            if ortho_half is None:
                distance = relative.norm(dim=-1)
                gx = (relative @ right) / (z * tangent * width / height)
                gy = (relative @ up) / (z * tangent)
                cosine = -(directions[start:end] * relative).sum(-1) / distance
                pixel = z * (2.0 * tangent / dh)
            else:
                distance = z
                gx = (relative @ right) / (ortho_half * width / height)
                gy = (relative @ up) / ortho_half
                cosine = -(directions[start:end] @ forward)
                pixel = torch.full_like(z, 2.0 * ortho_half / dh)
            selected = ((z > 0) & (gx.abs() < 1.0) & (gy.abs() < 1.0) & (cosine > 0)).nonzero(
                as_tuple=True
            )[0]
            cs = cosine[selected]
            slope = (1.0 - cs.square()).clamp_min(0.0).sqrt() / cs.clamp_min(0.05)
            values, gate = _surface_sample(
                view,
                depth[i],
                (gx[selected] + 1.0) * (0.5 * width) - 0.5,
                (1.0 - gy[selected]) * (0.5 * height) - 0.5,
                distance[selected],
                2.5 * pixel[selected] * (1.0 + slope) + 1e-4 * distance[selected],
                keep,
            )
            if masks is not None:
                gate = gate * values[:, 3].clamp(0.0, 1.0)
            faded = (
                gate
                * F.grid_sample(
                    fades[i][None, None],
                    torch.stack([gx[selected], -gy[selected]], dim=-1).view(1, 1, -1, 2),
                    mode="bilinear",
                    align_corners=False,
                    padding_mode="border",
                )[0, 0, 0]
            )
            weight = faded * cs.pow(blend_exponent)
            index = selected + start
            numerator.index_add_(0, index, weight[:, None] * values[:, :3])
            denominator.index_add_(0, index, weight)
            ramp = ((cs - 0.1) / 0.4).clamp(0.0, 1.0)
            alpha[index] = torch.maximum(alpha[index], gate * ramp * ramp * (3.0 - 2.0 * ramp))
            confidence[index] = torch.maximum(confidence[index], faded * cs)
        tick()
    seen = denominator > 0
    projected = numerator / torch.where(seen, denominator, 1.0)[:, None]
    fill = covered
    if base is not None:
        out = torch.where(seen[:, None], torch.lerp(base, projected, alpha[:, None]), base)
    else:
        colors, known = _fill_vertex_colors(
            vertices, faces, projected[texel_count:], seen[texel_count:]
        )
        out, filled = projected[:texel_count], seen[:texel_count].clone()
        unseen = ~filled
        w = weights[unseen, :, 0] * known[fv[unseen]]
        out[unseen] = (w[:, :, None] * colors[fv[unseen]]).sum(1) / w.sum(
            1, keepdim=True
        ).clamp_min(1e-12)
        filled[unseen] = w.sum(1) > 0
        fill = covered.clone()
        fill[covered] = filled
    texture = torch.zeros((resolution, resolution, 4), device=device)
    texture[covered] = torch.cat([out.clamp(0.0, 1.0), confidence[:texel_count, None]], dim=-1)
    texture = fill_gutters(texture, fill)
    texture[..., 3][covered] = confidence[:texel_count]
    tick()
    return texture[..., :3].contiguous(), texture[..., 3].contiguous()
