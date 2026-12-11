"""Shared size, count and transparency matching for media inputs."""

import importlib
from collections.abc import Sequence
from typing import Any

from dinkster_api.v1 import (
    CORE_COMBO,
    Choice,
    ComboWidget,
    Formula,
    Input,
    Option,
    Record,
    Rule,
    Section,
    TypeExpr,
    Use,
)

RESIZE_METHODS = ("nearest-exact", "bilinear", "bicubic", "area", "lanczos")


def batch_size_rule(source: str, *, latent: bool = False) -> Rule:
    sizes = f"sizes({source})"
    subject = "'latents'" if latent else f"('masks' if kind({source}) == 'mask' else 'pictures')"
    ending = " latent cells." if latent else "."
    return Rule(
        Formula(
            f"if_sizes_differ != 'stop' or len({sizes}) < 2 or "
            f"all([size == {sizes}[0] for size in {sizes}])"
        ),
        Formula(
            f"'The ' + {subject} + ' differ in size: ' + {sizes}[0] + ' and ' + "
            f"[size for size in {sizes} if size != {sizes}[0]][0] + '{ending}'",
            fallback="The items differ in size.",
        ),
    )


def batch_resize_section(*, latent: bool = False) -> Section:
    methods = RESIZE_METHODS[:-1] if latent else RESIZE_METHODS
    return Section(
        "advanced",
        label="Advanced",
        collapsed=True,
        rows=(
            Choice(
                "if_sizes_differ",
                label="if sizes differ",
                default="resize to the first",
                options=(
                    *(
                        Option(key, rows=(Use("method"), Use("fit")))
                        for key in (
                            "resize to the first",
                            "resize to the largest",
                            "resize to the smallest",
                        )
                    ),
                    Option("stop"),
                ),
                shared=(
                    Input(
                        "method",
                        TypeExpr.concrete(CORE_COMBO),
                        default="bicubic",
                        widget=ComboWidget(methods),
                    ),
                    Input(
                        "fit",
                        TypeExpr.concrete(CORE_COMBO),
                        default="fill and crop",
                        widget=ComboWidget(("fill and crop", "stretch")),
                    ),
                ),
            ),
        ),
    )


def batch_target_size(
    sizes: Sequence[tuple[int, int]], policy: Record | None, subject: str
) -> tuple[int, int]:
    """Read height/width pairs; equal-area choices keep their original order."""
    key = policy.key if policy is not None else "resize to the first"
    if key == "stop":
        first = sizes[0]
        for height, width in sizes[1:]:
            if (height, width) != first:
                ending = " latent cells." if subject == "latents" else "."
                raise ValueError(
                    f"The {subject} differ in size: {first[1]} x {first[0]} "
                    f"and {width} x {height}{ending}"
                )
        return first
    if key == "resize to the first":
        return sizes[0]
    if key == "resize to the largest":
        return max(sizes, key=lambda size: size[0] * size[1])
    if key == "resize to the smallest":
        return min(sizes, key=lambda size: size[0] * size[1])
    raise ValueError("Unknown size policy.")


def batch_resize_options(policy: Record | None) -> tuple[str, str]:
    method = str(policy["method"]) if policy is not None else "bicubic"
    fit = str(policy["fit"]) if policy is not None else "fill and crop"
    return method, "center" if fit == "fill and crop" else "disabled"


def match_batch_counts(
    batches: Sequence[Any], policy: str = "repeat the last", *, count: int | None = None
) -> list[Any]:
    """Pair the batch axis, optionally keeping a destination's fixed count."""
    if policy not in ("repeat the last", "stop at the shorter", "cycle"):
        raise ValueError("Unknown count policy.")
    counts = [len(batch) for batch in batches]
    if count is None:
        count = min(counts) if policy == "stop at the shorter" else max(counts)
    elif policy == "stop at the shorter":
        count = min(count, *counts)
    matched: list[Any] = []
    for batch in batches:
        if len(batch) >= count:
            matched.append(batch[:count])
        elif not len(batch):
            raise ValueError("An empty batch has no frame to repeat.")
        else:
            torch = importlib.import_module("torch")
            indexes = torch.arange(count, device=batch.device)
            indexes = (
                indexes.remainder(len(batch))
                if policy == "cycle"
                else indexes.clamp_max(len(batch) - 1)
            )
            matched.append(batch[indexes])
    return matched


def resize_spatial(
    planes: Any, size: tuple[int, int], policy: Record | None = None, *, mask: bool = False
) -> Any:
    """Fit the last two axes without mixing batch, channel or temporal planes."""
    height, width = size
    if planes.shape[-2:] == size:
        return planes
    method = str(policy["method"]) if policy is not None else "bilinear" if mask else "bicubic"
    fit = str(policy["fit"]) if policy is not None else "fill and crop"
    antialias = bool(policy.get("antialias", True)) if policy is not None else True
    if fit == "fill and crop":
        old_height, old_width = planes.shape[-2:]
        x = max(0, round((old_width - old_height * width / height) / 2))
        y = max(0, round((old_height - old_width * height / width) / 2))
        planes = planes[..., y : old_height - y, x : old_width - x]
    shape = planes.shape[:-2]
    planes = planes.reshape(-1, 1, *planes.shape[-2:])
    if method == "lanczos":
        utils = importlib.import_module("dinkster_inference.utils")
        result = utils.common_upscale(planes, width, height, method, "disabled")
    else:
        torch = importlib.import_module("torch")
        options = (
            {"align_corners": False, "antialias": antialias}
            if method in ("bilinear", "bicubic")
            else {}
        )
        result = torch.nn.functional.interpolate(planes, size=size, mode=method, **options)
    return result.reshape(*shape, height, width)


def match_image_transparency(images: Sequence[Any]) -> list[Any]:
    """Supply solid alpha to RGB pictures paired with RGBA pictures."""
    if not any(image.shape[-1] == 4 for image in images):
        return list(images)
    torch = importlib.import_module("torch")
    return [
        torch.cat((image, torch.ones_like(image[..., :1])), dim=-1)
        if image.shape[-1] == 3
        else image
        for image in images
    ]


def match_media_sizes(batches: Sequence[Any], policy: Record | None = None) -> list[Any]:
    """Fit BHW masks and BHWC pictures to one target while retaining their kind."""
    size = batch_target_size(
        [(batch.shape[1], batch.shape[2]) for batch in batches], policy, "media"
    )
    result: list[Any] = []
    for batch in batches:
        mask = batch.ndim == 3
        planes = batch if mask else batch.movedim(-1, 1)
        planes = resize_spatial(planes, size, policy, mask=mask)
        result.append(planes if mask else planes.movedim(1, -1))
    return result
