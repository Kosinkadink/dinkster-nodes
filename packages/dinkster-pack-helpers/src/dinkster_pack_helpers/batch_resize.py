"""Shared size, count and transparency matching for media inputs."""

import importlib
from collections.abc import Sequence
from typing import Any, Literal

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    BooleanWidget,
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
ANTIALIAS_HELP = (
    "On: smooth fine patterns when shrinking with bilinear or bicubic. "
    "Off: skip the filter, which can leave jagged edges or stripes."
)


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


def batch_resize_section(
    *,
    latent: bool = False,
    counts: bool = False,
    reference: str = "first",
    fixed_size: bool = False,
    fixed_count: bool = False,
    input_labels: tuple[str, str] | None = None,
    size_key: str = "if_sizes_differ",
) -> Section:
    methods = RESIZE_METHODS[:-1] if latent else (*RESIZE_METHODS, "lanczos (full precision)")
    labels = (
        {
            f"resize to the {reference}": f"resize to the {input_labels[0]}",
            "resize to the last": f"resize to the {input_labels[1]}",
        }
        if input_labels is not None
        else {}
    )
    return Section(
        "advanced",
        label="Advanced",
        collapsed=True,
        rows=(
            Choice(
                size_key,
                label="if sizes differ",
                default=f"resize to the {reference}",
                options=(
                    *(
                        Option(
                            key,
                            label=labels.get(key, ""),
                            rows=(Use("method"), Use("antialias"), Use("fit")),
                        )
                        for key in (
                            f"resize to the {reference}",
                            *(
                                ()
                                if fixed_size
                                else (
                                    *(
                                        ("resize to the last",)
                                        if reference == "first" or input_labels is not None
                                        else ()
                                    ),
                                    "resize to the largest",
                                    "resize to the smallest",
                                )
                            ),
                        )
                    ),
                    Option("stop"),
                ),
                shared=(
                    Input(
                        "method",
                        TypeExpr.concrete(CORE_COMBO),
                        default="auto",
                        widget=ComboWidget(("auto", *methods)),
                        tooltip="auto uses bicubic for a picture and bilinear for a mask.",
                    ),
                    Input(
                        "antialias",
                        TypeExpr.concrete(CORE_BOOLEAN),
                        default=True,
                        tooltip=ANTIALIAS_HELP,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                        disabled=Formula(
                            f"{size_key}.method not in ['auto', 'bilinear', 'bicubic']"
                        ),
                    ),
                    Input(
                        "fit",
                        TypeExpr.concrete(CORE_COMBO),
                        default="fill and crop",
                        widget=ComboWidget(("fill and crop", "stretch")),
                    ),
                ),
            ),
            *((batch_count_input(fixed_count=fixed_count),) if counts else ()),
        ),
    )


def batch_count_input(*, fixed_count: bool = False) -> Input:
    options = (
        ("repeat the last", "cycle")
        if fixed_count
        else ("repeat the last", "stop at the shorter", "cycle")
    )
    return Input(
        "if_counts_differ",
        TypeExpr.concrete(CORE_COMBO),
        label="if counts differ",
        default="repeat the last",
        widget=ComboWidget(options, fit_options=True),
    )


def batch_target_size(
    sizes: Sequence[tuple[int, int]],
    policy: Record | None,
    subject: str,
    *,
    reference: str = "first",
) -> tuple[int, int]:
    """Read height/width pairs; equal-area choices keep their original order."""
    key = policy.key if policy is not None else f"resize to the {reference}"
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
    if key == f"resize to the {reference}":
        return sizes[0]
    if key == "resize to the last":
        return sizes[-1]
    if key == "resize to the largest":
        return max(sizes, key=lambda size: size[0] * size[1])
    if key == "resize to the smallest":
        return min(sizes, key=lambda size: size[0] * size[1])
    raise ValueError("Unknown size policy.")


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
            indexes = [
                index % len(batch) if policy == "cycle" else min(index, len(batch) - 1)
                for index in range(count)
            ]
            matched.append(
                [batch[index] for index in indexes]
                if isinstance(batch, (tuple, list))
                else batch[indexes]
            )
    return matched


def resize_spatial(
    planes: Any, size: tuple[int, int], policy: Record | None = None, *, mask: bool = False
) -> Any:
    """Fit the last two axes without mixing batch, channel or temporal planes."""
    height, width = size
    if planes.shape[-2:] == size:
        return planes
    method = str(policy["method"]) if policy is not None else "auto"
    if method == "auto":
        method = "bilinear" if mask else "bicubic"
    fit = str(policy["fit"]) if policy is not None else "fill and crop"
    antialias = bool(policy.get("antialias", True)) if policy is not None else True
    if fit == "fill and crop":
        old_height, old_width = planes.shape[-2:]
        x = min((old_width - 1) // 2, max(0, round((old_width - old_height * width / height) / 2)))
        y = min((old_height - 1) // 2, max(0, round((old_height - old_width * height / width) / 2)))
        planes = planes[..., y : old_height - y, x : old_width - x]
    shape = planes.shape[:-2]
    if method == "lanczos":
        utils = importlib.import_module("dinkster_inference.utils")
        if mask:
            planes = planes.reshape(-1, 1, *planes.shape[-2:])
        result = utils.common_upscale(planes, width, height, method, "disabled")
    elif method == "lanczos (full precision)":
        if 0 in shape:
            return planes.new_empty((*shape, height, width))
        torch = importlib.import_module("torch")
        np = importlib.import_module("numpy")
        image = importlib.import_module("PIL.Image")
        # Pillow's float planes retain overshoot between passes and do not quantize to bytes.
        source = planes.reshape(-1, *planes.shape[-2:]).detach().float().cpu().numpy()
        resized = np.stack(
            [
                np.asarray(image.fromarray(plane).resize((width, height), image.Resampling.LANCZOS))
                for plane in source
            ]
        )
        result = torch.from_numpy(resized).to(planes)
    else:
        planes = planes.reshape(-1, 1, *planes.shape[-2:])
        torch = importlib.import_module("torch")
        options = (
            {"align_corners": False, "antialias": antialias}
            if method in ("bilinear", "bicubic")
            else {}
        )
        result = torch.nn.functional.interpolate(planes, size=size, mode=method, **options)
    return result.reshape(*shape, height, width)


def match_image_channels(
    images: Sequence[Any],
    *,
    kind: Literal["color", "alpha", "join", "preserve"],
    node: str,
    needs_color: bool = False,
) -> list[Any]:
    """Normalize grey, grey-alpha, RGB and RGBA for the node's operation."""
    for image in images:
        if image.ndim != 4 or image.shape[-1] not in (1, 2, 3, 4):
            raise ValueError(f"{node} takes grey, grey with alpha, RGB or RGBA pictures.")
    if kind == "preserve" and not needs_color:
        return list(images)
    color = kind != "join" or any(image.shape[-1] >= 3 for image in images)
    alpha = kind == "alpha" or (
        kind == "join" and any(image.shape[-1] in (2, 4) for image in images)
    )
    result: list[Any] = []
    for image in images:
        channels = image.shape[-1]
        pixels = image[..., :1] if channels <= 2 else image[..., :3]
        if color and channels <= 2:
            pixels = pixels[..., [0, 0, 0]]
        if alpha or (kind == "preserve" and channels in (2, 4)):
            module = importlib.import_module("torch" if hasattr(image, "new_ones") else "numpy")
            opacity = image[..., -1:] if channels in (2, 4) else module.ones_like(image[..., :1])
            pixels = module.concatenate((pixels, opacity), axis=-1)
        result.append(pixels)
    return result


def composite_output_channels(
    result: Any, background: Any, foreground: Any, *, preserve_foreground_alpha: bool = False
) -> Any:
    """Keep required alpha and expand grey only when either picture is color."""
    indexes = [0, 1, 2] if max(background.shape[-1], foreground.shape[-1]) >= 3 else [0]
    if background.shape[-1] in (2, 4) or (
        preserve_foreground_alpha and foreground.shape[-1] in (2, 4)
    ):
        indexes.append(3)
    return result[..., indexes]


def match_media_sizes(
    batches: Sequence[Any],
    policy: Record | None = None,
    *,
    reference: str = "first",
    target_size: tuple[int, int] | None = None,
) -> list[Any]:
    """Fit BHW masks and BHWC pictures to one target while retaining their kind."""
    subject = "masks" if all(batch.ndim == 3 for batch in batches) else "pictures"
    if target_size is not None and policy is not None:
        if policy.key not in (f"resize to the {reference}", "stop"):
            raise ValueError("The input canvas has a fixed size.")
    size = batch_target_size(
        [
            *([target_size] if target_size is not None else []),
            *((batch.shape[1], batch.shape[2]) for batch in batches),
        ],
        policy,
        subject,
        reference=reference,
    )
    result: list[Any] = []
    for batch in batches:
        numpy = not hasattr(batch, "movedim")
        if numpy:
            torch = importlib.import_module("torch")
            np = importlib.import_module("numpy")
            batch = torch.as_tensor(np.ascontiguousarray(batch))
        mask = batch.ndim == 3
        planes = batch if mask else batch.movedim(-1, 1)
        planes = resize_spatial(planes, size, policy, mask=mask)
        output = planes if mask else planes.movedim(1, -1)
        result.append(output.numpy() if numpy else output)
    return result
