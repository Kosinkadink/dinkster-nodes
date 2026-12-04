"""Shared sizing controls and target selection for nodes that join media."""

from collections.abc import Sequence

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
