"""Image and animated-image encoding controls."""

from collections.abc import Mapping

from dinkster_api.v1 import ComboWidget, Formula, Input

from dinkster_pack_helpers.declaration_types import COMBO as _COMBO

_BIT_DEPTHS = {
    "png": ("auto", "8-bit", "16-bit"),
    "avif": ("auto", "8-bit", "10-bit"),
    "exr": ("auto", "16-bit float", "32-bit float"),
}
_COLOR_SPACES = {
    "avif": ("sRGB", "HDR (HLG)", "HDR (PQ)"),
    "exr": ("sRGB", "HDR (HLG)", "linear", "linear ACEScg"),
}
# The names the encoders use for the color space choices.
_ENCODER_COLOR_SPACES = {"HDR (HLG)": "HDR", "HDR (PQ)": "HDR PQ"}


def encoding_rows(leader: str, formats: tuple[str, ...]) -> tuple[Input, ...]:
    """The "color space" and "bit depth" rows of ``formats``, each shown only while
    ``leader`` holds its format. An HDR avif is always 10-bit, so its bit depth
    is not shown. A row's id is its format and name, such as ``avif_bit_depth``."""
    rows: list[Input] = []
    for key in formats:
        chosen = f'{leader} == "{key}"'
        if key in _COLOR_SPACES:
            rows.append(
                Input(
                    f"{key}_color_space",
                    _COMBO,
                    default="sRGB",
                    label="color space",
                    widget=ComboWidget(options=_COLOR_SPACES[key]),
                    visible=Formula(chosen),
                )
            )
        rows.append(
            Input(
                f"{key}_bit_depth",
                _COMBO,
                default="auto",
                label="bit depth",
                widget=ComboWidget(options=_BIT_DEPTHS[key]),
                visible=Formula(
                    f'{chosen} and avif_color_space == "sRGB"' if key == "avif" else chosen
                ),
            )
        )
    return tuple(rows)


def chosen_encoding(file_format: str, rows: Mapping[str, str]) -> tuple[str, str]:
    """The encoder's color space and bit depth from the rows of ``encoding_rows``."""
    color_space = rows.get(f"{file_format}_color_space", "sRGB")
    bit_depth = rows.get(f"{file_format}_bit_depth", "auto")
    if file_format == "avif" and color_space != "sRGB":
        bit_depth = "10-bit"
    if bit_depth == "auto":
        bit_depth = "16-bit float" if file_format == "exr" else "8-bit"
    return _ENCODER_COLOR_SPACES.get(color_space, color_space), bit_depth


def avif_crf(quality: int) -> int:
    """The AV1 crf for a quality: 100 minus it, up to crf's limit of 63.

    Save Image (Advanced) imports its crf as 100 minus crf, so it keeps its crf."""
    return min(63, 100 - quality)
