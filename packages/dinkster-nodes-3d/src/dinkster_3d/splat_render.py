"""Native Gaussian splat image and turntable rendering."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    COLOR_TYPE,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    IMAGE_TYPE,
    LOAD3D_CAMERA_TYPE,
    MASK_TYPE,
    SPLAT_TYPE,
    ColorWidget,
    ComboOption,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    materialize_splat,
    report_progress,
    with_identity_replacement,
)

from .camera_rig import camera_list, rotate_camera


class RenderSplat(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.3d.render_splat",
            display_name="Render Splat",
            category="3d/splat",
            search_terms=("splat to image", "render splat", "gaussian turntable"),
            description=(
                "Render a gaussian splat as an image with an anisotropic EWA rasterizer "
                "(oriented elliptical splats, antialiased, depth-sorted front-to-back). "
                "The camera comes from a camera_info input (Load / Preview 3D, or a Create "
                "Camera Info node); leave it empty to auto-frame the splat. Set frames "
                "greater than 1 for a turntable batch of images to feed a Video node."
            ),
            body=(
                Input("splat", TypeExpr.concrete(SPLAT_TYPE)),
                Input(
                    "width",
                    TypeExpr.concrete(CORE_INT),
                    default=1024,
                    widget=NumberWidget(min=64, max=2048, step=8),
                ),
                Input(
                    "height",
                    TypeExpr.concrete(CORE_INT),
                    default=1024,
                    widget=NumberWidget(min=64, max=2048, step=8),
                ),
                Input(
                    "frames",
                    TypeExpr.concrete(CORE_INT),
                    default=1,
                    widget=NumberWidget(min=-240, max=240),
                    tooltip=(
                        "-1, 0, 1 = single still image; >1 = turntable, the camera orbits over a "
                        "full 360 turn (works with any camera_info). Negative value orbits "
                        "the other way."
                    ),
                ),
                Input(
                    "sharpen",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=2.0,
                    widget=NumberWidget(min=1.0, max=8.0, step=0.5),
                    tooltip=(
                        "Sharpen overlapping splats: 1.0 = physically-correct blend; higher biases "
                        "each pixel toward its dominant (nearest) splat for crisper texture, "
                        "without shrinking splats or opening gaps. Non-physical above 1."
                    ),
                ),
                Input(
                    "render_style",
                    TypeExpr.concrete(CORE_COMBO),
                    default="color",
                    widget=ComboWidget(
                        tuple(
                            ComboOption(mode, mode) for mode in ("color", "clay", "depth", "normal")
                        )
                    ),
                    tooltip=(
                        "What the image output shows: color, clay (neutral-albedo shaded), "
                        "depth (near=bright), normal (OpenGL normal map)."
                    ),
                ),
                Input(
                    "background",
                    TypeExpr.concrete(COLOR_TYPE),
                    default="#000000",
                    widget=ColorWidget(),
                ),
                Input(
                    "bg_image",
                    TypeExpr.concrete(IMAGE_TYPE),
                    required=False,
                    tooltip=(
                        "Optional background plate composited behind the splat (overrides the "
                        "solid background color). Resized to the render size; a batch is used "
                        "per frame, "
                        "a single image for all. color/clay only."
                    ),
                ),
                Input(
                    "camera_info",
                    TypeExpr.concrete(LOAD3D_CAMERA_TYPE),
                    required=False,
                    tooltip=(
                        "Camera to render from - a Load3D / Preview3D camera or a Create Camera "
                        "Info node. If empty, the splat is auto-framed from a default 3/4 view."
                    ),
                ),
                Section(
                    "advanced",
                    label="Appearance",
                    collapsed=True,
                    rows=(
                        Input(
                            "splat_scale",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=1.0,
                            widget=NumberWidget(min=0.1, max=5.0, step=0.05),
                            tooltip=(
                                "Multiplier on each splat's projected footprint (lower = crisper "
                                "points, "
                                "higher = softer/fuller surface)."
                            ),
                        ),
                        Input(
                            "headlight_shading",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.0,
                            widget=NumberWidget(min=0.0, max=3.0, step=0.05),
                            tooltip=(
                                "Diffuse shading from a light at the camera (headlight), using the "
                                "splat "
                                "surfel normals: darkens surfaces that turn away from view to "
                                "reveal "
                                "form/curvature. 0 = flat albedo, 1 = strongest shading."
                            ),
                        ),
                        Input(
                            "opacity_threshold",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.0,
                            widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                            tooltip="Cull gaussians with opacity below this (removes faint "
                            "floaters).",
                        ),
                    ),
                ),
                Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE), label="image"),
                Output("MASK", TypeExpr.concrete(MASK_TYPE), label="mask"),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "RenderSplat")

    @classmethod
    def execute(
        cls,
        *,
        splat: object,
        width: int,
        height: int,
        frames: int,
        splat_scale: float,
        sharpen: float,
        headlight_shading: float,
        opacity_threshold: float,
        background: str,
        render_style: str,
        camera_info: object = None,
        bg_image: object = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        ops = importlib.import_module("dinkster_3d.splat_render_ops")
        value = materialize_splat(splat)
        device = management.get_torch_device()
        color = background.lstrip("#")
        bg = (
            tuple(int(color[i : i + 2], 16) / 255 for i in (0, 2, 4))
            if len(color) == 6
            else (0.0, 0.0, 0.0)
        )
        plates = None
        if bg_image is not None:
            utils = importlib.import_module("dinkster_inference.utils")
            plates = materialize_image(bg_image)[..., :3].movedim(-1, 1)
            plates = (
                utils.common_upscale(plates, width, height, "bicubic", "disabled")
                .movedim(1, -1)
                .clamp(0, 1)
            )
        frame_count = abs(int(frames)) or 1
        direction = -1.0 if frames < 0 else 1.0
        cameras: list[Any] = [None] if camera_info is None else camera_list(camera_info)
        total = value.positions.shape[0] * len(cameras) * frame_count
        images: list[Any] = []
        masks: list[Any] = []
        index = 0
        for batch in range(value.positions.shape[0]):
            count = (
                int(value.counts[batch].item())
                if value.counts is not None
                else value.positions.shape[1]
            )
            xyz, scale, rot = (
                tensor[batch, :count].to(device=device, dtype=torch.float32)
                for tensor in (value.positions, value.scales, value.rotations)
            )
            rgb = (
                value.sh[batch, :count, 0, :].to(device=device, dtype=torch.float32)
                * 0.28209479177387814
                + 0.5
            ).clamp(0, 1)
            opacity = (
                value.opacities[batch, :count].to(device=device, dtype=torch.float32).reshape(-1)
            )
            if opacity_threshold > 0:
                keep = opacity >= opacity_threshold
                xyz, rgb, opacity, scale, rot = (
                    tensor[keep] for tensor in (xyz, rgb, opacity, scale, rot)
                )
            item_cameras = cameras
            if cameras[0] is None:
                center = xyz.mean(0) if xyz.shape[0] else torch.zeros(3, device=device)
                extent = (
                    ops.quantile((xyz - center).norm(dim=-1), 0.99).clamp_min(1e-4)
                    if xyz.shape[0]
                    else torch.tensor(1.0, device=device)
                )
                distance = float(extent / (math.tan(math.radians(35) / 2) * 0.9))
                item_cameras = [ops.default_camera(center, distance, device)]
            for camera, frame in (
                (camera, frame) for camera in item_cameras for frame in range(frame_count)
            ):
                current = (
                    camera
                    if frame_count == 1
                    else rotate_camera(
                        camera, (0.0, 1.0, 0.0), direction * 360 * frame / frame_count
                    )
                )
                plate = plates[index % plates.shape[0]] if plates is not None else bg
                image, mask = ops.render_gaussian(
                    xyz,
                    rgb,
                    opacity,
                    scale,
                    rot,
                    width,
                    height,
                    splat_scale,
                    plate,
                    current,
                    sharpen,
                    headlight_shading,
                    render_style,
                )
                images.append(image)
                masks.append(mask)
                index += 1
                if total > 1:
                    report_progress(index, total)
        return cls.outputs(IMAGE=torch.stack(images), MASK=torch.stack(masks))
