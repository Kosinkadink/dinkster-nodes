"""Views and textured meshes from model-independent pixel geometry.

Images and points are BHWC; scalar maps are BHW. Intrinsics are pixel-space
B33 matrices and extrinsics are B34 world-to-camera transforms. Point maps
are already in world space, or camera space when no extrinsics are present.
Spherical point maps use X-forward, Y-right, Z-up instead of OpenCV axes.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    GEOMETRY_TYPE,
    IMAGE_TYPE,
    MESH_TYPE,
    BodyRow,
    BooleanWidget,
    Choice,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    ReplacementCase,
    ReplacementRule,
    Section,
    TriangleMeshBatch,
    TypeExpr,
    Use,
    initialize_inference_process,
    materialize_vision_packet,
)


def _replacement(
    source: str, target: str, geometry: str, settings: tuple[str, ...]
) -> ReplacementRule:
    output = "IMAGE" if target.endswith("render_geometry") else "MESH"
    source_rows: tuple[BodyRow, ...]
    if output == "IMAGE":
        if geometry == "da3_geometry":
            source_rows = (
                Choice(
                    "output",
                    shared=(
                        Input(
                            "normalization",
                            TypeExpr.concrete(CORE_COMBO),
                            default="v2_style",
                            widget=ComboWidget(("v2_style", "min_max", "raw")),
                        ),
                        Input("apply_sky_clip", TypeExpr.concrete(CORE_BOOLEAN), default=False),
                        Input("colored", TypeExpr.concrete(CORE_BOOLEAN), default=False),
                    ),
                    options=tuple(
                        Option(
                            key,
                            rows=(Use("normalization"), Use("apply_sky_clip"))
                            if key in ("depth", "depth_colored")
                            else (Use("colored"),),
                        )
                        for key in ("depth", "depth_colored", "sky_mask", "confidence")
                    ),
                ),
            )
        else:
            source_rows = (
                Input(
                    "output",
                    TypeExpr.concrete(CORE_COMBO),
                    default="depth",
                    widget=ComboWidget(
                        ("depth", "depth_colored", "normal_opengl", "normal_directx", "mask")
                    ),
                ),
            )
    else:
        source_rows = (
            Input(
                "batch_index", TypeExpr.concrete(CORE_INT), default=0, widget=NumberWidget(min=0)
            ),
            Input("decimation", TypeExpr.concrete(CORE_INT), default=1, widget=NumberWidget(min=1)),
            Input(
                "discontinuity_threshold",
                TypeExpr.concrete(CORE_FLOAT),
                default=0.04,
                widget=NumberWidget(min=0),
            ),
            *(
                (
                    Input(
                        "confidence_threshold",
                        TypeExpr.concrete(CORE_FLOAT),
                        default=0.1,
                        widget=NumberWidget(min=0),
                    ),
                    Input("use_sky_mask", TypeExpr.concrete(CORE_BOOLEAN), default=True),
                )
                if geometry == "da3_geometry"
                else ()
            ),
            Input("texture", TypeExpr.concrete(CORE_BOOLEAN), default=True),
        )
    return ReplacementRule(
        from_type=source,
        source_body=(
            Input(geometry, TypeExpr.concrete(GEOMETRY_TYPE)),
            *source_rows,
            Output(output, TypeExpr.concrete(IMAGE_TYPE if output == "IMAGE" else MESH_TYPE)),
        ),
        cases=(
            ReplacementCase.build(
                target,
                inputs={
                    "geometry": MappingSource.copy(geometry),
                    **{name: MappingSource.copy(name) for name in settings},
                },
                outputs={output: output},
            ),
        ),
    )


def _points(geometry: Any, index: int, torch: Any) -> Any:
    if geometry.get("points") is not None:
        return geometry["points"][index].float().clone()
    if geometry.get("depth") is None or geometry.get("intrinsics") is None:
        raise ValueError("Geometry has no points or depth with a camera.")
    depth = geometry["depth"][index].float()
    height, width = depth.shape
    u, v = torch.meshgrid(
        torch.arange(width, dtype=depth.dtype, device=depth.device),
        torch.arange(height, dtype=depth.dtype, device=depth.device),
        indexing="xy",
    )
    pixels = torch.stack((u, v, torch.ones_like(u)), dim=-1)
    camera = geometry["intrinsics"][index].to(depth)
    points = (pixels @ torch.linalg.inv(camera).T) * depth.unsqueeze(-1)
    if geometry.get("extrinsics") is not None:
        extrinsic = geometry["extrinsics"][index].to(points)
        points = (points - extrinsic[:3, 3]) @ extrinsic[:3, :3]
    return points


def _normalize_confidence(confidence: Any, torch: Any) -> Any:
    values: list[Any] = []
    for frame in confidence:
        lo, hi = frame.min(), frame.max()
        values.append((frame - lo) / (hi - lo) if hi > lo else torch.ones_like(frame))
    return torch.stack(values)


def _disparity(depth: Any, torch: Any) -> Any:
    result = torch.zeros_like(depth)
    for i, value in enumerate(depth):
        valid = torch.isfinite(value) & (value > 0)
        if valid.any():
            inverse = value[valid].clamp_min(1e-6).reciprocal()
            lo, hi = torch.quantile(inverse, 0.001), torch.quantile(inverse, 0.999)
            result[i][valid] = ((inverse - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    return result


class RenderGeometry(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.3d.render_geometry"
        return NodeSchema(
            node_type=target,
            display_name="Render Geometry",
            category="image/geometry estimation",
            body=(
                Input("geometry", TypeExpr.concrete(GEOMETRY_TYPE)),
                Input(
                    "output",
                    TypeExpr.concrete(CORE_COMBO),
                    default="depth",
                    widget=ComboWidget(
                        (
                            "depth",
                            "depth_colored",
                            "normal_opengl",
                            "normal_directx",
                            "mask",
                            "sky_mask",
                            "confidence",
                        )
                    ),
                ),
                Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
            ),
            replacements=tuple(
                _replacement(source, target, pin, ("output",))
                for source, pin in (
                    ("MoGeRender", "moge_geometry"),
                    ("dinkster.vision.moge.mo_ge_render", "moge_geometry"),
                    ("DA3Render", "da3_geometry"),
                    ("dinkster.vision.depth.anything.3.da3_render", "da3_geometry"),
                )
            ),
        )

    @classmethod
    def execute(cls, *, geometry: Any, output: str = "depth") -> Mapping[str, object]:
        geometry = materialize_vision_packet(geometry)
        initialize_inference_process()
        torch = importlib.import_module("torch")
        if output in ("depth", "depth_colored"):
            if geometry.get("depth") is None:
                raise ValueError("Geometry has no depth for this view.")
            result = _disparity(geometry["depth"].float(), torch)
            if output == "depth_colored":
                result = importlib.import_module("dinkster_inference.ldm.colormap").turbo(result)
                return cls.outputs(IMAGE=result.float())
        elif output in ("normal_opengl", "normal_directx"):
            if geometry.get("normal") is not None:
                normal = geometry["normal"].float()
            elif geometry.get("points") is not None or (
                geometry.get("depth") is not None and geometry.get("intrinsics") is not None
            ):
                points = torch.stack(
                    [_points(geometry, i, torch) for i in range(geometry["image"].shape[0])]
                )
                # Normal maps are camera-space even when the point map is world-space.
                if geometry.get("extrinsics") is not None:
                    points = torch.einsum(
                        "bij,bhwj->bhwi", geometry["extrinsics"][:, :3, :3], points
                    )
                finite = torch.isfinite(points).all(dim=-1)
                points = torch.where(finite[..., None], points, torch.zeros_like(points))
                dx = points[:, :, 2:] - points[:, :, :-2]
                dy = points[:, 2:] - points[:, :-2]
                dx = torch.nn.functional.pad(dx.permute(0, 3, 1, 2), (1, 1, 0, 0))
                dy = torch.nn.functional.pad(dy.permute(0, 3, 1, 2), (0, 0, 1, 1))
                normal = torch.nn.functional.normalize(torch.cross(dy, dx, dim=1), dim=1)
                normal = torch.where(finite[..., None], normal.permute(0, 2, 3, 1), 0.0)
            else:
                raise ValueError("Geometry has no normals, points, or depth with a camera.")
            normal = normal * normal.new_tensor(
                [1.0, -1.0 if output == "normal_opengl" else 1.0, -1.0]
            )
            return cls.outputs(IMAGE=(normal * 0.5 + 0.5).clamp(0, 1))
        elif output in ("mask", "sky_mask", "confidence"):
            field = "sky" if output == "sky_mask" else output
            if geometry.get(field) is None:
                raise ValueError(f"Geometry has no {field} for this view.")
            result = geometry[field].float()
            if field == "confidence":
                result = _normalize_confidence(result, torch)
        else:
            raise ValueError(f"Unknown geometry view: {output}")
        return cls.outputs(IMAGE=result.unsqueeze(-1).expand(*result.shape, 3).contiguous())


class GeometryToMesh(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.3d.geometry_to_mesh"
        shared = ("batch_index", "decimation", "discontinuity_threshold", "texture")
        return NodeSchema(
            node_type=target,
            display_name="Geometry to Mesh",
            category="image/geometry estimation",
            body=(
                Input("geometry", TypeExpr.concrete(GEOMETRY_TYPE)),
                Input(
                    "batch_index",
                    TypeExpr.concrete(CORE_INT),
                    default=0,
                    widget=NumberWidget(min=0, max=4096),
                ),
                Input(
                    "decimation",
                    TypeExpr.concrete(CORE_INT),
                    default=1,
                    widget=NumberWidget(min=1, max=8),
                ),
                Input(
                    "discontinuity_threshold",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=0.04,
                    widget=NumberWidget(min=0, max=1, step=0.01),
                ),
                Input(
                    "texture",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    default=True,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Section(
                    "filtering",
                    label="Confidence and sky",
                    tooltip="These settings only affect geometry that includes confidence or sky.",
                    collapsed=True,
                    rows=(
                        Input(
                            "confidence_threshold",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.1,
                            widget=NumberWidget(min=0, max=1, step=0.01),
                        ),
                        Input(
                            "use_sky_mask",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=True,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Output("MESH", TypeExpr.concrete(MESH_TYPE)),
            ),
            replacements=tuple(
                _replacement(source, target, pin, settings)
                for source, pin, settings in (
                    ("MoGePointMapToMesh", "moge_geometry", shared),
                    ("dinkster.vision.moge.mo_ge_point_map_to_mesh", "moge_geometry", shared),
                    (
                        "DA3GeometryToMesh",
                        "da3_geometry",
                        (*shared, "confidence_threshold", "use_sky_mask"),
                    ),
                    (
                        "dinkster.vision.depth.anything.3.da3_geometry_to_mesh",
                        "da3_geometry",
                        (*shared, "confidence_threshold", "use_sky_mask"),
                    ),
                )
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        geometry: Any,
        batch_index: int = 0,
        decimation: int = 1,
        discontinuity_threshold: float = 0.04,
        texture: bool = True,
        confidence_threshold: float = 0.1,
        use_sky_mask: bool = True,
    ) -> Mapping[str, object]:
        geometry = materialize_vision_packet(geometry)
        batch = geometry["image"].shape[0]
        if not 0 <= batch_index < batch:
            raise ValueError(
                f"batch_index {batch_index} is out of range; geometry has {batch} views."
            )
        initialize_inference_process()
        torch = importlib.import_module("torch")
        points = _points(geometry, batch_index, torch)
        mask = torch.isfinite(points).all(dim=-1)
        depth = geometry["depth"][batch_index] if geometry.get("depth") is not None else None
        if depth is not None:
            mask &= torch.isfinite(depth) & (depth > 0)
        if geometry.get("mask") is not None:
            mask &= geometry["mask"][batch_index].bool()
        if use_sky_mask and geometry.get("sky") is not None:
            mask &= geometry["sky"][batch_index] < 0.5
        if confidence_threshold > 0 and geometry.get("confidence") is not None:
            confidence = _normalize_confidence(
                geometry["confidence"][batch_index : batch_index + 1], torch
            )[0]
            mask &= confidence >= confidence_threshold
        points[~mask] = float("inf")
        helper = importlib.import_module("dinkster_inference.ldm.moge.geometry")
        vertices, faces, uvs = helper.triangulate_grid_mesh(
            points,
            decimation=decimation,
            discontinuity_threshold=discontinuity_threshold,
            depth=depth,
        )
        if not len(vertices) or not len(faces):
            raise ValueError(
                "Geometry produced an empty mesh. Try discontinuity threshold 0, "
                "lowering confidence threshold, or disabling use sky mask."
            )
        if geometry.get("coordinates") == "spherical":
            vertices = vertices[:, [1, 2, 0]].contiguous()
        else:
            vertices = vertices * vertices.new_tensor([1.0, -1.0, -1.0])
            faces = faces[:, [0, 2, 1]].contiguous()
        return cls.outputs(
            MESH=TriangleMeshBatch(
                vertices=vertices.unsqueeze(0),
                faces=faces.unsqueeze(0),
                uvs=uvs.unsqueeze(0),
                texture=geometry["image"][batch_index : batch_index + 1] if texture else None,
            )
        )
