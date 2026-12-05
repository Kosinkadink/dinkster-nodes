"""Native narrow-band mesh re-extraction through the public mesh contract."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    MESH_TYPE,
    BooleanWidget,
    Choice,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    Section,
    TypeExpr,
    Use,
    initialize_inference_process,
    materialize_mesh,
    report_progress,
    with_identity_replacement,
)

from .mesh_weld import process_mesh_batch


class RemeshMesh(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.3d.remesh_mesh",
            display_name="Remesh Mesh (Narrow-Band DC)",
            category="3d/mesh",
            description=(
                "Re-extracts a uniformly tessellated mesh via a narrow-band distance field + Dual "
                "Contouring, on the active compute device. Normalizes messy / non-manifold / "
                "self-intersecting topology; run before Decimate Mesh to hit an exact face count. "
                "Output stays welded."
            ),
            body=(
                Input("mesh", TypeExpr.concrete(MESH_TYPE)),
                Input(
                    "resolution",
                    TypeExpr.concrete(CORE_INT),
                    default=512,
                    widget=NumberWidget(min=32, max=2048),
                ),
                Choice(
                    "sign_mode",
                    options=(
                        Option(
                            "udf",
                            rows=(
                                Section(
                                    "advanced",
                                    label="Advanced",
                                    collapsed=True,
                                    rows=(
                                        Use("qef"),
                                        Input(
                                            "drop_inverted_components",
                                            TypeExpr.concrete(CORE_BOOLEAN),
                                            default=False,
                                            widget=BooleanWidget(label_on="on", label_off="off"),
                                        ),
                                        Input(
                                            "drop_enclosed_components",
                                            TypeExpr.concrete(CORE_BOOLEAN),
                                            default=False,
                                            widget=BooleanWidget(label_on="on", label_off="off"),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                        Option(
                            "sdf",
                            rows=(
                                Use("qef", default=True),
                                Input(
                                    "manifold",
                                    TypeExpr.concrete(CORE_BOOLEAN),
                                    default=False,
                                    widget=BooleanWidget(label_on="on", label_off="off"),
                                ),
                            ),
                        ),
                        Option(
                            "solid",
                            rows=(
                                Input(
                                    "fill",
                                    TypeExpr.concrete(CORE_FLOAT),
                                    default=20.0,
                                    widget=NumberWidget(min=0.0, max=1000.0, step=1.0),
                                ),
                                Section(
                                    "advanced",
                                    label="Advanced",
                                    collapsed=True,
                                    rows=(Use("qef"),),
                                ),
                            ),
                        ),
                    ),
                    shared=(
                        Input(
                            "qef",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Input(
                    "smooth_iters",
                    TypeExpr.concrete(CORE_INT),
                    default=0,
                    widget=NumberWidget(min=0, max=20),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "band",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=1.0,
                            widget=NumberWidget(min=0.5, max=4.0, step=0.1),
                        ),
                        Input(
                            "project_back",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.0,
                            widget=NumberWidget(min=0.0, max=1.0, step=0.05),
                        ),
                        Input(
                            "fix_poles",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Input(
                            "drop_small_components",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.01,
                            widget=NumberWidget(min=0.0, max=0.5, step=0.005),
                        ),
                        Input(
                            "precluster_max_verts",
                            TypeExpr.concrete(CORE_INT),
                            default=20_000_000,
                            widget=NumberWidget(min=0, max=100_000_000),
                        ),
                    ),
                ),
                Output("mesh", TypeExpr.concrete(MESH_TYPE)),
            ),
        )
        return with_identity_replacement(schema, "RemeshMesh")

    @classmethod
    def execute(
        cls,
        *,
        mesh: object,
        resolution: int,
        sign_mode: Record,
        band: float,
        project_back: float,
        fix_poles: bool,
        smooth_iters: int,
        drop_small_components: float,
        precluster_max_verts: int,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")

        from .mesh_qem import qem_cluster_decimate
        from .mesh_remesh_ops import remesh_narrow_band_dc

        source: Any = materialize_mesh(mesh)
        face_count = (
            int(source.face_counts.sum())
            if source.face_counts is not None
            else int(source.faces.shape[0] * source.faces.shape[1])
        )
        device = management.get_torch_device()
        management.free_memory(
            max(resolution**3 * 64, face_count * 512) + management.minimum_inference_memory(),
            device,
        )
        counts = [0, 0]

        def remesh(v: Any, f: Any, c: Any) -> tuple[Any, Any, Any]:
            counts[0] += int(f.shape[0])
            original_device = v.device
            vv, ff = v.to(device).float(), f.to(device=device, dtype=torch.int64)
            cc = c.to(device).float() if c is not None else None
            bad = ~(vv.abs() < 1e38).all(dim=1)
            if bad.any():
                ff = ff[~bad[ff].any(dim=1)]
            used = torch.zeros(vv.shape[0], dtype=torch.bool, device=device)
            used[ff.reshape(-1)] = True
            vv, ff, cc = (
                vv[used],
                (used.cumsum(0) - 1)[ff],
                cc[used] if cc is not None else None,
            )
            if precluster_max_verts > 0 and vv.shape[0] > precluster_max_verts:
                vv, ff, cc = qem_cluster_decimate(
                    vv, ff, target_verts=precluster_max_verts, colors=cc
                )
            if ff.numel() == 0:
                return (
                    vv[:0].to(original_device),
                    ff[:0].to(device=original_device, dtype=torch.int32),
                    cc[:0].to(original_device) if cc is not None else None,
                )
            scale = (resolution + 3.0 * band) / resolution
            center = torch.zeros(3, dtype=vv.dtype, device=device)
            lo, hi = vv.min(dim=0)[0], vv.max(dim=0)[0]
            extent = float((hi - lo).max())
            reach = float(torch.max(-lo, hi).max())
            fit = extent > 0 and (reach > 0.51 or extent < 0.5)
            mesh_center = 0.5 * (lo + hi)
            cell = scale / resolution
            span = (resolution - 2 * (math.ceil(band) + 1)) * cell
            if fit:
                vv = (vv - mesh_center) / extent * span
                # Keep flat surfaces off corner planes so the field has crossings.
                center = center + ((resolution / 2 - 0.25) % 1) * cell
            rv, rf, rc = remesh_narrow_band_dc(
                vv,
                ff,
                resolution=resolution,
                band=band,
                project_back=project_back,
                qef=bool(sign_mode.get("qef", sign_mode.key == "sdf")),
                sign_mode=sign_mode.key,
                manifold=bool(sign_mode.get("manifold", False)),
                fill=float(cast("float", sign_mode.get("fill", 20.0))),
                fix_poles=fix_poles,
                smooth_iters=smooth_iters,
                drop_small_components=drop_small_components,
                drop_inverted_components=bool(sign_mode.get("drop_inverted_components", False)),
                drop_enclosed_components=bool(sign_mode.get("drop_enclosed_components", False)),
                scale=scale,
                center=center,
                colors=cc,
            )
            if fit:
                rv = rv / span * extent + mesh_center
            counts[1] += int(rf.shape[0])
            return (
                rv.to(original_device),
                rf.to(device=original_device, dtype=torch.int32),
                rc.to(original_device) if rc is not None else None,
            )

        result = process_mesh_batch(source, remesh)
        percent = f"  ({(counts[1] - counts[0]) / counts[0] * 100:+.0f}%)" if counts[0] else ""
        report_progress(1, 1, text=f"faces: {counts[0]:,} -> {counts[1]:,}{percent}")
        return cls.outputs(mesh=result)
