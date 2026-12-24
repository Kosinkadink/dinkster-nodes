"""Native mesh inspection and rotation with complete material preservation."""

from __future__ import annotations

import copy
import importlib
import logging
import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_STRING,
    Choice,
    Group,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Option,
    Output,
    Record,
    TriangleMeshBatch,
    TypeExpr,
    materialize_mesh,
    report_progress,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import MESH as _MESH


class RotateMesh(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.3d.rotate_mesh",
            display_name="Rotate Mesh",
            category="3d/mesh",
            description=(
                "Rotate a mesh. Euler XYZ applies X then Y then Z about the world axes (degrees). "
                "Quaternion is (w, x, y, z), auto-normalized."
            ),
            body=(
                Input("mesh", _MESH),
                Choice(
                    "mode",
                    options=(
                        Option(
                            "euler_xyz",
                            rows=tuple(
                                Input(
                                    f"angle_{axis}",
                                    _FLOAT,
                                    default=0.0,
                                    widget=NumberWidget(min=-360.0, max=360.0, step=0.1),
                                    tooltip=f"Rotation around the {axis.upper()} axis in degrees.",
                                )
                                for axis in "xyz"
                            ),
                        ),
                        Option(
                            "quaternion",
                            rows=tuple(
                                Input(
                                    f"q{axis}",
                                    _FLOAT,
                                    default=1.0 if axis == "w" else 0.0,
                                    widget=NumberWidget(min=-1.0, max=1.0, step=0.001),
                                )
                                for axis in "wxyz"
                            ),
                        ),
                    ),
                ),
                Output("mesh", _MESH),
            ),
        )
        return with_identity_replacement(schema, "RotateMesh")

    @classmethod
    def execute(
        cls,
        *,
        mesh: Any,
        mode: Record,
    ) -> Mapping[str, object]:
        mesh = materialize_mesh(mesh)
        if mode.key == "euler_xyz":
            ax, ay, az = (math.radians(cast("float", mode[f"angle_{axis}"])) for axis in "xyz")
            if ax == 0.0 and ay == 0.0 and az == 0.0:
                return cls.outputs(mesh=mesh)
            cx, sx = math.cos(ax), math.sin(ax)
            cy, sy = math.cos(ay), math.sin(ay)
            cz, sz = math.cos(az), math.sin(az)
            rows = [
                [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
                [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
                [-sy, sx * cy, cx * cy],
            ]
        elif mode.key == "quaternion":
            qw, qx, qy, qz = (cast("float", mode[f"q{axis}"]) for axis in "wxyz")
            norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if norm < 1e-8:
                raise ValueError("RotateMesh: quaternion has zero magnitude")
            qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
            if qw == 1.0 and qx == 0.0 and qy == 0.0 and qz == 0.0:
                return cls.outputs(mesh=mesh)
            rows = [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ]
        else:
            raise ValueError(f"RotateMesh: unknown mode {mode.key!r}")
        torch = importlib.import_module("torch")

        def rotate(value: Any) -> Any:
            matrix = torch.tensor(rows, device=value.device, dtype=value.dtype)
            return value @ matrix.T

        result = copy.copy(mesh)
        result.vertices = rotate(mesh.vertices)
        if mesh.normals is not None:
            result.normals = rotate(mesh.normals)
        if mesh.tangents is not None:
            result.tangents = mesh.tangents.clone()
            result.tangents[..., :3] = rotate(mesh.tangents[..., :3])
        return cls.outputs(mesh=result)


class GetMeshInfo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.3d.get_mesh_info",
            display_name="Get Mesh Info",
            category="3d/mesh",
            body=(
                Input("mesh", _MESH),
                Output("MESH", _MESH, label="mesh"),
                Output("STRING", TypeExpr.concrete(CORE_STRING), label="info", preview=True),
            ),
        )
        return with_identity_replacement(schema, "GetMeshInfo")

    @staticmethod
    def _fmt(count: int) -> str:
        text = f"{count:,}"
        if count >= 1_000_000:
            text += f" ({count / 1_000_000:.2f}M)"
        elif count >= 10_000:
            text += f" ({count / 1_000:.1f}K)"
        return text

    @classmethod
    def execute(cls, *, mesh: Any) -> Mapping[str, object]:
        mesh = materialize_mesh(mesh)
        batch = mesh.vertices.shape[0]
        if mesh.vertex_counts is not None:
            vertex_counts = [int(count) for count in mesh.vertex_counts.tolist()]
            face_counts = [int(count) for count in mesh.face_counts.tolist()]
        else:
            vertex_counts = [int(mesh.vertices.shape[1])] * batch
            face_counts = [int(mesh.faces.shape[1])] * batch
        attrs: list[str] = []
        for name in (
            "uvs",
            "vertex_colors",
            "normals",
            "tangents",
            "texture",
            "metallic_roughness",
            "normal_map",
        ):
            value = getattr(mesh, name)
            if value is not None:
                if name in ("texture", "metallic_roughness", "normal_map"):
                    attrs.append(f"{name} {int(value.shape[-3])}\u00d7{int(value.shape[-2])}")
                else:
                    attrs.append(name)
        lines: list[str] = []
        if batch > 1:
            lines.extend(
                (
                    f"Batch:      {batch} meshes",
                    f"Vertices:   {cls._fmt(sum(vertex_counts))} total",
                    f"Faces:      {cls._fmt(sum(face_counts))} total",
                )
            )
            for index in range(batch):
                lines.append(
                    f"  [{index}]  {vertex_counts[index]:>10,} verts  \u00b7  "
                    f"{face_counts[index]:>10,} faces"
                )
        else:
            lines.extend(
                (
                    f"Vertices:   {cls._fmt(vertex_counts[0])}",
                    f"Faces:      {cls._fmt(face_counts[0])}",
                )
            )
        lines.append(f"Attributes: {', '.join(attrs) if attrs else 'none'}")
        info = "\n".join(lines)
        report_progress(1, 1, text=info)
        return cls.outputs(MESH=mesh, STRING=info)


class MergeMeshes(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.3d.merge_meshes",
            display_name="Merge Meshes",
            category="3d/mesh",
            description=(
                "Concatenate N meshes into one by offsetting face indices and stacking verts, "
                "faces, uvs, and colors."
            ),
            body=(
                Output("mesh", _MESH, own_row=True),
                Group(
                    "meshes",
                    value=Input("mesh", _MESH),
                    min_members=2,
                    max_members=50,
                    optional_after_minimum=True,
                    keys=Numbered("mesh", start=0),
                ),
            ),
        )
        return with_identity_replacement(schema, "MergeMeshes")

    @classmethod
    def execute(cls, *, meshes: Members[Item]) -> Mapping[str, object]:
        values = [materialize_mesh(member.value) for member in meshes]
        if not values:
            raise ValueError("MergeMeshes: need at least one mesh")
        torch = importlib.import_module("torch")
        any_uvs = any(value.uvs is not None for value in values)
        any_colors = any(value.vertex_colors is not None for value in values)
        color_channels = max(
            (
                int(value.vertex_colors.shape[-1])
                for value in values
                if value.vertex_colors is not None
            ),
            default=3,
        )
        vertices: list[Any] = []
        faces: list[Any] = []
        uvs: list[Any] = []
        colors: list[Any] = []
        texture = None
        offset = 0
        for value in values:
            # Only the first batch item participates; counts exclude padded geometry.
            vertex_count = (
                int(value.vertex_counts[0].item())
                if value.vertex_counts is not None
                else value.vertices.shape[1]
            )
            face_count = (
                int(value.face_counts[0].item())
                if value.face_counts is not None
                else value.faces.shape[1]
            )
            v = value.vertices[0, :vertex_count].cpu()
            vertices.append(v)
            faces.append(value.faces[0, :face_count].cpu() + offset)
            offset += v.shape[0]
            if any_uvs:
                uvs.append(
                    value.uvs[0, :vertex_count].cpu()
                    if value.uvs is not None
                    else v.new_zeros((v.shape[0], 2))
                )
            if any_colors:
                c = (
                    value.vertex_colors[0, :vertex_count].cpu()
                    if value.vertex_colors is not None
                    else v.new_ones((v.shape[0], color_channels))
                )
                if c.shape[-1] < color_channels:
                    c = torch.cat(
                        (c, c.new_ones((c.shape[0], color_channels - c.shape[-1]))), dim=-1
                    )
                colors.append(c)
            if value.texture is not None:
                if texture is None:
                    texture = value.texture.cpu()
                else:
                    logging.warning(
                        "MergeMeshes: dropping extra texture from input; only one texture is kept."
                    )
        return cls.outputs(
            mesh=TriangleMeshBatch(
                vertices=torch.cat(vertices, dim=0).unsqueeze(0),
                faces=torch.cat(faces, dim=0).unsqueeze(0),
                uvs=torch.cat(uvs, dim=0).unsqueeze(0) if any_uvs else None,
                vertex_colors=torch.cat(colors, dim=0).unsqueeze(0) if any_colors else None,
                texture=texture,
            )
        )


MESH_NODES = (RotateMesh, GetMeshInfo, MergeMeshes)
