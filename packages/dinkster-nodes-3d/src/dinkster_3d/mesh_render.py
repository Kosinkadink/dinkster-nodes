"""Single-view rendering of canonical mesh batches."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    COLOR_TYPE,
    CORE_COMBO,
    CORE_INT,
    IMAGE_TYPE,
    LOAD3D_CAMERA_TYPE,
    LOAD3D_MODEL_INFO_TYPE,
    MASK_TYPE,
    MESH_TYPE,
    ColorWidget,
    ComboOption,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    materialize_mesh,
    with_identity_replacement,
)


class RenderMesh(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.3d.render_mesh",
            display_name="Render Mesh",
            search_terms=("mesh to image", "render mesh", "preview textured mesh"),
            category="3d/mesh",
            description="Render each camera's view, or an auto-framed front view without a camera.",
            body=(
                Input("mesh", TypeExpr.concrete(MESH_TYPE)),
                Input(
                    "mode",
                    TypeExpr.concrete(CORE_COMBO),
                    widget=ComboWidget(
                        tuple(
                            ComboOption(mode, mode)
                            for mode in (
                                "auto",
                                "texture",
                                "vertex colors",
                                "solid",
                                "normal",
                                "world normal",
                                "depth",
                            )
                        )
                    ),
                    tooltip=(
                        "What to render. auto: texture if present, else vertex colors, "
                        "else shaded clay."
                    ),
                ),
                *(
                    Input(
                        axis,
                        TypeExpr.concrete(CORE_INT),
                        default=1024,
                        widget=NumberWidget(min=64, max=4096, step=8),
                    )
                    for axis in ("width", "height")
                ),
                Input(
                    "background",
                    TypeExpr.concrete(COLOR_TYPE),
                    default="#000000",
                    widget=ColorWidget(),
                ),
                Input(
                    "model_3d_info",
                    TypeExpr.concrete(LOAD3D_MODEL_INFO_TYPE),
                    required=False,
                    tooltip="Model transform from the same Load3D / Preview3D viewer. "
                    "Connect it with camera_info to match the viewer framing.",
                ),
                Input(
                    "camera_info",
                    TypeExpr.concrete(LOAD3D_CAMERA_TYPE),
                    required=False,
                    tooltip="One camera or a list from Create camera orbit or Batch cameras.",
                ),
                Input("texture", TypeExpr.concrete(IMAGE_TYPE), required=False),
                Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE), label="image"),
                Output("MASK", TypeExpr.concrete(MASK_TYPE), label="mask"),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "RenderMesh")

    @classmethod
    def execute(
        cls,
        *,
        mesh: object,
        mode: str,
        width: int,
        height: int,
        background: str,
        model_3d_info: Any = None,
        camera_info: Any = None,
        texture: object = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        from .mesh_render_ops import (
            build_bvh,
            model_transform,
            render_view,
            view_camera,
            view_cameras,
        )
        from .mesh_texture import normalize_uvs

        mesh = materialize_mesh(mesh)
        if int(mesh.vertices.shape[0]) > 1:
            logging.warning(
                "RenderMesh: one item per batch only; using the first of %d.",
                int(mesh.vertices.shape[0]),
            )
        dev = management.get_torch_device()
        n = int(mesh.vertex_counts[0]) if mesh.vertex_counts is not None else mesh.vertices.shape[1]
        fcount = int(mesh.face_counts[0]) if mesh.face_counts is not None else mesh.faces.shape[1]
        vertices, faces = (
            mesh.vertices[0, :n].to(dev).float(),
            mesh.faces[0, :fcount].to(dev).long(),
        )
        transform = model_3d_info[0] if model_3d_info else None
        if transform is not None:
            vertices = model_transform(vertices, transform)

        def item(name: str) -> Any:
            value = getattr(mesh, name, None)
            if value is None:
                return None
            selected = cast(Any, value)[0] if isinstance(value, list) or value.ndim == 3 else value
            return selected[:n].to(dev).float()

        selected_texture: Any = (
            mesh.texture if texture is None else materialize_image(texture).clamp(0.0, 1.0)
        )
        uvs: Any = mesh.uvs
        have_texture = selected_texture is not None and uvs is not None
        have_colors = mesh.vertex_colors is not None
        resolved = mode
        if resolved == "auto":
            resolved = "texture" if have_texture else ("vertex colors" if have_colors else "solid")
        uv = texture_hwc = colors = normals = None
        render_normal = None
        if resolved == "texture" and selected_texture is not None and uvs is not None:
            uv = uvs[0, :n] if uvs.ndim == 3 else uvs[:n]
            if texture is not None:
                uv = torch.from_numpy(normalize_uvs(uv.detach().cpu().numpy()))
            uv = uv.to(dev).float()
            texture_hwc = selected_texture[0].to(dev).float()
        elif resolved == "vertex colors" and have_colors:
            colors = item("vertex_colors")[:, :3].clamp(0.0, 1.0).pow(1.0 / 2.2)
        elif resolved in ("normal", "world normal"):
            normals = item("normals")
            if normals is not None and transform is not None:
                normals = model_transform(normals, transform, is_normal=True)
        tri = vertices[faces]
        bvh = build_bvh(tri)
        cameras = view_cameras(camera_info, vertices)
        if resolved == "world normal":
            forward, right = view_camera(cameras[0], dev)[1:3]
            y = forward.new_tensor([0.0, 1.0, 0.0])
            x = torch.cross(forward, y, dim=-1)
            x = (
                torch.nn.functional.normalize(x, dim=-1, eps=1e-6)
                if float(x.norm()) > 1e-6
                else right
            )
            render_normal = torch.stack([x, y, torch.cross(x, y, dim=-1)])
        bg = background.lstrip("#")
        background_rgb = torch.tensor(
            [int(bg[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], device=dev
        )
        device, dtype = management.intermediate_device(), management.intermediate_dtype()
        images: list[Any] = []
        masks: list[Any] = []
        for camera in cameras:
            eye, forward, right, up, fov_rad, ortho_half = view_camera(camera, dev)
            if resolved == "normal":
                render_normal = torch.stack([right, up, -forward])
            image, hit, depth = render_view(
                tri,
                bvh,
                uv,
                faces,
                texture_hwc,
                eye,
                forward,
                right,
                up,
                fov_rad,
                int(height),
                int(width),
                vertex_colors=colors,
                vertex_normals=normals,
                render_normal=render_normal,
                ortho_half=ortho_half,
            )
            if resolved == "depth":
                image = torch.zeros_like(image)
                if bool(hit.any()):
                    dh = depth[hit]
                    span = max(float(dh.max()) - float(dh.min()), 1e-6)
                    normalized = ((float(dh.max()) - depth) / span).clamp(0.0, 1.0)
                    image = torch.where(
                        hit[..., None], normalized[..., None].expand(-1, -1, 3), image
                    )
            images.append(
                torch.where(hit[..., None], image.clamp(0.0, 1.0), background_rgb).to(device, dtype)
            )
            masks.append(hit.to(device, dtype))
        return cls.outputs(IMAGE=torch.stack(images), MASK=torch.stack(masks))
