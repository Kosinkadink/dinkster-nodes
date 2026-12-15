"""Bake rendered or edited camera views back into a mesh's existing UV layout."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    IMAGE_TYPE,
    LOAD3D_CAMERA_TYPE,
    MASK_TYPE,
    MESH_TYPE,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Record,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    materialize_mesh,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
)


class BakeTextureFromViews(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.3d.bake_texture_from_views",
                display_name="Bake texture from views",
                category="3d/texturing",
                search_terms=("project texture", "reproject views", "multiview bake"),
                description=(
                    "Project edited images onto the mesh's existing UV layout using the cameras "
                    "that rendered them. Unseen texels keep the mesh's texture or vertex colors. "
                    "Renders made with a viewer model transform do not line up."
                ),
                body=(
                    Input("mesh", TypeExpr.concrete(MESH_TYPE)),
                    Input(
                        "images",
                        TypeExpr.concrete(IMAGE_TYPE),
                        tooltip="One image per camera, in camera order.",
                    ),
                    Input("camera_info", TypeExpr.concrete(LOAD3D_CAMERA_TYPE), required=False),
                    Input(
                        "resolution",
                        TypeExpr.concrete(CORE_INT),
                        default=0,
                        widget=NumberWidget(min=0, max=8192, step=64),
                        tooltip="0 uses the mesh's texture size, or 2048 without a texture.",
                    ),
                    Input(
                        "blend_exponent",
                        TypeExpr.concrete(CORE_FLOAT),
                        default=4.0,
                        widget=NumberWidget(min=0.0, max=32.0, step=0.5),
                        tooltip=(
                            "Higher values favor the most head-on view; lower values average views."
                        ),
                    ),
                    Input(
                        "fill_unseen",
                        TypeExpr.concrete(CORE_BOOLEAN),
                        default=False,
                        tooltip=(
                            "Grow unseen colors from the seen surface instead of the mesh's base."
                        ),
                    ),
                    Input(
                        "mask",
                        TypeExpr.concrete(MASK_TYPE),
                        required=False,
                        tooltip="Edited areas per view. A single mask applies to every view.",
                    ),
                    batch_resize_section(counts=True, input_labels=("images", "mask")),
                    Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE), label="image"),
                    Output("MASK", TypeExpr.concrete(MASK_TYPE), label="confidence"),
                ),
                occupies=("gpu",),
            ),
            "BakeTextureFromViews",
        )
        rule = schema.replacements[0]
        case = rule.cases[-1]
        inputs = dict(case.inputs)
        inputs.update(
            {
                "if_sizes_differ.method": MappingSource.constant("bilinear"),
                "if_sizes_differ.antialias": MappingSource.constant(False),
                "if_sizes_differ.fit": MappingSource.constant("stretch"),
            }
        )
        return replace(
            schema,
            replacements=(replace(rule, cases=(replace(case, inputs=tuple(inputs.items())),)),),
        )

    @classmethod
    def execute(
        cls,
        *,
        mesh: object,
        images: Any,
        resolution: int,
        blend_exponent: float,
        fill_unseen: bool = False,
        camera_info: Any = None,
        mask: object = None,
        if_sizes_differ: Record | None = None,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        initialize_inference_process()
        management = importlib.import_module("dinkster_inference.model_management")
        from .mesh_bake_ops import vertex_normals
        from .mesh_render_ops import view_cameras
        from .mesh_view_bake_ops import bake_views

        mesh = materialize_mesh(mesh)
        images = match_image_channels(
            [materialize_image(images)], kind="color", node="Bake texture from views"
        )[0]
        if mesh.uvs is None:
            raise ValueError(
                "BakeTextureFromViews: mesh has no UVs. "
                "Connect the UV-unwrapped mesh that was rendered."
            )
        if int(mesh.vertices.shape[0]) > 1:
            logging.warning(
                "BakeTextureFromViews: one item per batch only; using the first of %d.",
                int(mesh.vertices.shape[0]),
            )
        if resolution == 0:
            resolution = (
                max(int(mesh.texture.shape[1]), int(mesh.texture.shape[2]))
                if mesh.texture is not None
                else 2048
            )
        n = int(mesh.vertex_counts[0]) if mesh.vertex_counts is not None else mesh.vertices.shape[1]
        count = int(mesh.face_counts[0]) if mesh.face_counts is not None else mesh.faces.shape[1]
        if count == 0:
            raise ValueError("BakeTextureFromViews: the mesh has no faces.")
        device = management.get_torch_device()
        management.free_memory(
            max(resolution * resolution * 256, count * 512) + management.minimum_inference_memory(),
            device,
        )
        vertices, faces = (
            mesh.vertices[0, :n].to(device).float(),
            mesh.faces[0, :count].to(device).long(),
        )
        cameras = view_cameras(camera_info, vertices)
        if int(images.shape[0]) != len(cameras):
            raise ValueError(
                f"BakeTextureFromViews: {int(images.shape[0])} images for {len(cameras)} cameras; "
                "connect one image per rendered view, in camera order."
            )
        masks: Any = materialize_image(mask) if mask is not None else None
        if masks is not None:
            masks = masks if masks.ndim == 3 else masks[None]
            images, masks = match_batch_counts(
                [images, masks], if_counts_differ, count=len(cameras)
            )
            images, masks = match_media_sizes([images, masks], if_sizes_differ)
            cameras = cameras[: len(images)]

        def item(value: Any) -> Any:
            return value[0, :n] if value.ndim == 3 else value[:n]

        normals = (
            item(mesh.normals).to(device).float()
            if mesh.normals is not None
            else vertex_normals(vertices, faces)
        )
        base_texture = (
            mesh.texture[0].to(device).float()
            if mesh.texture is not None and not fill_unseen
            else None
        )
        colors = (
            item(mesh.vertex_colors)[:, :3].to(device).float().clamp(0.0, 1.0).pow(1.0 / 2.2)
            if mesh.vertex_colors is not None and not fill_unseen
            else None
        )
        texture, confidence = bake_views(
            vertices,
            faces,
            item(mesh.uvs).to(device).float(),
            normals,
            base_texture,
            colors,
            images,
            masks,
            cameras,
            int(resolution),
            float(blend_exponent),
        )
        target = management.intermediate_device()
        return cls.outputs(IMAGE=texture[None].to(target), MASK=confidence[None].to(target))
