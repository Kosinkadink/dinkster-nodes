"""Inspect latent cells and known pixel and picture-frame dimensions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    ABSENT,
    CORE_BOOLEAN,
    CORE_INT,
    LATENT_TYPE,
    VAE_TYPE,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    MultiStreamLatent,
    Node,
    NodeSchema,
    Output,
    ReplacementCase,
    ReplacementJoin,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementRule,
    TypeExpr,
    materialize_latent,
    report_progress,
    with_identity_replacement,
)
from dinkster_pack_helpers.latent_description import latent_metadata
from dinkster_pack_helpers.latent_scale import latent_scale


class GetLatentSize(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.get_latent_size",
                display_name="Latent Info",
                category="model/latent",
                body=(
                    Input("latent", TypeExpr.concrete(LATENT_TYPE)),
                    Input("vae", TypeExpr.concrete(VAE_TYPE), required=False),
                    *(
                        Output(
                            name,
                            TypeExpr.concrete(CORE_BOOLEAN if name == "is_video" else CORE_INT),
                            label=label,
                            optional=name in ("pixel_width", "pixel_height", "picture_frames"),
                        )
                        for name, label in (
                            ("width", "latent width"),
                            ("height", "latent height"),
                            ("frames", "latent frames"),
                            ("is_video", "is video"),
                            ("batch_size", "batch size"),
                            ("channels", "channels"),
                            ("pixel_width", "pixel width"),
                            ("pixel_height", "pixel height"),
                            ("picture_frames", "picture frames"),
                        )
                    ),
                ),
                description=(
                    "Reads a latent's size, frame count and channels. "
                    "Unknown pixel dimensions and picture frames are not returned. "
                    "Connect a VAE to resolve them."
                ),
                search_terms=("Get Image/Video Latent Size", "dimensions", "channels", "video"),
            ),
            "GetLatentSize",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    from_type="GetLatentSizeAndCount",
                    migration=ReplacementMigration(("latent",)),
                    source_body=(
                        Input("latent", TypeExpr.concrete(LATENT_TYPE)),
                        Output("latent", TypeExpr.concrete(LATENT_TYPE)),
                        *(
                            Output(name, TypeExpr.concrete(CORE_INT))
                            for name in ("batch_size", "channels", "frames", "height", "width")
                        ),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            nodes={
                                "frames": ReplacementNode("dinkster.utilities.math_expression"),
                            },
                            inputs={
                                "latent": MappingSource.copy("latent"),
                                "frames:expression": MappingSource.constant("a * b"),
                            },
                            input_families={
                                "frames:values": InputFamilyMapping.from_members(
                                    InputFamilyMember.build("a", inputs={}),
                                    InputFamilyMember.build("b", inputs={}),
                                ),
                            },
                            links=(
                                ReplacementLink("is_video", "frames:values.a"),
                                ReplacementLink("frames", "frames:values.b"),
                            ),
                            outputs={
                                **{
                                    name: name
                                    for name in ("batch_size", "channels", "height", "width")
                                },
                                "frames:INT": "frames",
                            },
                            joins=(ReplacementJoin("latent", "latent"),),
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="VHS_GetLatentCount",
                    migration=ReplacementMigration(("latents",)),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"latent": MappingSource.copy("latents")},
                            outputs={"batch_size": "count"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, latent: Any, vae: Any = None) -> Mapping[str, object]:
        latent = materialize_latent(latent)
        samples = latent["samples"]
        if isinstance(samples, MultiStreamLatent):
            streams = cast(MultiStreamLatent[Any], samples)
            role = "video" if "video" in streams.roles else streams.roles[0]
            samples = streams.by_role(role)
            latent = {**latent, "samples": samples}
            if "stream_metadata" in latent:
                metadata = latent["stream_metadata"].get(role, {})
                for key in latent_metadata(latent):
                    latent.pop(key, None)
                latent.update(metadata)
        if samples.is_nested:
            samples = samples.unbind()[0]
            latent = {**latent, "samples": samples}
        spatial, picture_frames = latent_scale(latent, vae)
        height, width = samples.shape[-2:]
        frames = samples.shape[-3] if samples.ndim == 5 else 1
        description = latent.get("description", {})
        kind = description.get("kind")
        is_video = kind == "video" if kind is not None else samples.ndim == 5
        batch_size = samples.shape[0]
        if kind == "video" and "temporal" in description:
            axis = description["temporal"]["axis"]
            frames = samples.shape[axis]
            if axis == 0:
                batch_size = 1
        elif kind is not None and not is_video:
            frames = 1
        text = f"latent: {width} x {height}, {frames} frames, {samples.shape[1]} channels"
        if spatial is not None:
            text += f"; pixels: {width * spatial} x {height * spatial}"
        else:
            text += "; pixel size unknown - connect a VAE"
        if picture_frames is not None:
            text += f"; picture frames: {picture_frames}"
        report_progress(1, 1, text=text)
        return cls.outputs(
            width=width,
            height=height,
            frames=frames,
            is_video=is_video,
            batch_size=batch_size,
            channels=samples.shape[1],
            pixel_width=width * spatial if spatial is not None else ABSENT,
            pixel_height=height * spatial if spatial is not None else ABSENT,
            picture_frames=picture_frames if picture_frames is not None else ABSENT,
        )
