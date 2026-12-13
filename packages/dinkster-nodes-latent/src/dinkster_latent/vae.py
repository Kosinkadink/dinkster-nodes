"""VAE encoding and decoding with optional tiling from the first attempt."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    BooleanWidget,
    Formula,
    IndependentImageOperation,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    Section,
    TypeExpr,
    image_input,
    materialize_image,
    materialize_latent,
    report_log,
    with_identity_replacement,
)
from dinkster_pack_helpers.latent_scale import encoded_latent, latent_scale


def _schema(*, encode: bool) -> NodeSchema:
    name = "VAEEncode" if encode else "VAEDecode"
    tile_fields = tuple(
        Input(
            field,
            TypeExpr.concrete(CORE_INT),
            default=default,
            widget=NumberWidget(min=minimum, max=4096, step=step),
            label=label,
        )
        for field, label, default, minimum, step in (
            ("tile_size", "tile size", 512, 64, 32),
            ("overlap", "overlap", 64, 0, 32),
            ("temporal_size", "frames per tile", 64, 8, 4),
            ("temporal_overlap", "frame overlap", 8, 0, 4),
        )
    )
    source = "pixels" if encode else "samples"
    output = "LATENT" if encode else "IMAGE"
    schema = with_identity_replacement(
        NodeSchema(
            node_type="dinkster.latent.vae_encode" if encode else "dinkster.latent.vae_decode",
            display_name="VAE Encode" if encode else "VAE Decode",
            category="model/latent",
            body=(
                Input(
                    source,
                    TypeExpr.concrete(IMAGE_TYPE if encode else LATENT_TYPE),
                    label="image" if encode else "latent",
                    accepts_edits=encode,
                    accepts_storage=encode,
                ),
                Input("vae", TypeExpr.concrete(VAE_TYPE)),
                Input(
                    "tiles",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    default=False,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Section(
                    "tiling",
                    label="Tiles",
                    collapsed=False,
                    visible=Formula("tiles"),
                    rows=tile_fields,
                ),
                *(
                    (
                        Section(
                            "advanced",
                            label="Advanced",
                            collapsed=True,
                            rows=(
                                Input(
                                    "loop_overlap",
                                    TypeExpr.concrete(CORE_INT),
                                    default=0,
                                    label="loop overlap",
                                    widget=NumberWidget(min=2, max=8, step=1, special={0: "off"}),
                                    tooltip=(
                                        "Decodes the end and the start of the video together "
                                        "so a loop has no seam. 0 is off."
                                    ),
                                ),
                            ),
                        ),
                    )
                    if not encode
                    else ()
                ),
                Output(output, TypeExpr.concrete(LATENT_TYPE if encode else IMAGE_TYPE)),
            ),
        ),
        name,
    )
    return replace(
        schema,
        replacements=(
            *schema.replacements,
            ReplacementRule(
                from_type="VHS_VAEEncodeBatched" if encode else "VHS_VAEDecodeBatched",
                source_body=(
                    Input(source, TypeExpr.concrete(IMAGE_TYPE if encode else LATENT_TYPE)),
                    Input("vae", TypeExpr.concrete(VAE_TYPE)),
                    Input(
                        "per_batch",
                        TypeExpr.concrete(CORE_INT),
                        default=16,
                        widget=NumberWidget(min=1),
                    ),
                    Output(output, TypeExpr.concrete(LATENT_TYPE if encode else IMAGE_TYPE)),
                ),
                cases=(
                    ReplacementCase.build(
                        schema.node_type,
                        inputs={
                            source: MappingSource.copy(source),
                            "vae": MappingSource.copy("vae"),
                            "tiles": MappingSource.constant(False),
                        },
                        outputs={output: output},
                        discard_inputs=("per_batch",),
                    ),
                ),
                migration=ReplacementMigration((source, "vae", "per_batch")),
            ),
            ReplacementRule(
                from_type=name + "Tiled",
                cases=(
                    ReplacementCase.build(
                        schema.node_type,
                        inputs={
                            source: MappingSource.copy(source),
                            "vae": MappingSource.copy("vae"),
                            "tiles": MappingSource.constant(True),
                            **{field.id: MappingSource.copy(field.id) for field in tile_fields},
                        },
                        outputs={output: output},
                    ),
                ),
            ),
        ),
        search_terms=(*schema.search_terms, name + "Tiled"),
    )


def _samples(samples: object) -> Any:
    latent = materialize_image(materialize_latent(samples)["samples"])
    return latent.unbind()[0] if latent.is_nested else latent


class VAEDecode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _schema(encode=False)

    @classmethod
    def execute(
        cls,
        *,
        vae: Any,
        samples: object,
        tiles: bool = False,
        tile_size: int = 512,
        overlap: int = 64,
        temporal_size: int = 64,
        temporal_overlap: int = 8,
        loop_overlap: int = 0,
    ) -> Mapping[str, object]:
        tensor = _samples(samples)
        images = cls._decode(
            vae, tensor, tiles, tile_size, overlap, temporal_size, temporal_overlap
        )
        if (
            loop_overlap > 0
            and tensor.ndim == 5
            and tensor.shape[2] >= 2 * loop_overlap + 1
            and images.ndim == 5
        ):
            import torch

            end_frames = loop_overlap + 1
            start_frames = loop_overlap
            seam = torch.cat((tensor[:, :, -end_frames:], tensor[:, :, :start_frames]), dim=2)
            temp_images = (
                cls._decode(vae, seam, tiles, tile_size, overlap, temporal_size, temporal_overlap)
                .cpu()
                .float()
            )
            # Match VAEDecodeLoopKJ's decoded-frame offsets, not latent compression arithmetic.
            total_concat = end_frames + start_frames
            temp_start = total_concat * 2 - 1
            main_start = total_concat + (loop_overlap if loop_overlap > 2 else 0)
            images = torch.cat(
                (temp_images[:, temp_start:].to(images), images[:, main_start:]), dim=1
            )
        if images.ndim == 5:
            images = images.reshape(-1, *images.shape[-3:])
        return cls.outputs(IMAGE=images)

    @staticmethod
    def _decode(
        vae: Any,
        tensor: Any,
        tiles: bool,
        tile_size: int,
        overlap: int,
        temporal_size: int,
        temporal_overlap: int,
    ) -> Any:
        images: Any = None
        if tiles:
            spatial, _ = latent_scale({}, vae)
            assert spatial is not None
            compression = vae.temporal_compression_decode()
            tile_t = max(2, temporal_size // compression) if compression is not None else None
            overlap_t = None
            if compression is not None and tile_t is not None:
                overlap_t = max(1, min(tile_t // 2, temporal_overlap // compression))
            fallback = False
            try:
                images = vae.decode_tiled(
                    tensor,
                    tile_x=max(1, tile_size // spatial),
                    tile_y=max(1, tile_size // spatial),
                    overlap=min(overlap, tile_size // 4) // spatial,
                    tile_t=tile_t,
                    overlap_t=overlap_t,
                )
            except Exception as error:
                importlib.import_module("dinkster_inference.model_management").raise_non_oom(error)
                fallback = True
            if fallback:
                images = vae.decode(tensor)
        else:
            images = vae.decode(tensor)
        return images


class VAEEncode(Node):
    image_operation = IndependentImageOperation(part_size=1)

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _schema(encode=True)

    @classmethod
    def execute(
        cls,
        *,
        vae: Any,
        pixels: object,
        tiles: bool = False,
        tile_size: int = 512,
        overlap: int = 64,
        temporal_size: int = 64,
        temporal_overlap: int = 8,
    ) -> Mapping[str, object]:
        part = 0
        recovered_parts: list[dict[str, object]] = []

        def encode(image: Any) -> Any:
            nonlocal part
            part += 1
            image = materialize_image(image_input(image))

            def tiled_fallback(settings: Mapping[str, object]) -> None:
                recovered_parts.append({"part": part, "tile_settings": dict(settings)})

            if tiles:
                try:
                    return vae.encode_tiled(
                        image,
                        tile_x=tile_size,
                        tile_y=tile_size,
                        overlap=overlap,
                        tile_t=temporal_size,
                        overlap_t=temporal_overlap,
                    )
                except Exception as error:
                    importlib.import_module("dinkster_inference.model_management").raise_non_oom(
                        error
                    )
            return vae.encode(image, on_tiled_fallback=tiled_fallback)

        if getattr(vae, "encode_independent_images", False):
            tensor = cls.image_operation.run(pixels, encode)
        else:
            tensor = encode(materialize_image(pixels))
        if recovered_parts:
            report_log(
                "info",
                "Memory ran out, so this was encoded in tiles. The result can differ slightly.",
                data={"logOnly": True, "parts": recovered_parts},
            )
        return cls.outputs(LATENT=encoded_latent(tensor, vae))
