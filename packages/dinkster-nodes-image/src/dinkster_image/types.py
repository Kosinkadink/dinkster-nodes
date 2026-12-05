"""Spatial and layer values used by first-party image operations."""

from typing import cast

from dinkster_api.v1 import (
    ASSET_TYPE,
    IMAGE_DOCUMENT_MEDIA_TYPE,
    IMAGE_TYPE,
    MASK_TYPE,
    PNG_CONTAINER_VERSION,
    SAVE_TARGET_TYPE,
    AssetRef,
    ImageDocument,
    Region,
    TypeRegistry,
    decode_image_array,
    encode_image_array,
    image_array_fingerprint,
    image_array_meta,
    image_input,
    mask_array_meta,
    prepare_image_array_encoding,
    register_asset_type,
    register_box_types,
    register_comfy_compositor,
    register_comfy_layers,
    register_compositor_type,
    register_region_type,
    register_save_target_type,
    render_image_png,
    render_mask_png,
    resolver_from_env,
    validate_image_encoded,
)
from dinkster_pack_helpers.pose import register_pose_type

from .compositor_types import COMPOSITOR_TYPE, LAYERS_TYPE


def register_image_types(registry: TypeRegistry) -> None:
    from .layer_document import decode_layers, layer_meta, migrate_layers, validate_layers_encoded

    if ASSET_TYPE not in registry:
        register_asset_type(registry, resolver_from_env())
    if SAVE_TARGET_TYPE not in registry:
        register_save_target_type(registry)
    for type_id, renderer in (
        (IMAGE_TYPE, render_image_png),
        (MASK_TYPE, render_mask_png),
    ):
        if type_id not in registry:
            registry.register(
                type_id,
                encode=encode_image_array,
                decode=decode_image_array,
                prepare_buffer_encoding=prepare_image_array_encoding,
                fingerprint=image_array_fingerprint(type_id),
                meta=mask_array_meta if type_id == MASK_TYPE else image_array_meta,
                input_convert=image_input,
                validate_encoded=validate_image_encoded,
                validate_encoded_buffer=validate_image_encoded,
                asset_references_complete=True,
            )
            registry.register_rendition(
                type_id,
                "png",
                mime="image/png",
                render=renderer,
                version=PNG_CONTAINER_VERSION,
            )

    def bind(wire: dict[str, object]) -> AssetRef:
        coerce = registry.spec(ASSET_TYPE).coerce if ASSET_TYPE in registry else None
        return (
            cast(AssetRef, coerce(wire))
            if coerce
            else AssetRef.from_wire(wire, resolver_from_env())
        )

    def coerce_document(obj: object) -> ImageDocument:
        document = migrate_layers(obj)
        return ImageDocument(document.data, document.bind or bind)

    register_pose_type(registry)
    if LAYERS_TYPE not in registry:
        registry.register(
            LAYERS_TYPE,
            encode=lambda obj: migrate_layers(obj).data,
            decode=lambda data: coerce_document(decode_layers(data)),
            coerce=coerce_document,
            meta=layer_meta,
            validate_encoded=validate_layers_encoded,
        )
        registry.register_rendition(
            LAYERS_TYPE,
            "image",
            mime="image/png",
            render=lambda obj: migrate_layers(obj).render().png,
        )
        registry.register_rendition(
            LAYERS_TYPE,
            "document",
            mime=IMAGE_DOCUMENT_MEDIA_TYPE,
            render=lambda obj: migrate_layers(obj).data,
        )
    register_compositor_type(registry)
    register_comfy_layers(registry)
    register_comfy_compositor(registry)
    register_box_types(registry)
    register_region_type(registry)


__all__ = ["COMPOSITOR_TYPE", "LAYERS_TYPE", "Region", "register_image_types"]
