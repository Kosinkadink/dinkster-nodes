"""Native background-removal loading and foreground-mask generation."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    ASSET_TYPE,
    BACKGROUND_REMOVAL_TYPE,
    CORE_INT,
    IMAGE_TYPE,
    MASK_TYPE,
    AssetRef,
    AssetWidget,
    Input,
    LocalAssetRef,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)


class LoadBackgroundRemovalModel(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.background.removal.load_background_removal_model",
            display_name="Load Background Removal Model",
            category="model/loaders",
            body=(
                Input(
                    "bg_removal_name",
                    TypeExpr.concrete(ASSET_TYPE),
                    label="model",
                    widget=AssetWidget(kind="model/background-removal"),
                    tooltip="The model used to remove backgrounds from images",
                ),
                Output("bg_model", TypeExpr.concrete(BACKGROUND_REMOVAL_TYPE)),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "LoadBackgroundRemovalModel")

    @classmethod
    def execute(cls, *, bg_removal_name: object) -> Mapping[str, object]:
        if not isinstance(bg_removal_name, (AssetRef, LocalAssetRef)):
            raise TypeError("bg_removal_name must be an AssetRef or LocalAssetRef")
        path = bg_removal_name.local_path()
        initialize_inference_process()
        loader = importlib.import_module("dinkster_inference.bg_removal_model")
        model = loader.load(str(path))
        if model is None:
            raise RuntimeError(
                "ERROR: background model file is invalid and does not contain a valid "
                "background removal model."
            )
        return cls.outputs(bg_model=model)


class RemoveBackground(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.background.removal.remove_background",
            display_name="Remove Background",
            category="image/background removal",
            description=(
                "Generates a foreground mask to remove the background from an image "
                "using a background removal model."
            ),
            body=(
                Input(
                    "bg_removal_model",
                    TypeExpr.concrete(BACKGROUND_REMOVAL_TYPE),
                    tooltip="Background removal model used to generate the mask",
                ),
                Input(
                    "image",
                    TypeExpr.concrete(IMAGE_TYPE),
                    tooltip="Input image to remove the background from",
                ),
                Input(
                    "resolution",
                    TypeExpr.concrete(CORE_INT),
                    required=False,
                    default=1024,
                    widget=NumberWidget(min=256, max=4096, step=32),
                    tooltip=(
                        "Square size the image is resized to before inference. Use the size "
                        "the model was trained at, e.g. 1024 for BiRefNet and 2048 for BiRefNet_HR."
                    ),
                ),
                Output("mask", TypeExpr.concrete(MASK_TYPE), tooltip="Generated foreground mask"),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "RemoveBackground")

    @classmethod
    def execute(
        cls, *, bg_removal_model: Any, image: Any, resolution: int | None = None
    ) -> Mapping[str, object]:
        if resolution is not None and (resolution % 32 != 0 or not 256 <= resolution <= 4096):
            raise ValueError(
                f"resolution must be a multiple of 32 between 256 and 4096, got {resolution}"
            )
        mask = bg_removal_model.encode_image(materialize_image(image), image_size=resolution)
        return cls.outputs(mask=mask)


BACKGROUND_REMOVAL_NODES = (LoadBackgroundRemovalModel, RemoveBackground)
