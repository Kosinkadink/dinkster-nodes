"""Load VAEs selected inside exact-kind grants."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    ASSET_TYPE,
    CORE_COMBO,
    VAE_TYPE,
    AssetRef,
    AssetWidget,
    ComboWidget,
    Input,
    LocalAssetRef,
    MappingSource,
    Node,
    NodeSchema,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    TypeExpr,
    default_pool,
    initialize_inference_process,
    obtain_resident,
    resolve_asset_selection,
    with_identity_replacement,
)
from dinkster_pack_helpers.model_file_loaders import local_model_revision
from dinkster_pack_helpers.operation_logs import loading

# Only opt-in catalogs install loaders in the shared inference worker. A loader receives
# one asset, or for a node that selects several files, their tuple in the node's order.
native_loaders: list[Callable[[str, Any], object | None]] = []


def load_native(kind: str, *assets: object) -> object | None:
    if all(isinstance(asset, (AssetRef, LocalAssetRef)) for asset in assets):
        selection = assets[0] if len(assets) == 1 else assets
        for loader in native_loaders:
            result = loader(kind, selection)
            if result is not None:
                return result
    return None


class VAELoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.vae_loader",
                display_name="Load VAE",
                category="model/loaders",
                body=(
                    Input(
                        "vae_name",
                        TypeExpr.union(CORE_COMBO, ASSET_TYPE),
                        label="VAE",
                        widget=AssetWidget(kind="model/vae", selection=True),
                    ),
                    Output("VAE", TypeExpr.concrete(VAE_TYPE)),
                ),
                idempotent=False,
                occupies=("gpu",),
            ),
            "VAELoader",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "VAELoaderKJ",
                    source_body=(
                        Input("vae_name", TypeExpr.concrete(CORE_COMBO), widget=ComboWidget(())),
                        Input(
                            "device",
                            TypeExpr.concrete(CORE_COMBO),
                            default="main_device",
                            widget=ComboWidget(("main_device", "cpu")),
                        ),
                        Input(
                            "weight_dtype",
                            TypeExpr.concrete(CORE_COMBO),
                            default="bf16",
                            widget=ComboWidget(("bf16", "fp16", "fp32")),
                        ),
                        Output("VAE", TypeExpr.concrete(VAE_TYPE)),
                    ),
                    migration=ReplacementMigration(("vae_name", "device", "weight_dtype")),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"vae_name": MappingSource.copy("vae_name")},
                            outputs={"VAE": "VAE"},
                            warning="The device and precision choices are not preserved.",
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, vae_name: str | AssetRef | LocalAssetRef) -> Mapping[str, object]:
        selected = resolve_asset_selection("model/vae", vae_name)
        with loading("VAE"):
            native = load_native("vae", selected)
            if native is not None:
                return cls.outputs(VAE=native)
            initialize_inference_process()
            utils = importlib.import_module("dinkster_inference.utils")
            sd = importlib.import_module("dinkster_inference.sd")
            if isinstance(selected, (AssetRef, LocalAssetRef)):
                # Separate grants can refer to the same unchanged file.
                if isinstance(selected, AssetRef):
                    path = selected.local_path()
                    identity = ("verified", selected.digest)
                else:
                    path, revision = local_model_revision(selected)
                    identity = ("local", revision)

                def load() -> Any:
                    weights, info = utils.load_torch_file(
                        str(path), safe_load=True, return_metadata=True
                    )
                    model = sd.VAE(sd=weights, metadata=info)
                    model.throw_exception_if_invalid()
                    model.patcher.cached_patcher_init = (
                        sd.load_vae_patcher,
                        (str(path), info, None),
                    )
                    return model

                vae = obtain_resident(
                    json.dumps(["vae", identity, str(path)]),
                    load,
                    ram_bytes=lambda v: v.model_size(),
                )
                default_pool().label(vae, f"VAE: {path.name} (estimated weights)")
                return cls.outputs(VAE=vae)
            metadata = None
            state_dict: dict[str, Any]
            if selected is None:
                torch = importlib.import_module("torch")
                state_dict = {"pixel_space_vae": torch.tensor(1.0)}
            elif isinstance(selected, tuple):
                encoder, decoder = selected
                state_dict = {
                    f"taesd_encoder.{key}": value
                    for key, value in utils.load_torch_file(
                        str(encoder.local_path()), safe_load=True
                    ).items()
                }
                state_dict.update(
                    {
                        f"taesd_decoder.{key}": value
                        for key, value in utils.load_torch_file(
                            str(decoder.local_path()), safe_load=True
                        ).items()
                    }
                )
                scale_shift = {
                    "taesd": (0.18215, 0.0),
                    "taesdxl": (0.13025, 0.0),
                    "taesd3": (1.5305, 0.0609),
                    "taef1": (0.3611, 0.1159),
                }
                if isinstance(vae_name, str) and vae_name in scale_shift:
                    torch = importlib.import_module("torch")
                    scale, shift = scale_shift[vae_name]
                    state_dict["vae_scale"] = torch.tensor(scale)
                    state_dict["vae_shift"] = torch.tensor(shift)
                elif vae_name == "taeqi2_1":
                    latent_formats = importlib.import_module("dinkster_inference.latent_formats")
                    latent_format = latent_formats.QwenImage21()
                    state_dict["vae_scale"] = 1.0 / latent_format.latents_std[0]
                    state_dict["vae_shift"] = latent_format.latents_mean[0]
                elif vae_name == "taef2":
                    metadata = {"tae_latent_channels": 128}
            else:
                raise TypeError(
                    "VAE selection requires a file, encoder/decoder pair or pixel_space"
                )
            vae = sd.VAE(sd=state_dict, metadata=metadata)
            vae.throw_exception_if_invalid()
        return cls.outputs(VAE=vae)
