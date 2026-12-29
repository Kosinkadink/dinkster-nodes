from __future__ import annotations

import importlib
from collections.abc import Mapping

from dinkster_api.v1 import (
    Node,
    NodeSchema,
    Output,
    Section,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.model_file_loaders import (
    asset_input as _asset,
)
from dinkster_pack_helpers.model_file_loaders import (
    asset_path as _path,
)
from dinkster_pack_helpers.model_file_loaders import (
    clip_options as _clip_options,
)
from dinkster_pack_helpers.model_file_loaders import (
    combo_input as _combo,
)
from dinkster_pack_helpers.model_file_loaders import (
    embedding_roots as _embedding_roots,
)
from dinkster_pack_helpers.model_file_loaders import tracked_model_loading


class LTXVAudioVAELoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_audio_vae_loader",
            display_name="Load LTXV Audio VAE",
            category="model/loaders",
            body=(
                _asset(
                    "ckpt_name",
                    "model/checkpoint",
                    label="ckpt",
                    doc="Audio VAE checkpoint to load.",
                ),
                Output("VAE", _VAE, label="audio vae"),
            ),
        )
        return with_identity_replacement(schema, "LTXVAudioVAELoader")

    @classmethod
    def execute(cls, *, ckpt_name: object) -> Mapping[str, object]:
        path = _path(ckpt_name, "ckpt_name")
        initialize_inference_process()
        utils = importlib.import_module("dinkster_inference.utils")
        sd = importlib.import_module("dinkster_inference.sd")
        state, metadata = utils.load_torch_file(path, return_metadata=True)
        state = utils.state_dict_prefix_replace(
            state, {"audio_vae.": "autoencoder.", "vocoder.": "vocoder."}, filter_keys=True
        )
        vae = sd.VAE(sd=state, metadata=metadata)
        vae.throw_exception_if_invalid()
        return cls.outputs(VAE=vae)


class LTXAVTextEncoderLoader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxav_text_encoder_loader",
            display_name="Load LTXV Audio Text Encoder",
            category="model/loaders",
            description="Recipes:\nltxav: gemma 3 12B or matching gemma 4 model",
            body=(
                _asset("text_encoder", "model/text-encoder"),
                _asset("ckpt_name", "model/checkpoint", label="ckpt"),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        _combo(
                            "device",
                            ("default", "cpu"),
                            "default",
                        ),
                    ),
                ),
                Output("CLIP", _CLIP),
            ),
        )
        return with_identity_replacement(schema, "LTXAVTextEncoderLoader")

    @classmethod
    def execute(
        cls, *, text_encoder: object, ckpt_name: object, device: str = "default"
    ) -> Mapping[str, object]:
        paths = [_path(text_encoder, "text_encoder"), _path(ckpt_name, "ckpt_name")]
        initialize_inference_process()
        sd = importlib.import_module("dinkster_inference.sd")
        with tracked_model_loading():
            clip = sd.load_clip(
                ckpt_paths=paths,
                embedding_directory=_embedding_roots(),
                clip_type=sd.CLIPType.LTXV,
                model_options=_clip_options("cpu") if device == "cpu" else {},
            )
        return cls.outputs(CLIP=clip)
