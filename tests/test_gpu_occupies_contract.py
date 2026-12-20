"""GPU resource occupancy declarations across first-party packs."""

from __future__ import annotations

import importlib
import pathlib
import tomllib

from dinkster_api.v1 import schema_signature

EXPECTED_GPU_NODE_TYPES = {
    "dinkster.minimax.decode_h3_audio",
    "dinkster.minimax.decode_h3_video",
    "dinkster.sampling.k_sampler",
    "dinkster.sampling.k_sampler_advanced",
    "dinkster.sampling.sampler_custom",
    "dinkster.sampling.sampler_custom_advanced",
    "dinkster.latent.vae_decode",
    "dinkster.latent.vae_encode",
    "dinkster.latent.vae_encode_for_inpaint",
    "dinkster.latent.vae_encode_audio",
    "dinkster.latent.vae_decode_audio",
    "dinkster.conditioning.clip_text_encode",
    "dinkster.conditioning.clip_vision_encode",
    "dinkster.models.checkpoint_loader_simple",
    "dinkster.models.execution_preferences",
    "dinkster.models.unet_loader",
    "dinkster.models.clip_loader",
    "dinkster.models.vae_loader",
    "dinkster.models.lora_loader",
    "dinkster.models.load_lora_model",
    "dinkster.upscale.image_upscale_with_model",
    "dinkster.nvidia.rtx.super_resolution",
    "dinkster.nvidia.rtx.hdr",
    "dinkster.nvidia.rtx.frame_generation",
    "dinkster.video.frame_interpolate",
    "dinkster.vision.rtdetr.rtdetr_detect",
    "dinkster.vision.sam3.sam3_detect",
    "dinkster.vision.sam3.sam3_video_track",
    "dinkster.llm.load_qwen3",
    "dinkster.llm.text_generate",
    "dinkster.llm.text_generate_v2",
}

EXPECTED_NON_GPU_NODE_TYPES = {
    "dinkster.video.load_video",
    "dinkster.video.save_video",
    "dinkster.image.load",
    "dinkster.image.save",
    "dinkster.image.crop",
    "dinkster.image.trim",
    "dinkster.image.image_blur",
    "dinkster.audio.load_audio",
    "dinkster.audio.save_audio",
}


def _all_first_party_schemas() -> dict[str, object]:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    schemas: dict[str, object] = {}
    for toml_path in sorted((repo_root / "packages").glob("*/dinkster-pack.toml")):
        data = tomllib.loads(toml_path.read_text("utf-8"))
        entry = data.get("pack", {}).get("entry", {}).get("nodes")
        if not entry:
            continue
        mod_name, attr = entry.split(":")
        mod = importlib.import_module(mod_name)
        standard = getattr(mod, attr)
        native = getattr(mod, "NATIVE_ONLY", ())
        assert set(standard).isdisjoint(native)
        for cls in (*standard, *native):
            schema = cls.schema()
            schemas[schema.node_type] = schema
    return schemas


def test_first_party_gpu_occupies_contract() -> None:
    from dataclasses import replace

    from dinkster_api.v1 import NodeSchema

    schemas = _all_first_party_schemas()
    for node_type in sorted(EXPECTED_GPU_NODE_TYPES):
        assert node_type in schemas, f"missing expected GPU node {node_type}"
        schema = schemas[node_type]
        assert isinstance(schema, NodeSchema)
        assert schema.occupies == ("gpu",), f"{node_type} should declare occupies=('gpu',)"
        assert not schema.io_bound
        # Scheduling hint exclusion invariant: occupies never alters schema_signature.
        assert schema_signature(schema) == schema_signature(replace(schema, occupies=()))

    for node_type in sorted(EXPECTED_NON_GPU_NODE_TYPES):
        if node_type not in schemas:
            continue
        schema = schemas[node_type]
        assert isinstance(schema, NodeSchema)
        assert "gpu" not in schema.occupies, f"{node_type} must stay CPU/data-local"
