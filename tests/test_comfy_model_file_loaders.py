"""Torch-free schemas for native bound model-file loaders."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from dinkster_api.v1 import AssetRef, ComboWidget, digest_bytes
from dinkster_ltx import model_file_loaders as ltx_loaders
from dinkster_models import model_file_loaders
from dinkster_pack_helpers import model_file_loaders as loader_helpers
from dinkster_sd import model_file_loaders as sd_loaders

MODEL_FILE_LOADER_NODES = (
    model_file_loaders.CheckpointLoaderSimple,
    model_file_loaders.CheckpointLoader,
    sd_loaders.unCLIPCheckpointLoader,
    model_file_loaders.ControlNetLoader,
    model_file_loaders.DiffControlNetLoader,
    model_file_loaders.UNETLoader,
    model_file_loaders.CLIPLoader,
    model_file_loaders.DualCLIPLoader,
    model_file_loaders.CLIPVisionLoader,
    model_file_loaders.StyleModelLoader,
    sd_loaders.GLIGENLoader,
    sd_loaders.ImageOnlyCheckpointLoader,
    ltx_loaders.LTXVAudioVAELoader,
    ltx_loaders.LTXAVTextEncoderLoader,
)


class _Resolver:
    def __init__(self, path: Path) -> None:
        self.path = path

    def resolve(self, digest: str) -> Path:
        return self.path


def _asset(path: Path) -> AssetRef:
    data = path.read_bytes()
    return AssetRef(digest_bytes(data), path.name, len(data), resolver=_Resolver(path))


def test_model_file_loader_defaults_match_comfyui() -> None:
    schemas = {node.__name__: node.schema() for node in MODEL_FILE_LOADER_NODES}
    assert schemas["UNETLoader"].inputs[1].default == "default"
    assert schemas["CLIPLoader"].inputs[1].default == "stable_diffusion"
    clip_type_widget = schemas["CLIPLoader"].inputs[1].widget
    assert isinstance(clip_type_widget, ComboWidget)
    assert isinstance(clip_type_widget.options, tuple)
    assert len(clip_type_widget.options) == 32
    assert schemas["CLIPLoader"].inputs[2].default == "default"
    assert schemas["DualCLIPLoader"].inputs[2].default == "sdxl"
    assert schemas["DualCLIPLoader"].inputs[3].default == "default"
    assert schemas["CLIPLoader"].description == model_file_loaders._CLIP_DESCRIPTION
    assert schemas["DualCLIPLoader"].description == model_file_loaders._DUAL_CLIP_DESCRIPTION


def test_ltx_text_encoder_admits_omitted_device_with_default(tmp_path: Path) -> None:
    from dinkster_graph import Graph, GraphNode
    from dinkster_graph.validate import validate

    path = tmp_path / "fixture.safetensors"
    path.write_bytes(b"fixture")
    asset = _asset(path).to_wire()
    schema = ltx_loaders.LTXAVTextEncoderLoader.schema()
    graph = Graph(
        nodes={
            "loader": GraphNode(
                "dinkster.ltx.ltxav_text_encoder_loader",
                {"text_encoder": asset, "ckpt_name": asset},
            )
        }
    )
    assert validate(graph, {schema.node_type: schema}, ["loader"]) == []


def test_model_file_loader_execution_adapts_bound_assets_to_pinned_loader_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "fixture.safetensors"
    path.write_bytes(b"fixture")
    asset = _asset(path)
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
    model, clip, vae, vision = object(), object(), object(), object()
    controlnet, style_model, gligen = object(), object(), object()

    def record(name: str, result: object):
        def call(*args: object, **kwargs: object) -> object:
            calls.append((name, args, kwargs))
            return result

        return call

    sd = SimpleNamespace(
        CLIPType=SimpleNamespace(STABLE_DIFFUSION="stable-diffusion", SDXL="sdxl"),
        load_checkpoint=record("checkpoint", (model, clip, vae)),
        load_checkpoint_guess_config=record("checkpoint-guess", (model, clip, vae, vision)),
        load_diffusion_model=record("diffusion", model),
        load_clip=record("clip", clip),
        load_style_model=record("style-model", style_model),
        load_gligen=record("gligen", gligen),
    )
    modules = {
        "dinkster_inference.sd": sd,
        "dinkster_inference.clip_vision": SimpleNamespace(load=record("vision", vision)),
        "dinkster_inference.controlnet": SimpleNamespace(
            load_controlnet=record("controlnet", controlnet)
        ),
        "torch": SimpleNamespace(float8_e4m3fn="fp8-e4m3fn", float8_e5m2="fp8-e5m2"),
    }
    for module in (model_file_loaders, sd_loaders):
        monkeypatch.setattr(module, "initialize_inference_process", lambda: None)
    for module in (loader_helpers, sd_loaders):
        monkeypatch.setattr(module, "mount_roots_for_kind", lambda kind: (tmp_path,))
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: modules.get(name) or real_import(name),
    )

    assert model_file_loaders.CheckpointLoaderSimple.execute(ckpt_name=asset) == {
        "MODEL": model,
        "CLIP": clip,
        "VAE": vae,
    }
    assert model_file_loaders.CheckpointLoader.execute(config_name=asset, ckpt_name=asset) == {
        "MODEL": model,
        "CLIP": clip,
        "VAE": vae,
    }
    assert sd_loaders.unCLIPCheckpointLoader.execute(ckpt_name=asset) == {
        "MODEL": model,
        "CLIP": clip,
        "VAE": vae,
        "CLIP_VISION": vision,
    }
    assert model_file_loaders.ControlNetLoader.execute(control_net_name=asset) == {
        "CONTROL_NET": controlnet
    }
    assert model_file_loaders.DiffControlNetLoader.execute(model=model, control_net_name=asset) == {
        "CONTROL_NET": controlnet
    }
    assert model_file_loaders.UNETLoader.execute(unet_name=asset, weight_dtype="fp8_e4m3fn") == {
        "MODEL": model
    }
    assert model_file_loaders.CLIPLoader.execute(
        clip_name=asset, type="stable_diffusion", device="default"
    ) == {"CLIP": clip}
    assert model_file_loaders.DualCLIPLoader.execute(
        clip_name1=asset, clip_name2=asset, type="sdxl", device="default"
    ) == {"CLIP": clip}
    assert model_file_loaders.CLIPVisionLoader.execute(clip_name=asset) == {"CLIP_VISION": vision}
    assert model_file_loaders.StyleModelLoader.execute(style_model_name=asset) == {
        "STYLE_MODEL": style_model
    }
    assert sd_loaders.GLIGENLoader.execute(gligen_name=asset) == {"GLIGEN": gligen}

    root = str(tmp_path)
    assert calls == [
        (
            "checkpoint-guess",
            (str(path),),
            {"output_vae": True, "output_clip": True, "embedding_directory": [root]},
        ),
        (
            "checkpoint",
            (str(path), str(path)),
            {"output_vae": True, "output_clip": True, "embedding_directory": [root]},
        ),
        (
            "checkpoint-guess",
            (str(path),),
            {
                "output_vae": True,
                "output_clip": True,
                "output_clipvision": True,
                "embedding_directory": [root],
            },
        ),
        ("controlnet", (str(path),), {}),
        ("controlnet", (str(path), model), {}),
        ("diffusion", (str(path),), {"model_options": {"dtype": "fp8-e4m3fn"}}),
        (
            "clip",
            (),
            {
                "ckpt_paths": [str(path)],
                "embedding_directory": [root],
                "clip_type": "stable-diffusion",
                "model_options": {},
            },
        ),
        (
            "clip",
            (),
            {
                "ckpt_paths": [str(path), str(path)],
                "embedding_directory": [root],
                "clip_type": "sdxl",
                "model_options": {},
            },
        ),
        ("vision", (str(path),), {}),
        ("style-model", (str(path),), {}),
        ("gligen", (str(path),), {}),
    ]
