"""The Flux.1 dev text-to-image graph crosses the standard nodes into the native runtime."""

from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from dinkster_api.v1 import InvocationView, LocalAssetRef
from dinkster_conditioning.clip import CLIPTextEncode
from dinkster_conditioning.conditioning import ConditioningZeroOut
from dinkster_flux import native
from dinkster_flux.flux_conditioning import FluxDisableGuidance, FluxGuidance
from dinkster_latent.vae import VAEDecode
from dinkster_memory import resident
from dinkster_memory.reservations import plan_for_invocation
from dinkster_pack_helpers import native_memory
from dinkster_sampling.standard_sampling import KSampler
from dinkster_sd.latent_model_specific import EmptySD3LatentImage
from dinkster_values.latent_codec import decode_latent, encode_latent


def _asset(name):
    return LocalAssetRef("binding", name, 1, name)


def test_text_to_image_graph_reaches_the_runtime_and_returns_an_image(monkeypatch):
    rows = np.arange(3 * 4096, dtype="f").reshape(3, 4096) / 4096
    pooled = np.arange(768, dtype="f") / 768
    sampled = np.arange(16 * 8 * 12, dtype="f").reshape(1, 16, 8, 12) / 100
    pixels = np.linspace(-1.5, 1.5, 3 * 64 * 96, dtype="f").reshape(1, 3, 64, 96)
    calls = []

    def sample(positive, negative, **settings):
        settings.pop("progress")(1, settings["steps"])
        calls.append((positive, negative, settings))
        return memoryview(sampled)

    def decode(latent):
        np.testing.assert_array_equal(np.asarray(latent), sampled)
        return memoryview(pixels)

    engines = {
        "Text encoders": SimpleNamespace(
            encode=lambda text: (memoryview(rows), memoryview(pooled)) if text == "fox" else None
        ),
        "Diffusion": SimpleNamespace(sample=sample),
        "VAE": SimpleNamespace(decode=decode),
    }
    monkeypatch.setattr(native, "_key", lambda purpose, *assets: purpose)
    monkeypatch.setattr(native, "_resident", lambda key, name, load: engines[name.split(":")[0]])
    monkeypatch.setattr(native.native_pool, "use_devices", lambda _: nullcontext())
    monkeypatch.setattr(LocalAssetRef, "local_path", lambda self: Path(self.name))
    clip = native.NativeFluxClip(_asset("clip_l"), _asset("t5xxl"))
    model = native.NativeFluxModel(_asset("flux1-dev"))
    vae = native.NativeFluxVae(_asset("ae"))

    positive = CLIPTextEncode.execute(clip=clip, text="fox")["CONDITIONING"]
    assert isinstance(positive, list)
    negative = ConditioningZeroOut.execute(conditioning=positive)["CONDITIONING"]
    empty = EmptySD3LatentImage.execute(width=96, height=64, batch_size=1)["LATENT"]
    assert isinstance(empty, dict)

    def run(positive, cfg=1.0, latent=empty, **changed):
        settings = {"sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, **changed}
        return KSampler.execute(
            model=model,
            seed=7,
            steps=3,
            cfg=cfg,
            positive=positive,
            negative=negative,
            latent_image=decode_latent(encode_latent(latent)),
            **settings,
        )["LATENT"]

    latent = run(positive)
    (text, vector, guidance), unconditional, settings = calls.pop()
    np.testing.assert_array_equal(np.asarray(text), rows)
    np.testing.assert_array_equal(np.asarray(vector), pooled)
    # The graph has no guidance node, so the prompt carries ComfyUI's default.
    assert guidance == 3.5 and unconditional is None
    assert settings == {
        "height": 8,
        "width": 12,
        "seed": 7,
        "steps": 3,
        "cfg": 1.0,
        "sampler": "euler",
        "cancelled": None,
    }

    image = VAEDecode.execute(vae=vae, samples=decode_latent(encode_latent(latent)))["IMAGE"]
    np.testing.assert_allclose(
        np.asarray(image), np.clip((pixels + 1) / 2, 0, 1).transpose(0, 2, 3, 1), rtol=0, atol=1e-7
    )

    guided = FluxGuidance.execute(conditioning=positive, guidance=2.0)["CONDITIONING"]
    run(guided, cfg=2.0)
    (_, _, guidance), (text, vector, _), _ = calls.pop()
    assert guidance == 2.0
    assert not np.asarray(text).any() and not np.asarray(vector).any()

    unguided = FluxDisableGuidance.execute(conditioning=positive)["CONDITIONING"]
    for refused in (
        lambda: run(unguided),
        lambda: run([*positive, *positive]),
        lambda: run(positive, latent={**empty, "samples": empty["samples"].repeat(2, 1, 1, 1)}),
        lambda: run(positive, scheduler="beta"),
        lambda: run(positive, denoise=0.5),
    ):
        with pytest.raises(ValueError, match="Native|Expected one text"):
            refused()
    assert calls == []


def test_decode_names_its_weights_and_latent_for_the_runtime(monkeypatch):
    asked = []

    @contextmanager
    def admit_host(weights, **call):
        asked.append(weights)
        yield SimpleNamespace(required=37, persistent=300, loaded=lambda model: None)

    runtime = SimpleNamespace(admit_host=admit_host, cuda_device_capacity=lambda _: 1024)
    monkeypatch.setattr(native_memory, "import_module", lambda _: runtime)
    monkeypatch.setattr(native_memory, "default_pool", lambda: resident.ResidentPool())
    monkeypatch.setattr(native, "_key", lambda purpose, *assets: purpose)
    monkeypatch.setattr(LocalAssetRef, "local_path", lambda self: Path(self.name))
    vae = native.NativeFluxVae(_asset("ae"))
    shape = [1, 16, 128, 96]
    invocation = SimpleNamespace(
        node_type="decode", inputs={"samples": SimpleNamespace(meta={"shape": shape})}
    )
    assert isinstance(invocation, InvocationView)

    def plan():
        with ExitStack() as holds:
            return plan_for_invocation(
                lambda view: vae.plan_native_decode(view, "video"), invocation, holds
            )[0].required

    assert plan() == 37
    assert asked.pop() == [
        {"kind": "autoencoder_kl.decoder", "path": Path("ae"), "latent": [1, 128, 96]}
    ]
    shape.append(1)
    with pytest.raises(ValueError, match="image latents"):
        plan()
