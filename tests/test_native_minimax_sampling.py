"""Native conditioning and AV latents cross the standard sampling nodes."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from dinkster_api.v1 import LocalAssetRef
from dinkster_conditioning.clip import CLIPTextEncode
from dinkster_inference_wire.conditioning_wire import (
    ConditioningCarrier,
    decode_conditioning_carrier,
    encode_conditioning_carrier,
)
from dinkster_memory import resident
from dinkster_minimax import EmptyMiniMaxH3LatentAV, MiniMaxH3ContextWindows, native
from dinkster_sampling.standard_sampling import KSampler
from dinkster_values.latent_codec import decode_latent, encode_latent


@pytest.mark.parametrize("freenoise", [True, False])
def test_native_context_is_request_local_and_rechecks_cached_assets(monkeypatch, freenoise):
    monkeypatch.setattr(resident, "_pool", resident.ResidentPool())
    revoked = set()
    calls = []

    def local_path(asset):
        if asset.binding in revoked:
            raise ValueError("revoked")
        return Path(asset.name)

    monkeypatch.setattr(LocalAssetRef, "local_path", local_path)
    monkeypatch.setattr(LocalAssetRef, "read_bytes", lambda _: b"{}")

    class Backend:
        def __init__(self, device_ordinal):
            self.device_ordinal = device_ordinal

    class Sampler:
        def __init__(self, path, *, backends):
            assert [b.device_ordinal for b in backends] == [0, 1]

        def sample_empty_av(self, pos, neg, **kw):
            assert pos.shape == (2, 3) and neg is None
            assert (kw["frames"], kw["height"], kw["width"], kw["audio_frames"]) == (12, 8, 12, 65)
            calls.append(kw["windows"])
            return (
                memoryview(bytes(4 * 24 * 12 * 8 * 12)).cast("f", (1, 24, 12, 8, 12)),
                memoryview(bytes(4 * 32 * 2 * 65)).cast("f", (1, 32, 2, 65)),
            )

    tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[1, 2]))
    encoder = SimpleNamespace(encode_buffer=lambda ids: memoryview(bytes(24)).cast("f", (2, 3)))
    modules = {
        "tokenizers": SimpleNamespace(
            Tokenizer=SimpleNamespace(from_buffer=lambda data: tokenizer)
        ),
        "dinkster_runtime": SimpleNamespace(
            DinksterBackend=Backend,
            DinksterDiffusionSampler=Sampler,
            DinksterQwen3VlEncoder=lambda backend, path: encoder,
        ),
    }
    monkeypatch.setattr(native, "import_module", modules.__getitem__)
    assets = {k: LocalAssetRef(k, k, 2, k) for k in ("model", "encoder", "tokenizer")}
    loaded = native.LoadNativeMiniMaxH3.execute(**assets, devices=2)
    base = loaded["MODEL"]
    windowed = MiniMaxH3ContextWindows.execute(
        model=base, context_length=22, context_overlap=5, fuse_method="pyramid", freenoise=freenoise
    )["MODEL"]
    latent = EmptyMiniMaxH3LatentAV.execute(width=192, height=128, length=39)["LATENT"]

    def encode():
        value = CLIPTextEncode.execute(clip=loaded["CLIP"], text="clouds")["CONDITIONING"]
        assert isinstance(value, ConditioningCarrier)
        return decode_conditioning_carrier(encode_conditioning_carrier(value))

    text = encode()

    def sample(model):
        return KSampler.execute(
            model=model,
            seed=42,
            steps=2,
            cfg=1.0,
            sampler_name="res_multistep",
            scheduler="simple",
            positive=text,
            negative=text,
            latent_image=decode_latent(encode_latent(latent)),
            denoise=1.0,
        )["LATENT"]

    assert sample(windowed) == sample(base) == latent
    assert calls[0]["temporal"]["context_length"] == 7
    assert calls[0]["temporal"]["context_overlap"] == 2
    assert calls[0]["temporal"]["freenoise"] is freenoise
    assert calls[1] is None
    revoked.add("model")
    with pytest.raises(ValueError, match="revoked"):
        sample(base)
    for name in ("encoder", "tokenizer"):
        revoked.clear()
        revoked.add(name)
        with pytest.raises(ValueError, match="revoked"):
            encode()
