"""Load a single-file Qwen3 text model from independently granted assets."""

import json
import os
from collections.abc import Mapping
from importlib import import_module

from dinkster_api.v1 import (
    AssetRef,
    AssetWidget,
    Input,
    InvocationView,
    LocalAssetRef,
    Node,
    NodeSchema,
    Output,
    ReservationRequest,
    default_pool,
    obtain_resident,
)
from dinkster_pack_helpers.declaration_types import ASSET, CLIP
from dinkster_pack_helpers.native_memory import native_pool, refuse_unported


def _device() -> str:
    backend = os.environ.get("DK_BACKEND", "").strip().lower() or "auto"
    if backend == "auto":
        runtime = import_module("dinkster_runtime.patcher")
        backend = "cuda" if runtime.cuda_visible_device_count() else "cpu"
    if backend not in ("cuda", "cpu"):
        raise ValueError(f"Unsupported Qwen3 backend: {backend}")
    # The single-backend loader opens worker-local ordinal zero.
    return "cuda:0" if backend == "cuda" else "cpu"


def _load_keys(
    device: str,
    weights: AssetRef | LocalAssetRef,
    config: AssetRef | LocalAssetRef,
    tokenizer: AssetRef | LocalAssetRef,
) -> tuple[str, str]:
    identities: list[tuple[str, str]] = []
    for asset in (weights, config, tokenizer):
        asset.local_path()
        identities.append(
            ("verified", asset.digest) if isinstance(asset, AssetRef) else ("local", asset.binding)
        )
    return (
        json.dumps(["dinkster.llm.load_qwen3", device, identities]),
        json.dumps(["dinkster.llm.qwen3_decoder", device, identities[0]]),
    )


def plan_reservations(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    if invocation.node_type != "dinkster.llm.load_qwen3":
        return ()
    weights = invocation.inputs["weights"].resolve()
    config = invocation.inputs["config"].resolve()
    tokenizer = invocation.inputs["tokenizer"].resolve()
    if (
        not isinstance(weights, AssetRef | LocalAssetRef)
        or not isinstance(config, AssetRef | LocalAssetRef)
        or not isinstance(tokenizer, AssetRef | LocalAssetRef)
    ):
        raise TypeError("Qwen3 planning requires granted model, config and tokenizer assets")
    device = _device()
    key, decoder_key = _load_keys(device, weights, config, tokenizer)
    pool = default_pool()
    if pool.pin_for_invocation(key):
        return ()
    if pool.pin_for_invocation(decoder_key):
        return (ReservationRequest("ram", tokenizer.size),)
    runtime = import_module("dinkster_runtime.patcher")
    estimate = runtime.DinksterLlmEngine.estimate_generation(
        weights.local_path(), devices=(device,)
    )
    host = ReservationRequest("ram", estimate["host_bytes"] + tokenizer.size)
    if device == "cpu":
        return (host,)
    return (host, ReservationRequest(f"vram:{device}", sum(estimate["devices"][device].values())))


def _direct_only() -> None:
    # The decoder opens its own backend and no grant bounds what it loads or generates
    # with, so only a direct caller gets it, whether it loads now or loaded earlier.
    refuse_unported("The Qwen3 text model")


class LoadQwen3(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.llm.load_qwen3",
            display_name="Load Qwen3 Text Model",
            category="model/loaders",
            body=(
                Input(
                    "weights",
                    ASSET,
                    widget=AssetWidget(kind="model/text-encoder", accept=(".safetensors",)),
                ),
                Input("config", ASSET, widget=AssetWidget(accept=(".json",))),
                Input("tokenizer", ASSET, widget=AssetWidget(accept=(".json",))),
                Output("CLIP", CLIP),
            ),
            occupies=("gpu",),
        )

    @classmethod
    def execute(
        cls,
        *,
        weights: AssetRef | LocalAssetRef,
        config: AssetRef | LocalAssetRef,
        tokenizer: AssetRef | LocalAssetRef,
    ) -> Mapping[str, object]:
        _direct_only()
        key, decoder_key = _load_keys(_device(), weights, config, tokenizer)
        runtime = import_module("dinkster_runtime.patcher")
        encoder = import_module("dinkster_runtime.qwen3").Qwen3TextEncoder

        def get_engine() -> object:
            _direct_only()

            def load_engine() -> object:
                engine = runtime.DinksterLlmEngine(runtime.DinksterBackend(), weights.local_path())
                native_pool.track(engine.backend)
                return engine

            return obtain_resident(
                decoder_key,
                load_engine,
                # Native pools measure decoder storage; keep the resident reference
                # and its release gates without charging those same bytes twice.
                ram_bytes=lambda _: 0,
            )

        clip = obtain_resident(
            key,
            lambda: encoder(
                weights=weights,
                config=config,
                tokenizer=tokenizer,
                get_engine=get_engine,
                authorize=_direct_only,
            ),
            # The tokenizer's serialized size estimates its in-memory tables.
            ram_bytes=lambda _: tokenizer.size,
        )
        return cls.outputs(CLIP=clip)
