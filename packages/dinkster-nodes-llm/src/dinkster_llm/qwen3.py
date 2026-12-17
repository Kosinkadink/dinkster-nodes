"""Load a single-file Qwen3 text model from independently granted assets."""

import json
import os
from collections.abc import Mapping
from importlib import import_module

from dinkster_api.v1 import (
    ASSET_TYPE,
    CLIP_TYPE,
    AssetRef,
    AssetWidget,
    InputSpec,
    LocalAssetRef,
    Node,
    NodeSchema,
    OutputSpec,
    TypeExpr,
    obtain_resident,
)

from .native_memory import native_pool


class LoadQwen3(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.llm.load_qwen3",
            display_name="Load Qwen3 Text Model",
            category="model/loaders",
            inputs=tuple(
                InputSpec(
                    name,
                    TypeExpr.concrete(ASSET_TYPE),
                    widget=AssetWidget(kind="model/text-encoder", accept=(extension,)),
                )
                for name, extension in (
                    ("weights", ".safetensors"),
                    ("config", ".json"),
                    ("tokenizer", ".json"),
                )
            ),
            outputs=(OutputSpec("CLIP", TypeExpr.concrete(CLIP_TYPE)),),
        )

    @classmethod
    def execute(
        cls,
        *,
        weights: AssetRef | LocalAssetRef,
        config: AssetRef | LocalAssetRef,
        tokenizer: AssetRef | LocalAssetRef,
    ) -> Mapping[str, object]:
        identities: list[tuple[str, str]] = []
        for asset in (weights, config, tokenizer):
            asset.local_path()
            identities.append(
                ("verified", asset.digest)
                if isinstance(asset, AssetRef)
                else ("local", asset.binding)
            )
        backend = os.environ.get("DK_BACKEND", "").strip().lower() or "auto"
        key = json.dumps(["dinkster.llm.load_qwen3", backend, identities])
        runtime = import_module("dinkster_runtime.patcher")
        encoder = import_module("dinkster_runtime.qwen3").Qwen3TextEncoder

        def get_engine() -> object:
            def load_engine() -> object:
                engine = runtime.DinksterLlmEngine(runtime.DinksterBackend(), weights.local_path())
                native_pool.track(engine.backend)
                return engine

            return obtain_resident(
                json.dumps(["dinkster.llm.qwen3_decoder", backend, identities[0]]),
                load_engine,
                # Native pools measure decoder storage; keep the resident reference
                # and its release gates without charging those same bytes twice.
                ram_bytes=lambda _: 0,
            )

        clip = obtain_resident(
            key,
            lambda: encoder(
                weights=weights, config=config, tokenizer=tokenizer, get_engine=get_engine
            ),
            # The tokenizer's serialized size estimates its in-memory tables.
            ram_bytes=lambda _: tokenizer.size,
        )
        return cls.outputs(CLIP=clip)
