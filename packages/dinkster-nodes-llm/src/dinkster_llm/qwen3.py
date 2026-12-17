"""Load a single-file Qwen3 text model from independently granted assets."""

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
)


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
        encoder = import_module("dinkster_runtime.qwen3").Qwen3TextEncoder
        return cls.outputs(CLIP=encoder(weights=weights, config=config, tokenizer=tokenizer))
