"""Load a single-file Qwen3 text model from independently granted assets."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any, cast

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
from dinkster_pack_helpers.native_memory import HostPlan, native_pool, native_runtime
from dinkster_pack_helpers.native_ranks import EncoderExecution

type Asset = AssetRef | LocalAssetRef


def _device() -> str:
    backend = os.environ.get("DK_BACKEND", "").strip().lower() or "auto"
    if backend == "auto":
        runtime = import_module("dinkster_runtime.patcher")
        backend = "cuda" if runtime.cuda_visible_device_count() else "cpu"
    if backend not in ("cuda", "cpu"):
        raise ValueError(f"Unsupported Qwen3 backend: {backend}")
    # A model with no Execution Preferences runs on worker-local ordinal zero.
    return "cuda:0" if backend == "cuda" else "cpu"


def _identity(asset: Asset) -> tuple[str, str]:
    asset.local_path()
    return ("verified", asset.digest) if isinstance(asset, AssetRef) else ("local", asset.binding)


@dataclass(frozen=True)
class NativeQwen3Decoder:
    """The Qwen3 language model as the engine of its text model.

    The call that generates plans it, loads it on the shared pool's devices and runs it:
    under the call's grant in a worker that manages memory, and with none for a direct
    caller. It stays the pool's between calls.
    """

    weights: Asset
    execution: EncoderExecution = EncoderExecution()

    def with_execution_preferences(
        self, *, max_gpus: int | None, strategy: str | None, device: int | None = None
    ) -> NativeQwen3Decoder:
        return replace(self, execution=self.execution.prefer(max_gpus, strategy, device))

    def native_host_plan(self) -> HostPlan:
        return self.execution.plan(
            json.dumps(["dinkster.llm.qwen3_decoder", _device(), _identity(self.weights)]),
            ({"kind": "qwen3_llm.generation", "path": self.weights.local_path()},),
        )

    def generate(self, prompt_ids: list[int], **sampling: Any) -> tuple[list[int], dict[str, Any]]:
        plan = self.native_host_plan()
        layout, path = plan.encoder, self.weights.local_path()
        name = f"Text model: {self.weights.name}"
        with native_pool.use_devices(layout.devices):
            backends, grant = native_pool.backends(layout.devices)
            engine = native_pool.obtain_model(
                plan.key,
                lambda: native_runtime().DinksterLlmEngine(
                    backends, path, grant=grant, mode=layout.split
                ),
                grant,
            )
            native_pool.model_loaded(engine)
            native_pool.label_model(engine, name)
            self.execution.report(name, layout)
            tokens, metrics = engine.generate(prompt_ids, grant=grant, **sampling)
        return tokens, metrics


def _text_key(weights: Asset, config: Asset, tokenizer: Asset) -> str:
    identities = [_identity(asset) for asset in (weights, config, tokenizer)]
    return json.dumps(["dinkster.llm.load_qwen3", _device(), identities])


def plan_reservations(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    if invocation.node_type == "dinkster.llm.load_qwen3":
        weights = invocation.inputs["weights"].resolve()
        config = invocation.inputs["config"].resolve()
        tokenizer = invocation.inputs["tokenizer"].resolve()
        if (
            not isinstance(weights, AssetRef | LocalAssetRef)
            or not isinstance(config, AssetRef | LocalAssetRef)
            or not isinstance(tokenizer, AssetRef | LocalAssetRef)
        ):
            raise TypeError("Qwen3 planning requires granted model, config and tokenizer assets")
        # The node keeps the tokenizer. The model loads with the call that generates.
        if default_pool().pin_for_invocation(_text_key(weights, config, tokenizer)):
            return ()
        return (ReservationRequest("ram", tokenizer.size),)
    if not invocation.node_type.startswith("dinkster.llm.") or "clip" not in invocation.inputs:
        return ()
    if invocation.inputs["clip"].meta.get("reservationPlan") is None:
        return ()
    if _device() == "cpu":
        # The shared pool reserves CUDA devices for a call, and this worker has the
        # model compute in host memory.
        raise MemoryError(
            "The Qwen3 text model runs on the CPU backend here, and a worker that manages "
            "memory grants native models CUDA devices only. Run it on a CUDA device, or "
            "outside a worker that manages memory"
        )
    decoder = cast("NativeQwen3Decoder", cast("Any", invocation.inputs["clip"].resolve()).engine)
    plan = decoder.native_host_plan()
    return native_pool.requests(plan.key, plan.weights, devices=plan.encoder.devices)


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
        key = _text_key(weights, config, tokenizer)
        encoder = import_module("dinkster_runtime.qwen3").Qwen3TextEncoder

        def load() -> object:
            clip = encoder(
                weights=weights,
                config=config,
                tokenizer=tokenizer,
                get_engine=lambda: NativeQwen3Decoder(weights),
            )
            # The model is the shared pool's resident once a call has loaded it, not one
            # this value holds, and the call that generates plans it.
            clip._dinkster_resident_refs = ()
            clip._dinkster_reservation_plan = "native"
            return clip

        # The tokenizer's serialized size estimates its in-memory tables.
        clip = obtain_resident(key, load, ram_bytes=lambda _: tokenizer.size)
        return cls.outputs(CLIP=clip)
