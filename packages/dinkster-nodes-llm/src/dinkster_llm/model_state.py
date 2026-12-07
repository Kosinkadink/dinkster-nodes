"""Conversation snapshots loaded as assets and saved through mount authority."""

from __future__ import annotations

import importlib
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dinkster_api.v1 import (
    ASSET_TYPE,
    CORE_COMBO,
    CORE_STRING,
    MOUNT_TYPE,
    AssetError,
    AssetRef,
    AssetWidget,
    AssetWriter,
    ComboWidget,
    Editor,
    Input,
    LocalAssetRef,
    MountSnapshotWriter,
    MountWidget,
    Node,
    NodeSchema,
    Output,
    Row,
    SaveTargetWidget,
    TypeExpr,
    attach_saved_artifact,
    initialize_inference_process,
    with_identity_replacement,
)

MODEL_STATE_TYPE = "MODEL_STATE"
_STATE = TypeExpr.concrete(MODEL_STATE_TYPE)


class OpenModelState(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.llm.open_model_state",
                display_name="Load or create model state",
                category="model/state",
                description="Continue a saved conversation or start an empty model state.",
                search_terms=("KV cache", "conversation", "resume"),
                idempotent=False,
                body=(
                    Input(
                        "filename",
                        TypeExpr.concrete(ASSET_TYPE),
                        required=False,
                        widget=AssetWidget(
                            kind="model/model-states", accept=("application/octet-stream",)
                        ),
                        tooltip="Saved state asset. Leave empty to start a new conversation.",
                    ),
                    Input(
                        "mode",
                        TypeExpr.concrete(CORE_COMBO),
                        default="load state",
                        widget=ComboWidget(("load state", "create state")),
                        tooltip="Load the selected state, or start empty without changing it.",
                    ),
                    Output("model_state", _STATE),
                ),
            ),
            "OpenModelState",
        )

    @classmethod
    def execute(cls, *, filename: object = None, mode: str = "load state") -> Mapping[str, object]:
        initialize_inference_process()
        state = importlib.import_module("dinkster_inference.model_state").ModelState
        if mode not in ("load state", "create state"):
            raise ValueError(f"Unknown model state mode: {mode}")
        if mode == "create state" or filename is None:
            return cls.outputs(model_state=state())
        if not isinstance(filename, (AssetRef, LocalAssetRef)):
            raise TypeError("filename must be a saved model state asset")
        return cls.outputs(model_state=state.open(str(filename.local_path()), create="never"))


class SaveModelState(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.llm.save_model_state",
                display_name="Save model state",
                category="model/state",
                description="Write a conversation snapshot to an output mount as safetensors.",
                output_node=True,
                idempotent=False,
                body=(
                    Input("model_state", _STATE),
                    Row(
                        rows=(
                            Input(
                                "filename",
                                TypeExpr.concrete(CORE_STRING),
                                default="model_states/conversation",
                            ),
                            Input(
                                "mount",
                                TypeExpr.concrete(MOUNT_TYPE),
                                required=False,
                                default=None,
                                widget=MountWidget(),
                            ),
                        )
                    ),
                    Editor(
                        "target", SaveTargetWidget(writes={"mount": "mount", "name": "filename"})
                    ),
                    Output("model_state", _STATE),
                ),
            ),
            "SaveModelState",
        )

    @classmethod
    async def execute(
        cls,
        *,
        model_state: Any,
        filename: str = "model_states/conversation",
        mount: str | None = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
        if not snapshot:
            raise AssetError("saving requires DINKSTER_MOUNTS_SNAPSHOT")
        writer = AssetWriter(MountSnapshotWriter(snapshot))
        if filename.endswith(".safetensors"):
            filename = filename[: -len(".safetensors")]
        target = writer.output_target(filename, mount=mount)
        with tempfile.TemporaryDirectory(prefix="dinkster-model-state-") as directory:
            path = Path(directory) / "state.safetensors"
            await model_state.save_async(str(path))
            with path.open("rb") as source:
                ref = writer.save_stream(
                    target, source, suffix=".safetensors", limit=path.stat().st_size
                )
            attach_saved_artifact(ref.to_wire())
        return cls.outputs(model_state=model_state)
