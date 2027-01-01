"""Model-state snapshots retain conversation data through public asset boundaries."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import torch
from dinkster_api.v1 import AssetError, AssetRef, initialize_inference_process
from dinkster_assets import MountSnapshotResolver
from dinkster_model_families.llm.model_state import OpenModelState, SaveModelState
from dinkster_schema.reporting import capture_saved_artifacts


def test_saved_state_resumes_without_replacing_the_input_or_existing_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initialize_inference_process()
    output = tmp_path / "output"
    output.mkdir()
    index = output / ".dinkster-asset-index.json"
    index.write_text("{}")
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "mounts": [
                    {
                        "id": "output",
                        "root": str(output),
                        "index": str(index),
                        "mode": "readwrite",
                    }
                ],
                "outputMount": "output",
            }
        )
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    state = OpenModelState.execute(mode="create state")["model_state"]
    state.tensors["cache"] = torch.tensor([[1.0, -2.5], [7.25, 0.125]])
    state.metadata["conversation"] = [{"role": "user", "text": "first turn"}]
    with capture_saved_artifacts() as claims:
        saved = asyncio.run(SaveModelState.execute(model_state=state, filename="chat.safetensors"))
    assert saved["model_state"] is state
    asset = AssetRef.from_wire(claims[0], resolver=MountSnapshotResolver(snapshot))
    resumed = OpenModelState.execute(filename=asset)["model_state"]
    assert torch.equal(resumed.tensors["cache"], state.tensors["cache"])
    assert resumed.metadata == state.metadata
    resumed.metadata["conversation"].append({"role": "assistant", "text": "second turn"})
    with capture_saved_artifacts() as second:
        asyncio.run(SaveModelState.execute(model_state=resumed, filename="chat.safetensors"))
    assert claims[0]["virtualPath"] != second[0]["virtualPath"]
    original = OpenModelState.execute(filename=asset)["model_state"]
    assert original.metadata == state.metadata
    empty = OpenModelState.execute(filename=asset, mode="create state")["model_state"]
    assert empty.metadata == {} and empty.tensors == {}
    assert asset.local_path().name == "chat_00001.safetensors"


def test_model_state_save_cannot_escape_mount_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initialize_inference_process()
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "mounts": [{"id": "readonly", "root": str(tmp_path), "mode": "read"}],
                "outputMount": "readonly",
            }
        )
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    state = OpenModelState.execute()["model_state"]
    with capture_saved_artifacts(), pytest.raises(AssetError):
        asyncio.run(SaveModelState.execute(model_state=state, filename="chat"))
    snapshot.write_text(
        json.dumps(
            {
                "mounts": [{"id": "output", "root": str(tmp_path), "mode": "readwrite"}],
                "outputMount": "output",
            }
        )
    )
    with capture_saved_artifacts(), pytest.raises(AssetError):
        asyncio.run(SaveModelState.execute(model_state=state, filename="../outside"))
    with pytest.raises(TypeError, match="asset"):
        OpenModelState.execute(filename=str(tmp_path / "arbitrary.safetensors"))
