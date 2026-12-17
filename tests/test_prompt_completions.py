"""Prompt suggestions follow the embedding mounts visible to their lookup."""

from pathlib import Path

import pytest
from dinkster_assets import MountDef, MountTable
from dinkster_pack_helpers.prompt_widget import embedding_names


def test_embedding_names_keep_tokenizer_paths_and_follow_live_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "mounts.json"
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    assert embedding_names() == []
    table = MountTable(snapshot)
    for name, kind, files in (
        ("first", "model/embedding", ("nested/z.pt", "a.safetensors", "readme.txt")),
        ("second", "model/embedding", ("nested/z.pt", "b.bin")),
        ("other", "model/checkpoint", ("not-an-embedding.pt",)),
    ):
        root = tmp_path / name
        root.mkdir()
        for filename in files:
            path = root / filename
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"embedding fixture")
        table.add(MountDef(id=name, path=root), kind=kind)
        table.scan(name)
    assert embedding_names() == ["a.safetensors", "nested/z.pt", "b.bin"]
    table.remove("first")
    assert embedding_names() == ["b.bin", "nested/z.pt"]
    (tmp_path / "second" / "b.bin").unlink()
    assert embedding_names() == ["nested/z.pt"]
