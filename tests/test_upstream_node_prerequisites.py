"""Pack publication requires a public, immutable inference minimum with provenance."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from tools import upstream_node_prerequisites as prerequisites


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "fault",
    [None, "tag", "duplicate", "manifest", "commit", "version", "artifact", "wheel", "metadata"],
)
def test_published_api_binds_the_pinned_release_to_source_and_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool, fault: str | None
) -> None:
    commit = "a" * 40
    version = "0.0.19.dev1309" + ("+g" + commit if legacy else "")
    filename = f"dinkster_api-{version}-py3-none-any.whl"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(
            f"dinkster_api-{version}.dist-info/METADATA",
            f"Name: dinkster-api\nVersion: {'0.0.1' if fault == 'metadata' else version}\n",
        )
    wheel = data.getvalue()
    artifact = {
        "name": "other.whl" if fault == "artifact" else filename,
        "size": len(wheel),
        "sha256": hashlib.sha256(wheel).hexdigest(),
    }
    manifest = json.dumps(
        {
            "repository": "Kosinkadink/Dinkster",
            "commit": "b" * 40 if fault == "commit" else commit,
            "version": "0.0.1" if fault == "version" else version,
            "artifacts": [artifact],
        }
    ).encode()
    digest = hashlib.sha256(manifest).hexdigest()
    label = "2026-11-28-0.0.19.dev1309"
    tag = f"main-{label}-{digest[:8]}"
    pin = (
        "https://github.com/Kosinkadink/Dinkster/releases/download/"
        f"{'main-other-release' if fault == 'tag' else tag}/{filename}"
    )
    row = {
        "label": label,
        "sha256": digest,
        "commit": commit,
        "version": version,
        "path": f"engine/{label}-{digest[:8]}",
    }
    responses = {
        "https://releases.dinkster.org/engine/index.json": json.dumps(
            [row, row] if fault == "duplicate" else [row]
        ).encode(),
        f"https://releases.dinkster.org/{row['path']}/release-manifest.json": manifest
        + (b" " if fault == "manifest" else b""),
        pin: wheel + (b"changed" if fault == "wheel" else b""),
    }
    monkeypatch.setattr(prerequisites, "read_public", lambda url: responses[url])
    (tmp_path / "pyproject.toml").write_text(
        '[tool.dinkster.published]\ndinkster-api = { url = "' + pin + '" }\n'
    )
    if fault is not None:
        with pytest.raises(ValueError):
            prerequisites.published_api(tmp_path)
    else:
        assert prerequisites.published_api(tmp_path) == {
            "version": version,
            "url": pin,
            "sha256": artifact["sha256"],
            "commit": commit,
        }


def test_stable_tag_provenance_is_accepted_without_relaxing_its_schema() -> None:
    identity = {
        "version": "0.1.3",
        "sourceCommit": "a" * 40,
        "upstreamCommit": "b" * 40,
        "upstreamTag": "v0.45.1",
        "upstreamTagCommit": "b" * 40,
        "upstreamMergeBase": "c" * 40,
        "mainSourceCommit": "d" * 40,
        "releaseSource": "upstream-tag-branch",
        "adaptedTestSources": {"tests/example.py": "tests/example.py"},
        "excludedAdaptedTests": {},
    }

    assert prerequisites.tag_identity(json.dumps(identity), "0.1.3") == identity

    with pytest.raises(ValueError, match="invalid provenance"):
        prerequisites.tag_identity(json.dumps({**identity, "unexpected": True}), "0.1.3")
    with pytest.raises(ValueError, match="invalid provenance"):
        prerequisites.tag_identity(json.dumps({**identity, "version": "0.1.2"}), "0.1.3")


@pytest.mark.parametrize("fault", [None, "yanked", "digest", "tag", "source", "minimum"])
def test_pack_prerequisite_is_verified_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    identity = {
        "version": "0.1.3.dev7",
        "sourceCommit": "a" * 40,
        "upstreamCommit": "b" * 40,
    }
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(
            "dinkster_inference-0.1.3.dev7.dist-info/METADATA",
            "Name: dinkster-inference\nVersion: 0.1.3.dev7\n",
        )
        archive.writestr("dinkster_inference/_release.json", json.dumps(identity))
    payload = data.getvalue()
    record = {
        **identity,
        "url": "https://files.pythonhosted.org/inference.whl",
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "tagObject": "c" * 40,
    }
    document = {
        "urls": [
            {
                "url": record["url"],
                "size": record["size"],
                "digests": {"sha256": record["sha256"]},
                "packagetype": "bdist_wheel",
                "yanked": fault == "yanked",
            }
        ]
    }
    if fault == "digest":
        payload += b"changed"
    if fault == "source":
        record["sourceCommit"] = "d" * 40
    refs = (
        ("e" * 40 if fault == "tag" else record["tagObject"])
        + "\trefs/tags/v0.1.3.dev7\n"
        + record["sourceCommit"]
        + "\trefs/tags/v0.1.3.dev7^{}\n"
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: refs)
    monkeypatch.setattr(
        prerequisites,
        "read_public",
        lambda url, *args: payload if url == record["url"] else json.dumps(document).encode(),
    )
    (tmp_path / "upstream-node-prerequisites.json").write_text(
        json.dumps(
            {
                "nodes": {
                    "ExampleNode": {"upstream": identity["upstreamCommit"], "inference": record}
                }
            }
        )
    )
    requirement = "dinkster-inference>=0.1.3.dev7,<0.2"
    if fault == "minimum":
        requirement = "dinkster-inference>=0.1.2,<0.2"
    if fault is None:
        prerequisites.verify_pack_prerequisites(tmp_path, (requirement,))
    else:
        with pytest.raises(ValueError):
            prerequisites.verify_pack_prerequisites(tmp_path, (requirement,))
