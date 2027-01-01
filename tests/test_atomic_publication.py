"""A lost or refused set response must never cause a second submission."""

from __future__ import annotations

import io
import json
import os
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from uuid import uuid4

import pytest
from dinkster_supervisor.environment_state import content_digest

from dinkster.registries import NamedRegistry, RegistryPublishError
from scripts import protected_publication
from scripts import publish_official_set as publisher
from scripts.check_publication_controls import prepare_fixture
from tests.registry_fixtures import _serve_artifacts
from tests.test_library_publication import _engine_and_base
from tests.test_protected_publication import _registry


@pytest.mark.skipif(
    os.name == "nt", reason="The publication journal requires POSIX directory fsync"
)
@pytest.mark.parametrize("failure", ["wrong-engine", "lost", "wrong-wheel", "rejected", "readback"])
def test_unconfirmed_set_is_not_resubmitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("ATOMIC_TEST_TOKEN", "test-only")
    engine, bases = _engine_and_base(tmp_path)
    fixture = tmp_path / "fixture"
    prepare_fixture(bases, fixture)
    files, _, activate = _registry(fixture)
    server = _serve_artifacts(files, [])
    request.addfinalizer(server.shutdown)
    endpoint = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(protected_publication, "REGISTRY", endpoint)
    monkeypatch.setattr(publisher, "REGISTRY", endpoint)
    inputs = (
        engine,
        fixture / "sources",
        list((fixture / "bases").glob("*/manifest.json")),
        list((fixture / "locks").glob("*.pack-lock.json")),
    )
    prepared = tmp_path / "prepared"
    proposal = publisher.publish_official_set(*inputs, prepared)["proposal"]
    journal = tmp_path / "operator-journal"
    journal.mkdir()
    (journal / "registry").write_text(publisher.REGISTRY)
    posts = []
    accepted = {}

    def indexed_engine(work: Path, identity: str) -> dict:
        manifest = engine / "release-manifest.json"
        assert identity == content_digest(manifest)
        return {} if failure == "wrong-engine" else json.loads(manifest.read_bytes())

    monkeypatch.setattr(publisher, "published_engine", indexed_engine)

    class Transport:
        def open(self, request, timeout):
            if request.get_method() == "GET":
                assert request.full_url == endpoint + "/v1/publish-sets/" + accepted["setId"]
                return io.BytesIO(json.dumps(accepted).encode())
            assert request.method == "POST"
            assert request.full_url == publisher.REGISTRY + "/v1/publish-sets"
            assert (journal / "unconfirmed.json").is_file()
            posts.append(request)
            message = BytesParser(policy=default).parsebytes(
                f"Content-Type: {request.get_header('Content-type')}\r\n\r\n".encode()
                + request.data
            )
            fields = {
                part.get_param("name", header="content-disposition"): part
                for part in message.iter_parts()
            }
            payload = fields["manifest"].get_payload(decode=True)
            assert isinstance(payload, bytes)
            manifest = json.loads(payload)
            assert set(fields) == {"manifest", *(m["archive"] for m in manifest["members"])}
            candidates = []
            for member in manifest["members"]:
                assert member["engine"] == {
                    "commit": "c" * 40,
                    "manifestDigest": content_digest(engine / "release-manifest.json"),
                }
                assert set(member["locks"]) == {"linux-cpu"}
                archive = fields[member["archive"]].get_payload(decode=True)
                filename = fields[member["archive"]].get_filename()
                assert filename and isinstance(archive, bytes)
                assert archive == (fixture / "sources" / filename).read_bytes()
                candidates.append(
                    dict(
                        candidateId=str(uuid4()),
                        packName=member["name"],
                        version=member["version"],
                        artifactDigest=member["locks"]["linux-cpu"]["artifactDigest"],
                        artifactSize=len(archive),
                        status="queued",
                    )
                )
            if failure == "lost":
                raise TimeoutError("submission outcome unknown")
            if failure == "wrong-wheel":
                candidates[0]["artifactDigest"] = "blake3:" + "0" * 64
            set_id = str(uuid4())
            if failure == "readback":
                for candidate in candidates:
                    activate(candidate["packName"])
                accepted.update(
                    setId=set_id,
                    status="accepted",
                    members=[member | {"status": "accepted"} for member in candidates],
                )
            return io.BytesIO(
                json.dumps(
                    dict(
                        setId=set_id,
                        status="rejected" if failure == "rejected" else "queued",
                        members=candidates,
                        reason=None,
                    )
                ).encode()
            )

    original = publisher.urllib.request.build_opener
    monkeypatch.setattr(
        publisher.urllib.request,
        "build_opener",
        lambda *args: (
            Transport() if args and isinstance(args[0], publisher._NoRedirect) else original(*args)
        ),
    )
    registry = NamedRegistry("", publisher.REGISTRY, token_env="ATOMIC_TEST_TOKEN")

    def publish(output: str):
        return publisher.publish_official_set(
            *inputs, tmp_path / output, registry=registry, journal=journal, allowance=proposal
        )

    if failure == "wrong-engine":
        with pytest.raises(RegistryPublishError, match="indexed engine"):
            publish("first")
        assert not posts and not (journal / "unconfirmed.json").exists()
        return
    if failure == "readback":
        assert publish("first")["state"] == "published"
        assert not (journal / "unconfirmed.json").exists()
        assert publish("resume")["setId"] == accepted["setId"]
        assert len(posts) == 1
        return
    with pytest.raises(TimeoutError if failure == "lost" else RegistryPublishError):
        publish("first")
    assert (journal / "unconfirmed.json").is_file()
    assert not list(journal.glob("*.active.json"))
    with pytest.raises(RegistryPublishError):
        publish("resume")
    assert len(posts) == 1
