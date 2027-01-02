"""Prepare and publish one reviewed atomic set with durable, fail-closed recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from uuid import UUID

from dinkster_registry import Lockfile, artifact_digest
from dinkster_supervisor.environment_state import content_digest

from dinkster.registries import NamedRegistry, RegistryPublishError
from scripts.prepare_official_publication import published_engine
from scripts.prepare_stable_selection import retain
from scripts.protected_publication import (
    REGISTRY,
    _readback,
    _record_exists,
    _sync_directory,
    publication_writer,
    record_intent,
)
from scripts.publish_official_packs import HELPER, publish_official_packs


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RegistryPublishError("publication requests must not redirect")


def _receipt(document: dict, rows: list[dict], previous: dict | None = None) -> None:
    """Bind every candidate identity to the intended wheel and the original receipt."""
    try:
        UUID(document["setId"])
        members = document["members"]
        expected = {row["pack"]: row for row in rows}
        if len(members) != len(expected) or {m["packName"] for m in members} != expected.keys():
            raise ValueError("set membership differs")
        ids = set()
        for member in members:
            UUID(member["candidateId"])
            ids.add(member["candidateId"])
            row = expected[member["packName"]]
            if (
                member["version"] != row["version"]
                or member["artifactDigest"] != row["artifactDigest"]
                or member["artifactSize"] != row["size"]
            ):
                raise ValueError("set candidate differs from intended wheel")
        if len(ids) != len(expected):
            raise ValueError("duplicate candidate identity")
        if previous is not None and (
            document["setId"] != previous["setId"]
            or {m["packName"]: m["candidateId"] for m in members}
            != {m["packName"]: m["candidateId"] for m in previous["members"]}
        ):
            raise ValueError("set identity changed after submission")
        if document["status"] not in {"queued", "accepted", "rejected", "expired"}:
            raise ValueError("unknown set status")
        if any(
            m["status"]
            not in {"queued", "retrying", "scanning", "review", "rejected", "promoting", "accepted"}
            for m in members
        ):
            raise ValueError("unknown candidate status")
        if document["status"] in {"rejected", "expired"} or any(
            m["status"] in {"rejected", "review"} for m in members
        ):
            raise ValueError(f"set refused: {document.get('reason')}; {members}")
        if document["status"] == "accepted" and any(m["status"] != "accepted" for m in members):
            raise ValueError("accepted set has unaccepted members")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise RegistryPublishError(f"invalid or refused publish set (not retried): {exc}") from exc


def publish_official_set(
    release: Path,
    sources: Path,
    base_manifests: Sequence[Path],
    pack_locks: Sequence[Path],
    output: Path,
    *,
    registry: NamedRegistry | None = None,
    journal: Path | None = None,
    allowance: str = "",
    activation_timeout: float = 600,
) -> dict:
    """No credential object means preparation only; an ambiguous POST is never retried.

    The operator creates the POSIX journal, including its registry file. A saved receipt
    resumes GET polling only. A lost receipt requires operator reconciliation, even though
    the server supports binding-based replay: rejected sets can otherwise be resubmitted.
    """
    rows = cast(
        "list[dict]",
        publish_official_packs(release, sources, base_manifests, pack_locks, output),
    )
    engine_path = release / "release-manifest.json"
    engine = json.loads(engine_path.read_bytes())
    if "linux-cpu" not in engine["dependencies"]:
        raise ValueError("atomic official publication requires linux-cpu")
    binding = {"commit": engine["commit"], "manifestDigest": content_digest(engine_path)}
    members = []
    archives = []
    for index, row in enumerate(rows):
        archive = sources / f"{row['pack'].replace('-', '_')}-{row['version']}-py3-none-any.whl"
        data = archive.read_bytes()
        row["size"] = len(data)
        if artifact_digest(data) != row["artifactDigest"]:
            raise ValueError("source wheel changed during preparation")
        if not 1 <= len(data) <= 64 * 1024 * 1024:
            raise ValueError("set wheel exceeds registry size bounds")
        locks = json.loads(Path(row["locks"]).read_bytes())
        if len(json.dumps(locks).encode()) > 8 * 1024 * 1024:
            raise ValueError("member locks exceed registry size bounds")
        field = f"wheel{index}"
        members.append(
            dict(
                name=row["pack"], version=row["version"], archive=field, locks=locks, engine=binding
            )
        )
        archives.append((field, archive.name, data))
    if not 1 <= len(members) <= 64:
        raise ValueError("official set requires 1 through 64 members")
    manifest = json.dumps({"members": members}, sort_keys=True, separators=(",", ":")).encode()
    identity = {
        "registry": REGISTRY,
        "manifest": json.loads(manifest),
        "archives": {name: hashlib.sha256(data).hexdigest() for _, name, data in archives},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    proposal = f"sha256:{digest}"
    (output / "proposed-set.txt").write_text(proposal + "\n", encoding="ascii")
    (output / "set-manifest.json").write_bytes(manifest)
    if registry is None:
        return dict(proposal=proposal, members=len(members), state="prepared")
    if registry.endpoint != REGISTRY or allowance != proposal or journal is None:
        raise RegistryPublishError("requires official registry, journal and exact reviewed set")
    token = registry.token()
    if not token:
        raise RegistryPublishError("missing publisher credential")
    boundary = "dinkster-set-" + digest
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="manifest"\r\n'
        "Content-Type: application/json\r\n\r\n".encode()
        + manifest
        + b"\r\n"
    ]
    for field, filename, data in archives:
        if boundary.encode() in data:
            raise ValueError("multipart boundary occurs in wheel")
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
            f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    if len(body) > 128 * 1024 * 1024:
        raise ValueError("multipart set exceeds registry size bound")
    headers = {"Authorization": f"Bearer {token}", "Cache-Control": "no-cache"}
    opener = urllib.request.build_opener(_NoRedirect())
    with publication_writer(journal, reconcile=True) as intent:
        saved = journal / f"set-{digest}.receipt.json"
        confirmed = journal / f"set-{digest}.active.json"
        if _record_exists(intent) and json.loads(intent.read_bytes()) != identity:
            raise RegistryPublishError(
                "outstanding intent differs; operator reconciliation required"
            )
        if _record_exists(confirmed) and json.loads(confirmed.read_bytes()) != identity:
            raise RegistryPublishError("confirmed intent differs from reviewed set")
        if _record_exists(saved):
            receipt = json.loads(saved.read_bytes())
        else:
            if _record_exists(intent) or _record_exists(confirmed):
                raise RegistryPublishError("receipt missing; reconcile without resubmitting")
            with tempfile.TemporaryDirectory(dir=output.parent) as directory:
                if published_engine(Path(directory), binding["manifestDigest"]) != engine:
                    raise RegistryPublishError("indexed engine differs from the reviewed release")
            record_intent(intent, identity)
            request = urllib.request.Request(
                REGISTRY + "/v1/publish-sets",
                data=body,
                headers=headers | {"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            # Persist any parseable receipt before interpreting it. All failures leave intent.
            with opener.open(request, timeout=60) as response:
                receipt = json.load(response)
            record_intent(saved, receipt)
        _receipt(receipt, rows)
        deadline = time.monotonic() + activation_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RegistryPublishError("set activation timed out; resume GET, never resubmit")
            request = urllib.request.Request(
                REGISTRY + "/v1/publish-sets/" + str(UUID(receipt["setId"])), headers=headers
            )
            with opener.open(request, timeout=min(60, remaining)) as response:
                status = json.load(response)
            _receipt(status, rows, receipt)
            (output / "set-status.json").write_text(json.dumps(status, indent=2) + "\n")
            if status["status"] == "accepted":
                break
            time.sleep(max(0, min(2, deadline - time.monotonic())))
        # API readback validates official provenance and exact archive/base/lock bindings.
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            work = Path(directory)
            candidates = frozenset(row["pack"] for row in rows)
            # An unchanged library belongs to validation, never to the submitted receipt.
            pins = {
                package["version"]
                for member in members
                for binding in member["locks"].values()
                for package in binding["lock"]["packages"]
                if package["name"] == HELPER
            }
            if HELPER not in candidates and pins:
                if len(pins) != 1:
                    raise ValueError("accepted set has conflicting helper pins")
                catalog = Lockfile.from_record_json((sources / "official-packs.lock").read_text())
                sources = work / "sources"
                sources.mkdir()
                (work / "locks").mkdir()
                for _, filename, data in archives:
                    (sources / filename).write_bytes(data)
                providers = retain(NamedRegistry("", REGISTRY), work, {HELPER: pins.pop()}, engine)
                (sources / "official-packs.lock").write_text(
                    Lockfile.of([*catalog.packs, *providers]).record_json()
                )
                pack_locks = [*pack_locks, *(work / "locks").glob("*.pack-lock.json")]
            readback = publish_official_packs(
                release,
                sources,
                base_manifests,
                pack_locks,
                work / "readback",
                preflight_registry=REGISTRY,
                candidate_releases=candidates,
            )
            if any(row["state"] != "active" for row in readback):
                raise RegistryPublishError("accepted set is not fully ACTIVE in public API")
            _readback(cast("list[dict]", readback), sources, None, [row["pack"] for row in rows])
        if _record_exists(intent):
            intent.replace(confirmed)
            _sync_directory(journal)
        elif not _record_exists(confirmed) or json.loads(confirmed.read_bytes()) != identity:
            raise RegistryPublishError("confirmed set has no matching durable intent")
        return dict(proposal=proposal, setId=receipt["setId"], state="published", members=len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--base-manifest", required=True, action="append", type=Path)
    parser.add_argument("--pack-lock", required=True, action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--allow-set", default="")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            publish_official_set(
                args.release,
                args.sources,
                args.base_manifest,
                args.pack_lock,
                args.output,
                registry=NamedRegistry("", REGISTRY, token_env="DINKSTER_REGISTRY_TOKEN")
                if args.publish
                else None,
                journal=args.journal,
                allowance=args.allow_set,
            )
        )
    )
