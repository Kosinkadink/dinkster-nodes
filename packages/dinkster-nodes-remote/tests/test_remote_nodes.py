from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import ssl
import sys
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from aiohttp import web
from dinkster_api.v1 import (
    IMAGE_TYPE,
    MASK_TYPE,
    AssetError,
    AssetRef,
    AssetVault,
    Choice,
    Input,
    NodeSchema,
    Option,
    Output,
    Record,
    TypeExpr,
    TypeRegistry,
    annotate_mask,
    digest_bytes,
    encode_image_array,
    schema_signature,
    schema_to_wire,
)
from dinkster_assets.declared import use_produced_output_job
from dinkster_graph import Graph, GraphNode
from dinkster_nodes_remote.catalog import CatalogClient, CatalogError, parse_catalog
from dinkster_nodes_remote.runtime import (
    GatewayError,
    RemoteConfig,
    RemoteRuntime,
    build_node_classes,
)
from dinkster_schema import use_reporter
from dinkster_workers import ExecutionContext, use_execution_context
from PIL import Image

IMAGE = TypeExpr.asset_of(TypeExpr.concrete("IMAGE"))
STRING = TypeExpr.concrete("STRING")
RECORDED_GATEWAY_FIXTURE = Path(__file__).parent / "fixtures" / "gateway_session.json"


def remote_schema(node_type: str = "dinkster.remote.image", version: int = 1) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        version=version,
        display_name="Remote Image",
        category="remote",
        body=(
            Input("prompt", STRING),
            Input("source", IMAGE, required=False),
            Output("image", IMAGE),
        ),
        idempotent=False,
        io_bound=True,
        emits_previews=True,
    )


def catalog_payload(
    *schemas: NodeSchema,
    epoch: int = 1,
    schema_wire: int = 2,
) -> dict[str, object]:
    nodes: dict[str, object] = {}
    for schema in schemas:
        nodes[schema.node_type] = {
            "nodeType": schema.node_type,
            "latestVersion": schema.version,
            "schemaVersions": {
                str(schema.version): {
                    "schema": schema_to_wire(schema, wire_version=schema_wire),
                    "signature": schema_signature(schema),
                }
            },
        }
    return {"catalogEpoch": epoch, "schemaWire": schema_wire, "nodes": nodes}


def config(base_url: str, cache: Path, *, token: str = "session-token") -> RemoteConfig:
    return RemoteConfig(
        catalog_base=base_url,
        gateway_base=base_url,
        cache_path=cache,
        token=token,
        token_file=None,
        catalog_poll_interval=0.02,
        image_poll_interval=0.01,
        video_poll_interval=0.02,
        request_timeout=1,
        max_retries=2,
        max_retry_after=0.1,
    )


class FakeGateway:
    def __init__(
        self,
        *schemas: NodeSchema,
        recording: Mapping[str, object] | None = None,
        tls: ssl.SSLContext | None = None,
    ) -> None:
        self.tls = tls
        self.schemas = schemas or (remote_schema(),)
        self.recording = recording
        self.epoch = 1
        self.environment = "production"
        self.environment_status = 200
        self.environment_payload: object | None = None
        self.catalog_etag = '"catalog-1"'
        self.epoch_etag = '"epoch-1"'
        self.catalog_status = 200
        self.submit_failures = 0
        self.submit_error: tuple[int, str, bool, str | None] | None = None
        self.run_forever = False
        self.output_bytes = b"verified remote image"
        self.preview_bytes = b"preview"
        self.output_digest: str | None = None
        self.submissions: list[dict[str, object]] = []
        self.idempotency_keys: list[str] = []
        self.partner_headers: list[tuple[str | None, str | None]] = []
        self.uploads: list[tuple[str | None, bytes]] = []
        self.catalog_headers: list[str | None] = []
        self.catalog_authorizations: list[str | None] = []
        self.catalog_scopes: dict[str, tuple[NodeSchema, ...]] | None = None
        self.accepted_token = "session-token"
        self.epoch_headers: list[str | None] = []
        self.download_authorizations: list[str | None] = []
        self.downloads: list[str] = []
        self.requests: list[tuple[str, str]] = []
        self.cancelled = asyncio.Event()
        self.submitted = asyncio.Event()
        self.polled = asyncio.Event()
        self._runner: web.AppRunner | None = None
        self.base_url = ""

    async def __aenter__(self) -> FakeGateway:
        @web.middleware
        async def record(
            request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
        ) -> web.StreamResponse:
            self.requests.append((request.method, request.path))
            return await handler(request)

        app = web.Application(middlewares=[record])

        async def environment_document(request: web.Request) -> web.Response:
            assert "Authorization" not in request.headers
            assert "X-Dinkster-Partner-Mode" not in request.headers
            assert "X-Dinkster-Fake-Outcome" not in request.headers
            return web.json_response(
                self.environment_payload
                if self.environment_payload is not None
                else {"environment": self.environment},
                status=self.environment_status,
            )

        app.router.add_get("/.well-known/dinkster-environment", environment_document)
        app.router.add_get("/catalog/nodes", self._catalog)
        app.router.add_get("/catalog/epoch", self._epoch)
        app.router.add_post("/v1/uploads", self._upload)
        app.router.add_post("/v1/jobs", self._submit)
        app.router.add_get("/v1/jobs/{job_id}", self._poll)
        app.router.add_delete("/v1/jobs/{job_id}", self._cancel)
        app.router.add_get("/download/{kind}", self._download)
        app.router.add_get("/v1/downloads/{job_id}/{name}", self._download_recorded)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0, ssl_context=self.tls)
        await site.start()
        assert self._runner.addresses
        port = int(self._runner.addresses[0][1])
        scheme = "https" if self.tls is not None else "http"
        self.base_url = f"{scheme}://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *_args: object) -> None:
        assert self._runner is not None
        await self._runner.cleanup()

    def replace_catalog(self, *schemas: NodeSchema) -> None:
        self.schemas = schemas
        self.epoch += 1
        self.catalog_etag = f'"catalog-{self.epoch}"'
        self.epoch_etag = f'"epoch-{self.epoch}"'

    def _authorized(self, request: web.Request) -> web.Response | None:
        if request.path != "/v1/jobs" or request.method != "POST":
            assert "X-Dinkster-Partner-Mode" not in request.headers
            assert "X-Dinkster-Fake-Outcome" not in request.headers
        if request.headers.get("Authorization") == f"Bearer {self.accepted_token}":
            return None
        return web.json_response(
            {
                "error": {
                    "code": "unauthenticated",
                    "source": "gateway",
                    "retryable": False,
                    "message": "session required",
                }
            },
            status=401,
        )

    async def _catalog(self, request: web.Request) -> web.Response:
        self.catalog_headers.append(request.headers.get("If-None-Match"))
        authorization = request.headers.get("Authorization")
        self.catalog_authorizations.append(authorization)
        assert request.query.get("wire") == "2"
        schemas = self.schemas
        if self.catalog_scopes is not None and authorization is not None:
            if authorization not in self.catalog_scopes:
                return web.Response(status=401)
            schemas = self.catalog_scopes[authorization]
        if self.catalog_status != 200:
            return web.Response(status=self.catalog_status)
        if request.headers.get("If-None-Match") == self.catalog_etag:
            return web.Response(status=304)
        if self.recording is not None:
            return web.json_response(
                cast("dict[str, object]", self.recording["catalog"]),
                headers={"ETag": self.catalog_etag},
            )
        return web.json_response(
            catalog_payload(*schemas, epoch=self.epoch),
            headers={"ETag": self.catalog_etag},
        )

    async def _epoch(self, request: web.Request) -> web.Response:
        self.epoch_headers.append(request.headers.get("If-None-Match"))
        if request.headers.get("If-None-Match") == self.epoch_etag:
            return web.Response(status=304)
        return web.json_response({"catalogEpoch": self.epoch}, headers={"ETag": self.epoch_etag})

    async def _upload(self, request: web.Request) -> web.Response:
        refused = self._authorized(request)
        if refused is not None:
            return refused
        body = await request.read()
        digest = request.headers.get("X-Dinkster-Digest")
        self.uploads.append((digest, body))
        return web.json_response({"digest": digest}, status=201)

    def _descriptor(self, kind: str, data: bytes) -> dict[str, object]:
        digest = (
            self.output_digest if kind == "output" and self.output_digest else digest_bytes(data)
        )
        return {
            "digest": digest,
            "size": len(data),
            "name": f"{kind}.bin",
            "mediaType": "image/png",
            "downloadUrl": f"{self.base_url}/download/{kind}",
            "width": 2,
            "height": 1,
            "stream": "main" if kind == "preview" else None,
            "frameIndex": 0 if kind == "preview" else None,
            "frameCount": 4 if kind == "preview" else None,
            "fps": 12.5 if kind == "preview" else None,
        }

    async def _submit(self, request: web.Request) -> web.Response:
        refused = self._authorized(request)
        if refused is not None:
            return refused
        body = cast("dict[str, object]", await request.json())
        self.submissions.append(body)
        self.idempotency_keys.append(request.headers.get("Idempotency-Key", ""))
        self.partner_headers.append(
            (
                request.headers.get("X-Dinkster-Partner-Mode"),
                request.headers.get("X-Dinkster-Fake-Outcome"),
            )
        )
        if self.recording is not None:
            encoded = json.dumps(self.recording["submit"]).replace("{base_url}", self.base_url)
            return web.json_response(cast("dict[str, object]", json.loads(encoded)), status=202)
        if self.submit_failures:
            self.submit_failures -= 1
            return web.json_response(
                {
                    "error": {
                        "code": "partner_unavailable",
                        "source": "gateway",
                        "retryable": True,
                        "message": "temporary upstream outage",
                    }
                },
                status=503,
                headers={"Retry-After": "0"},
            )
        if self.submit_error is not None:
            status, code, retryable, retry_after = self.submit_error
            headers = {"Retry-After": retry_after} if retry_after is not None else None
            return web.json_response(
                {
                    "error": {
                        "code": code,
                        "source": "gateway",
                        "retryable": retryable,
                        "message": f"fake {code}",
                    }
                },
                status=status,
                headers=headers,
            )
        self.submitted.set()
        return web.json_response(
            {
                "job": {
                    "jobId": "job-1",
                    "state": "running",
                    "progress": {"step": 1, "total": 2, "text": "remote"},
                    "preview": self._descriptor("preview", self.preview_bytes),
                }
            },
            status=202,
        )

    async def _poll(self, request: web.Request) -> web.Response:
        refused = self._authorized(request)
        if refused is not None:
            return refused
        self.polled.set()
        if self.recording is not None:
            encoded = json.dumps(self.recording["poll"]).replace("{base_url}", self.base_url)
            return web.json_response(cast("dict[str, object]", json.loads(encoded)))
        if self.run_forever:
            return web.json_response({"jobId": "job-1", "state": "running"})
        return web.json_response(
            {
                "jobId": "job-1",
                "state": "succeeded",
                "progress": {"step": 2, "total": 2},
                "outputs": {"image": self._descriptor("output", self.output_bytes)},
            }
        )

    async def _cancel(self, request: web.Request) -> web.Response:
        refused = self._authorized(request)
        if refused is not None:
            return refused
        self.cancelled.set()
        return web.json_response({"jobId": request.match_info["job_id"], "state": "cancelled"})

    async def _download(self, request: web.Request) -> web.Response:
        self.download_authorizations.append(request.headers.get("Authorization"))
        kind = request.match_info["kind"]
        if self.recording is None:
            data = self.preview_bytes if kind == "preview" else self.output_bytes
        else:
            assets = cast("Mapping[str, object]", self.recording["assets"])
            data = base64.b64decode(cast("str", assets[kind]))
        return web.Response(body=data, content_type="image/png")

    async def _download_recorded(self, request: web.Request) -> web.Response:
        self.download_authorizations.append(request.headers.get("Authorization"))
        self.downloads.append(request.path_qs)
        assets = cast(
            "Mapping[str, object]", cast("Mapping[str, object]", self.recording)["assets"]
        )
        return web.Response(
            body=base64.b64decode(cast("str", assets["output"])), content_type="image/png"
        )


def input_asset(root: Path, data: bytes = b"input image") -> AssetRef:
    vault = AssetVault(root)
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    return AssetRef(digest, "input.png", len(data), "image/png", resolver=vault)


def test_native_references_preserve_pixels_and_refuse_batch_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        mask_type = TypeExpr.asset_of(TypeExpr.concrete("MASK"))
        schema = NodeSchema(
            "dinkster.remote.references",
            body=(
                Input("source", IMAGE, accepts_list=True),
                Input(
                    "mask",
                    mask_type,
                    required=False,
                    mask_polarity="coverage",
                    mask_semantic="selection",
                ),
                Output("image", IMAGE),
            ),
            io_bound=True,
            idempotent=False,
        )
        pixels = np.zeros((1, 2, 3, 3), dtype=np.float32)
        pixels[0, 0, 1] = [1, 0.5, 0]
        coverage = annotate_mask(
            np.array([[0, 0.25, 1], [0.75, 0.5, 0]], dtype=np.float32),
            polarity="coverage",
            semantic="selection",
        )
        monkeypatch.setenv("DINKSTER_PACK_SCRATCH", str(tmp_path / "scratch"))
        async with FakeGateway(schema) as gateway:
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog.json")
            )
            registry = TypeRegistry()
            runtime.register_types(registry)
            received_image = registry.spec(IMAGE_TYPE).decode(encode_image_array(pixels))
            received_mask = registry.spec(MASK_TYPE).decode(encode_image_array(coverage))
            with use_produced_output_job("references", 1):
                await runtime.invoke(
                    runtime.snapshot.schemas[0], {"source": [received_image], "mask": received_mask}
                )
                submission = cast(dict[str, object], gateway.submissions[-1]["inputs"])
                uploaded = dict(gateway.uploads)
                mask = cast(dict[str, object], submission["mask"])
                source = cast(list[dict[str, object]], submission["source"])[0]
                with Image.open(io.BytesIO(uploaded[cast(str, mask["digest"])])) as image:
                    assert image.mode == "L" and image.size == (3, 2)
                    assert np.asarray(image).tolist() == [[0, 64, 255], [191, 128, 0]]
                with Image.open(io.BytesIO(uploaded[cast(str, source["digest"])])) as image:
                    assert image.size == (3, 2)
                    assert np.asarray(image).tolist() == [
                        [[0, 0, 0], [255, 128, 0], [0, 0, 0]],
                        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                    ]
                with pytest.raises(GatewayError, match="exactly one frame"):
                    await runtime.invoke(
                        runtime.snapshot.schemas[0], {"source": np.repeat(pixels, 2, axis=0)}
                    )
                assert len(gateway.submissions) == 1

    asyncio.run(scenario())


def test_catalog_enforces_remote_schema_invariants_and_isolates_bad_entries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    valid = remote_schema()
    payload = catalog_payload(valid)
    nodes = cast("dict[str, object]", payload["nodes"])
    nodes["outside.remote"] = {
        "nodeType": "outside.remote",
        "latestVersion": 1,
        "schemaVersions": {"1": {"schema": {}, "signature": "bad"}},
    }

    snapshot = parse_catalog(payload)

    assert [entry.schema.node_type for entry in snapshot.schemas] == [valid.node_type]
    assert "skipping malformed remote catalog entry" in caplog.text
    for invalid in (
        replace(valid, io_bound=False),
        replace(valid, idempotent=True),
        replace(valid, io_bound=False, occupies=("gpu",)),
        replace(valid, node_type="other.remote.image"),
    ):
        assert parse_catalog(catalog_payload(invalid)).schemas == ()
    snapshot = parse_catalog(catalog_payload(valid))
    assert snapshot.schema_wire == 2
    wrong_entry_wire = catalog_payload(valid)
    wrong_nodes = cast("dict[str, object]", wrong_entry_wire["nodes"])
    wrong_entry = cast("dict[str, object]", wrong_nodes[valid.node_type])
    wrong_versions = cast("dict[str, object]", wrong_entry["schemaVersions"])
    wrong_version = cast("dict[str, object]", wrong_versions["1"])
    wrong_version["schema"] = {**schema_to_wire(valid), "schemaVersion": 3}
    assert parse_catalog(wrong_entry_wire).schemas == ()
    with pytest.raises(CatalogError, match="unsupported schema wire"):
        parse_catalog({**catalog_payload(valid), "schemaWire": 3})


@pytest.mark.parametrize("input_values", [False, True])
def test_dynamic_node_classes_keep_their_own_catalog_schema(
    tmp_path: Path, input_values: bool
) -> None:
    runtime = RemoteRuntime(config("", tmp_path / "unused"))
    one = replace(remote_schema("dinkster.remote.one"), input_values=input_values)
    runtime.snapshot = parse_catalog(catalog_payload(one, remote_schema("dinkster.remote.two")))

    nodes = build_node_classes(runtime)

    assert [node.define_schema().node_type for node in nodes] == [
        "dinkster.remote.one",
        "dinkster.remote.two",
    ]
    assert nodes[0].define_schema() == replace(one, input_values=False)
    assert runtime.snapshot.schemas[0].schema == one


def test_catalog_envelope_hook_runs_on_gateway_not_local_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import TypeRegistry, register_core_types
    from dinkster_workers import InProcessWorker

    async def scenario() -> None:
        async with FakeGateway() as gateway:
            schema = replace(remote_schema(), input_values=True)
            gateway.replace_catalog(schema)
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog.json")
            )
            nodes = build_node_classes(runtime)
            registry = TypeRegistry()
            register_core_types(registry)
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "output-vault"))
            runtime.register_types(registry)
            engine = Engine(
                schemas=build_schemas(nodes),
                registry=registry,
                worker=InProcessWorker(build_node_types(nodes), registry),
                cache=MemoryLRUCache(),
            )
            graph = Graph({"remote": GraphNode(schema.node_type, {"prompt": "hello"})})
            result = await engine.run(graph, ["remote"])
            output = result.outputs["remote"]["image"].resolve()
            assert isinstance(output, AssetRef)
            assert output.read_bytes() == gateway.output_bytes
            assert gateway.submissions[0]["inputs"] == {"prompt": "hello"}
            assert gateway.submissions[0]["schemaSignature"] == schema_signature(schema)

    asyncio.run(scenario())


@pytest.mark.parametrize(("selected", "reported"), [("production", "qa"), ("qa", "production")])
def test_environment_mismatch_disables_cached_and_live_remote_nodes(
    tmp_path: Path, selected: str, reported: str, caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            cache = tmp_path / "catalog.json"
            gateway.environment = selected
            selected_config = replace(
                config(gateway.base_url, cache, token=""), environment=selected
            )
            before = await asyncio.to_thread(RemoteRuntime, selected_config)
            assert before.snapshot.schemas
            assert cache.is_file()
            remote = before.snapshot.schemas[0]
            gateway.environment = reported
            after = await asyncio.to_thread(RemoteRuntime, selected_config)
            assert build_node_classes(after) == []
            assert selected in caplog.text and reported in caplog.text
            assert await before.catalog.changed(before.announced_epoch)
            refreshed = await before.catalog.refresh(conditional=True)
            assert refreshed is not None and refreshed.schemas == ()
            with pytest.raises(
                GatewayError, match=f"selected {selected}, gateway reports '{reported}'"
            ):
                await before.invoke(remote, {"prompt": "not submitted"})
            assert gateway.submissions == []
            gateway.environment = selected
            recovered = await before.catalog.refresh(conditional=False)
            assert recovered is not None and recovered.schemas

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("status", "payload"), [(404, None), (503, None), (302, None), (200, {}), (200, [])]
)
def test_unusable_environment_document_disables_cache_without_sending_credentials(
    tmp_path: Path, status: int, payload: object
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            selected = replace(
                config(gateway.base_url, tmp_path / "catalog.json", token=""),
                environment="production",
            )
            assert (await asyncio.to_thread(RemoteRuntime, selected)).snapshot.schemas
            gateway.catalog_authorizations.clear()
            gateway.environment_status = status
            gateway.environment_payload = payload
            refused = await asyncio.to_thread(RemoteRuntime, replace(selected, token="secret"))
            assert refused.snapshot.schemas == ()
            assert gateway.catalog_authorizations == []
            refreshed = await refused.catalog.refresh(conditional=True)
            assert refreshed is not None and refreshed.schemas == ()
            assert gateway.catalog_authorizations == []

    asyncio.run(scenario())


def test_service_switch_preserves_both_catalog_caches_without_epoch_conflicts(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            paths: dict[str, Path] = {}
            saved: dict[str, bytes] = {}
            for environment, epoch in (
                ("production", 42),
                ("qa", 3),
                ("production", 42),
                ("qa", 3),
            ):
                gateway.environment = environment
                gateway.epoch = epoch
                gateway.catalog_etag = f'"{environment}-{epoch}"'
                selection = RemoteConfig.from_env(
                    {
                        "DINKSTER_SERVICES": environment,
                        "DINKSTER_REMOTE_ENVIRONMENT": environment,
                        "DINKSTER_REMOTE_CATALOG_BASE": gateway.base_url,
                        "DINKSTER_REMOTE_GATEWAY_BASE": gateway.base_url,
                        "DINKSTER_PACK_SCRATCH": str(tmp_path),
                    }
                )
                runtime = await asyncio.to_thread(RemoteRuntime, selection)
                assert runtime.snapshot.epoch == epoch
                assert runtime.snapshot.schemas
                assert selection.cache_path is not None
                paths[environment] = selection.cache_path
                saved[environment] = selection.cache_path.read_bytes()
                for mode, path in paths.items():
                    assert path.read_bytes() == saved[mode]
            assert paths["production"] != paths["qa"]

    asyncio.run(scenario())


def test_partner_metadata_uses_announced_snapshot_during_refresh_and_outage(tmp_path: Path) -> None:
    schema = remote_schema()

    def document(epoch: int, generation: bool) -> dict[str, object]:
        payload = catalog_payload(schema, epoch=epoch)
        nodes = cast(dict[str, dict[str, object]], payload["nodes"])
        versions = cast(dict[str, dict[str, object]], nodes[schema.node_type]["schemaVersions"])
        versions["1"]["partner"] = {
            "version": 1,
            "generation": generation,
            "selectors": [],
            "presence": ["source"],
            "nativeAssetInputs": {"source": IMAGE_TYPE},
            "unit": "image",
        }
        return payload

    async def scenario() -> None:
        cache = tmp_path / "catalog.json"
        async with FakeGateway() as gateway:
            gateway.recording = {"catalog": document(1, True)}
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, cache, token="")
            )
            announced = runtime.snapshot.partner_catalog()
            announced_nodes = cast(dict[str, dict[str, object]], announced["nodes"])
            assert announced["epoch"] == 1
            assert announced_nodes[schema.node_type]["schema"] == schema_to_wire(
                schema, wire_version=2
            )
            assert announced_nodes[schema.node_type]["signature"] == schema_signature(schema)
            assert (
                cast(dict[str, object], announced_nodes[schema.node_type]["partner"])["generation"]
                is True
            )
            gateway.replace_catalog(schema)
            gateway.recording = {"catalog": document(2, False)}
            await asyncio.wait_for(runtime.wait_for_schema_reload(), 2)
            assert runtime.snapshot.partner_catalog() == announced
            replacement = runtime.catalog.snapshot.partner_catalog()
            assert replacement["epoch"] == 2 and replacement != announced
            replacement_nodes = cast(dict[str, dict[str, object]], replacement["nodes"])
            assert (
                cast(dict[str, object], replacement_nodes[schema.node_type]["partner"])[
                    "generation"
                ]
                is False
            )
            assert (
                runtime.catalog.snapshot.schemas[0].signature
                == runtime.snapshot.schemas[0].signature
            )
            gateway.catalog_status = 503
            fallback = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, cache, token="")
            )
            assert fallback.snapshot.partner_catalog() == replacement
            cast(dict[str, object], replacement["nodes"]).clear()
            assert fallback.snapshot.partner_catalog() != replacement

    asyncio.run(scenario())


def test_catalog_cache_degrades_startup_and_epoch_reload_uses_etags(tmp_path: Path) -> None:
    async def scenario() -> None:
        cache = tmp_path / "catalog.json"
        async with FakeGateway() as gateway:
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, cache, token="")
            )
            assert runtime.snapshot.epoch == 1
            assert cache.is_file()

            gateway.replace_catalog(remote_schema(version=2))
            await asyncio.wait_for(runtime.wait_for_schema_reload(), 2)
            assert runtime.catalog.snapshot.epoch == 2
            assert runtime.catalog.snapshot.schemas[0].schema.version == 2
            assert gateway.catalog_headers[-1] == '"catalog-1"'
            assert gateway.epoch_headers[-1] is None
            cached = cache.read_bytes()

            gateway.epoch = 1
            gateway.schemas = (remote_schema(),)
            gateway.catalog_etag = '"stale"'
            assert await runtime.catalog.refresh(conditional=False) is None
            assert runtime.catalog.snapshot.epoch == 2
            assert cache.read_bytes() == cached

            gateway.epoch = 2
            gateway.schemas = (remote_schema(version=3),)
            gateway.catalog_etag = '"equivocating"'
            assert await runtime.catalog.refresh(conditional=False) is None
            assert runtime.catalog.snapshot.schemas[0].schema.version == 2
            assert cache.read_bytes() == cached

            gateway.catalog_status = 503
            fallback = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, cache, token="")
            )
            assert fallback.snapshot.epoch == 2
            assert fallback.snapshot.schemas[0].schema.version == 2

        empty = await asyncio.to_thread(
            RemoteRuntime,
            replace(config("http://127.0.0.1:9", tmp_path / "missing"), request_timeout=0.05),
        )
        assert empty.snapshot.schemas == ()

    asyncio.run(scenario())


def test_authenticated_catalog_tracks_policy_and_rotation_without_persisting_private_schemas(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        public = remote_schema("dinkster.remote.public")
        first = remote_schema("dinkster.remote.first")
        second = remote_schema("dinkster.remote.second")
        cache = tmp_path / "catalog.json"
        token = tmp_path / "token"
        token.write_text("first", encoding="utf-8")
        async with FakeGateway(public) as gateway:
            gateway.catalog_scopes = {"Bearer first": (first,), "Bearer second": (second,)}
            settings = replace(config(gateway.base_url, cache), token_file=token)
            runtime = await asyncio.to_thread(RemoteRuntime, settings)
            assert [item.schema.node_type for item in runtime.snapshot.schemas] == [first.node_type]
            assert not cache.exists()
            assert gateway.catalog_authorizations[-1] == "Bearer first"

            gateway.catalog_scopes["Bearer first"] = ()
            gateway.catalog_etag = '"policy-denied"'
            await asyncio.wait_for(runtime.wait_for_schema_reload(), 2)
            assert runtime.catalog.snapshot.schemas == ()
            assert runtime.catalog.snapshot.epoch == 1
            assert not cache.exists()

            replacement = tmp_path / "replacement"
            replacement.write_text("second", encoding="utf-8")
            replacement.replace(token)
            assert await runtime.catalog.changed(1)
            snapshot = await runtime.catalog.refresh(conditional=True)
            assert snapshot is not None
            assert [item.schema.node_type for item in snapshot.schemas] == [second.node_type]
            assert gateway.catalog_authorizations[-1] == "Bearer second"
            assert gateway.catalog_headers[-1] is None
            assert not cache.exists()

            token.write_text("invalid", encoding="utf-8")
            snapshot = await runtime.catalog.refresh(conditional=True)
            assert snapshot is not None and snapshot.schemas == ()
            token.unlink()
            snapshot = await runtime.catalog.refresh(conditional=True)
            assert snapshot is not None
            assert [item.schema.node_type for item in snapshot.schemas] == [public.node_type]
            assert gateway.catalog_authorizations[-1] is None
            assert cache.is_file()
            assert "second" not in cache.read_text(encoding="utf-8")

            other = await asyncio.to_thread(
                RemoteRuntime,
                replace(config("http://127.0.0.1:9", cache, token=""), request_timeout=0.05),
            )
            assert other.snapshot.schemas == ()

    asyncio.run(scenario())


@pytest.mark.parametrize("conditional", [False, True])
def test_catalog_discards_schemas_when_bearer_changes_during_response(
    tmp_path: Path, conditional: bool
) -> None:
    async def scenario() -> None:
        token = tmp_path / "token"
        token.write_text("first", encoding="utf-8")
        rotate = False

        class RotatingGateway(FakeGateway):
            async def _catalog(self, request: web.Request) -> web.Response:
                response = await super()._catalog(request)
                if rotate:
                    token.write_text("second", encoding="utf-8")
                return response

        async with RotatingGateway(remote_schema("dinkster.remote.first")) as gateway:
            settings = replace(config(gateway.base_url, tmp_path / "cache"), token_file=token)
            runtime = await asyncio.to_thread(RemoteRuntime, settings)
            assert runtime.snapshot.schemas
            rotate = True
            snapshot = await runtime.catalog.refresh(conditional=conditional)
            assert snapshot is not None and snapshot.schemas == ()
            assert runtime.catalog.snapshot.schemas == ()

    asyncio.run(scenario())


def test_recorded_gateway_catalog_submit_progress_and_digest_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = cast(
        "dict[str, object]", json.loads(RECORDED_GATEWAY_FIXTURE.read_text(encoding="utf-8"))
    )
    assert recording["sourceCommit"] == "3e2606cdaca131964a433f729bc1f65d6efd7179"
    submitted = cast("Mapping[str, object]", recording["submit"])
    recorded_image = cast(
        "Mapping[str, object]",
        cast("list[object]", cast("Mapping[str, object]", submitted["outputs"])["images"])[0],
    )

    async def scenario() -> None:
        async with FakeGateway(recording=recording) as gateway:
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog.json")
            )
            assert [entry.schema.node_type for entry in runtime.snapshot.schemas] == [
                "dinkster.remote.nanobanana.image",
                "dinkster.remote.seedance.asset_group",
                "dinkster.remote.seedance.image_asset",
                "dinkster.remote.seedance.video",
                "dinkster.remote.seedance.video_asset",
            ]
            vault = tmp_path / "output-vault"
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault))
            reports: list[tuple[str, Mapping[str, object], bytes | None]] = []
            with use_reporter(lambda name, data, blob: reports.append((name, data, blob))):
                result = await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "hello"})

            assert len(gateway.submissions) == 1
            assert gateway.submissions[0]["nodeType"] == "dinkster.remote.nanobanana.image"
            assert gateway.submissions[0]["inputs"] == {"prompt": "hello"}
            # The recorded submit already succeeded, so the runtime takes its progress and
            # outputs from that answer; the recorded poll repeats the same job document.
            assert [(entry[0], entry[1]["step"], entry[1]["total"]) for entry in reports] == [
                ("progress", 100, 100)
            ]
            assert not gateway.polled.is_set()
            assert recording["poll"] == submitted
            assert gateway.downloads == [
                cast("str", recorded_image["downloadUrl"]).removeprefix("{base_url}")
            ]
            output = cast("list[object]", result["images"])[0]
            assert isinstance(output, AssetRef)
            assets = cast("Mapping[str, object]", recording["assets"])
            assert output.read_bytes() == base64.b64decode(cast("str", assets["output"]))
            assert output.digest == recorded_image["digest"]
            assert output.digest == digest_bytes(output.read_bytes())
            assert len(output.read_bytes()) == recorded_image["size"] == 68
            assert AssetVault(vault).has(output.digest)

    asyncio.run(scenario())


def test_a_video_output_inside_a_choice_polls_at_the_video_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = TypeExpr.asset_of(TypeExpr.concrete("VIDEO"))
    schema = replace(
        remote_schema("dinkster.remote.clip"),
        body=(
            Input("prompt", STRING),
            Choice(
                "result",
                options=(
                    Option("still", rows=(Output("image", IMAGE),)),
                    Option("clip", rows=(Output("video", video),)),
                ),
            ),
        ),
    )

    async def scenario() -> None:
        async with FakeGateway(schema) as gateway:
            # An image poll interval far beyond the wait below: only the video
            # interval lets the job finish in time.
            configured = replace(
                config(gateway.base_url, tmp_path / "catalog.json"),
                image_poll_interval=60,
                video_poll_interval=0.01,
            )
            runtime = await asyncio.to_thread(RemoteRuntime, configured)
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "output-vault"))
            result = await asyncio.wait_for(
                runtime.invoke(
                    runtime.snapshot.schemas[0],
                    {"prompt": "hello", "result": Record("clip", {})},
                ),
                timeout=10,
            )
            assert gateway.polled.is_set()
            assert isinstance(result["image"], AssetRef)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "environment,controls,expected_headers",
    [
        ("production", {}, (None, None)),
        ("qa", {}, (None, None)),
        ("qa", {"DINKSTER_REMOTE_PARTNER_MODE": "real"}, ("real", None)),
        (
            "qa",
            {"DINKSTER_REMOTE_PARTNER_MODE": "fake", "DINKSTER_REMOTE_FAKE_OUTCOME": "slow"},
            ("fake", "slow"),
        ),
        ("qa", {"DINKSTER_REMOTE_FAKE_OUTCOME": "timeout"}, (None, "timeout")),
    ],
)
def test_upload_submit_poll_preview_and_verified_vault_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    controls: dict[str, str],
    expected_headers: tuple[str | None, str | None],
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            gateway.submit_failures = 1
            gateway.environment = environment
            selected = RemoteConfig.from_env(
                {"DINKSTER_REMOTE_ENVIRONMENT": environment, **controls}
            )
            configured = replace(
                config(gateway.base_url, tmp_path / "catalog.json"),
                environment=environment,
                partner_mode=selected.partner_mode,
                fake_outcome=selected.fake_outcome,
            )
            runtime = await asyncio.to_thread(RemoteRuntime, configured)
            vault = tmp_path / "output-vault"
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault))
            source = input_asset(tmp_path / "input-vault")
            reports: list[tuple[str, Mapping[str, object], bytes | None]] = []
            scratch = tmp_path / "scratch"
            monkeypatch.setenv("DINKSTER_PACK_SCRATCH", str(scratch))
            with (
                use_produced_output_job("remote-job", 1),
                use_reporter(lambda name, data, blob: reports.append((name, data, blob))),
            ):
                result = await runtime.invoke(
                    runtime.snapshot.schemas[0], {"prompt": "hello", "source": source}
                )

            assert gateway.uploads == [(source.digest, b"input image")]
            assert len(gateway.submissions) == 2
            assert gateway.partner_headers == [expected_headers, expected_headers]
            assert len(set(gateway.idempotency_keys)) == 1
            uuid.UUID(gateway.idempotency_keys[0])
            submission = gateway.submissions[-1]
            assert submission == {
                "nodeType": "dinkster.remote.image",
                "schemaVersion": 1,
                "schemaSignature": schema_signature(remote_schema()),
                "inputs": {
                    "prompt": "hello",
                    "source": {
                        "digest": source.digest,
                        "name": "input.png",
                        "size": len(b"input image"),
                        "mediaType": "image/png",
                    },
                },
                "routing": {"mode": "pooled"},
                "resultDelivery": "client",
                "waitSeconds": 0,
            }
            output = result["image"]
            assert isinstance(output, AssetRef)
            assert output.read_bytes() == gateway.output_bytes
            assert output.local_path().is_relative_to(scratch)
            assert not AssetVault(vault).has(output.digest)
            assert gateway.download_authorizations == [None, None]
            assert [entry[0] for entry in reports] == ["progress", "preview", "progress"]
            assert reports[1][2] == gateway.preview_bytes
            assert reports[1][1] == {
                "mime": "image/png",
                "width": 2,
                "height": 1,
                "stream": "main",
                "frameIndex": 0,
                "frameCount": 4,
                "fps": 12.5,
            }

    asyncio.run(scenario())


@pytest.mark.parametrize("proxy_kind", ["unix", "tcp"])
def test_host_proxy_carries_catalog_and_jobs_without_direct_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, proxy_kind: str
) -> None:
    if proxy_kind == "unix" and sys.platform == "win32":
        pytest.skip("Windows host uses the authenticated TCP proxy")
    certificate = Path(__file__).resolve().parents[3] / "tests/tls/service-cert.pem"
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certificate, certificate.with_name("service-key.pem"))
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "output-vault"))

    async def scenario() -> None:
        async with FakeGateway(tls=tls) as gateway:
            port = int(gateway.base_url.rsplit(":", 1)[1])
            attempts: list[str] = []
            denied = False

            async def relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                try:
                    while chunk := await reader.read(65536):
                        writer.write(chunk)
                        await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()

            async def connect(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                head = await reader.readuntil(b"\r\n\r\n")
                method, target, _ = head.split(b"\r\n", 1)[0].decode().split()
                assert method == "CONNECT"
                attempts.append(target)
                if proxy_kind == "tcp":
                    assert b"Proxy-Authorization: Basic ZGlua3N0ZXI6cHJveHktdGVzdA==" in head
                if denied or target != f"localhost:{port}":
                    writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                    await writer.drain()
                    writer.close()
                    await writer.wait_closed()
                    return
                upstream, upstream_writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await writer.drain()
                await asyncio.gather(relay(reader, upstream_writer), relay(upstream, writer))

            async def exercise() -> None:
                nonlocal denied
                gateway.base_url = f"https://localhost:{port}"
                gateway.submit_failures = 1
                runtime = await asyncio.to_thread(
                    RemoteRuntime, config(gateway.base_url, tmp_path / "proxy-catalog.json")
                )
                assert len(runtime.snapshot.schemas) == 1
                public_catalog = CatalogClient(
                    gateway.base_url, None, timeout=1, auth_token=lambda: ""
                )
                assert len((await asyncio.to_thread(public_catalog.startup)).schemas) == 1
                assert await public_catalog.changed(0)
                assert gateway.epoch_headers == [None]
                assert await runtime.catalog.refresh(conditional=False) is not None
                source = input_asset(tmp_path / "input-vault")
                result = await runtime.invoke(
                    runtime.snapshot.schemas[0], {"prompt": "proxied", "source": source}
                )
                output = result["image"]
                assert isinstance(output, AssetRef)
                assert output.read_bytes() == gateway.output_bytes
                assert gateway.uploads == [(source.digest, b"input image")]
                assert len(gateway.submissions) == 2
                assert gateway.polled.is_set()
                assert gateway.download_authorizations == [None, None]
                assert attempts
                monkeypatch.delenv("SSL_CERT_FILE")
                untrusted = await asyncio.to_thread(
                    RemoteRuntime, config(gateway.base_url, tmp_path / "untrusted-catalog.json")
                )
                assert untrusted.snapshot.schemas == ()
                previous = len(gateway.submissions)
                with pytest.raises(GatewayError):
                    await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "untrusted"})
                assert len(gateway.submissions) == previous
                monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
                gateway.run_forever = True
                gateway.polled.clear()
                task = asyncio.create_task(
                    runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "cancel"})
                )
                await asyncio.wait_for(gateway.polled.wait(), timeout=5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert gateway.cancelled.is_set()
                denied = True
                previous = len(gateway.submissions)
                with pytest.raises(GatewayError):
                    await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "denied"})
                assert len(gateway.submissions) == previous
                blocked = await asyncio.to_thread(
                    RemoteRuntime, config(gateway.base_url, tmp_path / "denied-catalog.json")
                )
                assert blocked.snapshot.schemas == ()
                assert set(attempts) == {f"localhost:{port}"}

            if proxy_kind == "unix" and sys.platform != "win32":
                # Linux limits socket names to 107 bytes, including the pytest root.
                import tempfile

                with tempfile.TemporaryDirectory(prefix="dk-remote-proxy-") as directory:
                    socket_path = Path(directory) / "proxy.sock"
                    server = await asyncio.start_unix_server(connect, socket_path)
                    monkeypatch.setenv("DINKSTER_EGRESS_PROXY", str(socket_path))
                    async with server:
                        await exercise()
            else:
                server = await asyncio.start_server(connect, "127.0.0.1", 0)
                proxy_port = int(server.sockets[0].getsockname()[1])
                monkeypatch.setenv(
                    "DINKSTER_EGRESS_PROXY",
                    f"http://dinkster:proxy-test@127.0.0.1:{proxy_port}",
                )
                async with server:
                    await exercise()

    asyncio.run(scenario())


def test_digest_mismatch_never_enters_the_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            gateway.output_digest = digest_bytes(b"different bytes")
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog.json")
            )
            vault = tmp_path / "output-vault"
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault))
            with pytest.raises(AssetError, match="did not verify"):
                await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "hello"})
            assert AssetVault(vault).digests() == []

    asyncio.run(scenario())


@pytest.mark.parametrize("environment", ["production", "qa"])
def test_gateway_errors_remain_differentiated_and_honor_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    async def scenario() -> None:
        codes = (
            "unauthenticated",
            "insufficient_credit",
            "policy_denied",
            "schema_version_unsupported",
            "schema_signature_mismatch",
            "node_paused",
            "inventory_exhausted",
            "partner_unavailable",
            "partner_failed",
            "rate_limited",
        )
        async with FakeGateway() as gateway:
            gateway.environment = environment
            runtime = await asyncio.to_thread(
                RemoteRuntime,
                replace(
                    config(gateway.base_url, tmp_path / "catalog.json"),
                    max_retries=0,
                    environment=environment,
                ),
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            for code in codes:
                gateway.submit_error = (400, code, False, None)
                with pytest.raises(GatewayError) as raised:
                    await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "hello"})
                assert raised.value.code == code
                assert f"code={code}" in str(raised.value)
                assert ("QA services:" in str(raised.value)) == (environment == "qa")

            gateway.submit_error = (429, "rate_limited", True, "9")
            with pytest.raises(GatewayError) as raised:
                await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "hello"})
            assert raised.value.retry_after == 9
            assert "Retry after 9 seconds" in str(raised.value)

    asyncio.run(scenario())


def test_logged_out_invocation_fails_before_gateway_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            runtime = await asyncio.to_thread(
                RemoteRuntime,
                config(gateway.base_url, tmp_path / "catalog.json", token=""),
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            assert runtime.snapshot.schemas
            with pytest.raises(GatewayError, match="Sign in") as raised:
                await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "hello"})
            assert raised.value.code == "unauthenticated"
            assert gateway.submissions == []

    asyncio.run(scenario())


@dataclass(frozen=True)
class ProjectRunContext(ExecutionContext):
    job_ref: str | None = None


@pytest.mark.parametrize("seed", [0, 37])
@pytest.mark.parametrize("mode", ["initial", "poll", "lost", "refresh"])
def test_same_invocation_continuation_preserves_submission_and_refreshes_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int, mode: str
) -> None:
    async def scenario() -> None:
        token_file = tmp_path / "session"
        token_file.write_text("session-token", encoding="utf-8")
        requests: list[tuple[dict[str, object], str, str, str | None]] = []
        continuation_count = 0
        completed = False

        class ContinuationGateway(FakeGateway):
            async def _submit(self, request: web.Request) -> web.Response:
                nonlocal continuation_count, completed
                body = await request.json()
                requests.append(
                    (
                        body,
                        request.headers["Idempotency-Key"],
                        request.headers["Authorization"],
                        request.headers.get("X-Dinkster-Job-Capabilities"),
                    )
                )
                assert request.headers.get("X-Dinkster-Partner-Mode") == "fake"
                assert request.headers.get("X-Dinkster-Fake-Outcome") == "slow"
                if "expectedJobId" not in body:
                    assert len(requests) == 1
                    token_file.write_text("next-token", encoding="utf-8")
                    return web.json_response(
                        {
                            "job": {
                                "jobId": "original",
                                "projectId": "film",
                                "state": "queued",
                                "continuationRequired": mode != "poll",
                                "retryAfterSeconds": 0,
                            }
                        },
                        status=202,
                    )
                continuation_count += 1
                assert body == {**requests[0][0], "expectedJobId": "original"}
                assert requests[-1][1] == requests[0][1]
                assert request.headers["Authorization"] == (
                    "Bearer refreshed-token"
                    if continuation_count > 1 and mode == "refresh"
                    else "Bearer next-token"
                )
                if mode == "refresh" and continuation_count == 1:
                    token_file.write_text("refreshed-token", encoding="utf-8")
                    return web.json_response(
                        {"error": {"code": "unauthenticated", "retryable": True}}, status=401
                    )
                if not completed:
                    completed = True
                    if mode == "lost":
                        assert request.transport is not None
                        request.transport.close()
                        return web.Response()
                return web.json_response(
                    {
                        "jobId": "original",
                        "projectId": "film",
                        "state": "succeeded",
                        "outputs": {"value": "done"},
                    }
                )

            async def _poll(self, request: web.Request) -> web.Response:
                assert mode == "poll"
                assert request.headers["Authorization"] == "Bearer next-token"
                return web.json_response(
                    {
                        "jobId": "original",
                        "projectId": "film",
                        "state": "running",
                        "continuationRequired": True,
                    }
                )

        async with ContinuationGateway() as gateway:
            selected = replace(
                config(gateway.base_url, tmp_path / "catalog"),
                token_file=token_file,
                partner_mode="fake",
                fake_outcome="slow",
            )
            runtime = await asyncio.to_thread(RemoteRuntime, selected)
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            result = await runtime.invoke(
                runtime.snapshot.schemas[0],
                {"prompt": "same input", "seed": seed, "source": input_asset(tmp_path / "input")},
            )
            assert result == {"value": "done"}
            assert continuation_count == (2 if mode in ("lost", "refresh") else 1)
            assert len(gateway.uploads) == 1
            assert all(row[3] == "same-job-continuation-v1" for row in requests)
            assert cast(Mapping[str, object], requests[0][0]["inputs"])["seed"] == seed

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("mode", "expected_error"),
    [
        ("absent", None),
        ("false", None),
        ("truthy", None),
        ("terminal", None),
        ("failed", "partner_failed"),
        ("cancelled", "job_cancelled"),
        ("job", "job_identity_mismatch"),
        ("project", "job_identity_mismatch"),
        ("binding", "job_binding_unavailable"),
        ("auth", "unauthenticated"),
        ("forbidden", "policy_denied"),
        ("budget", "qa_real_partner_budget_reached"),
        ("repeat", "continuation_exhausted"),
        ("delay", "malformed_response"),
    ],
)
def test_continuation_signal_cannot_bypass_identity_terminal_or_retry_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, expected_error: str | None
) -> None:
    async def scenario() -> None:
        posts: list[dict[str, object]] = []
        polls = 0

        class BoundaryGateway(FakeGateway):
            async def _submit(self, request: web.Request) -> web.Response:
                body = await request.json()
                posts.append(body)
                if len(posts) > 1:
                    assert body == {**posts[0], "expectedJobId": "original"}
                    errors = {
                        "binding": (409, "job_binding_unavailable"),
                        "auth": (401, "unauthenticated"),
                        "forbidden": (403, "policy_denied"),
                        "budget": (429, "qa_real_partner_budget_reached"),
                    }
                    if mode in errors:
                        status, code = errors[mode]
                        return web.json_response(
                            {"error": {"code": code, "retryable": True}}, status=status
                        )
                    if mode != "repeat":
                        return web.json_response(
                            {
                                "jobId": "changed" if mode == "job" else "original",
                                "projectId": "changed" if mode == "project" else "film",
                                "state": "succeeded",
                                "outputs": {"value": 7},
                            }
                        )
                job: dict[str, object] = {
                    "jobId": "original",
                    "projectId": "film",
                    "state": "running",
                }
                if mode != "absent":
                    job["continuationRequired"] = {"false": False, "truthy": 1}.get(mode, True)
                if mode == "delay":
                    job["retryAfterSeconds"] = -1
                if mode in ("terminal", "failed", "cancelled"):
                    job.update(
                        state={
                            "terminal": "succeeded",
                            "failed": "failed",
                            "cancelled": "cancelled",
                        }[mode],
                        outputs={"value": 7},
                        error={"code": "partner_failed"},
                    )
                return web.json_response({"job": job}, status=202)

            async def _poll(self, request: web.Request) -> web.Response:
                nonlocal polls
                polls += 1
                return web.json_response(
                    {
                        "jobId": "original",
                        "projectId": "film",
                        "state": "succeeded",
                        "outputs": {"value": 7},
                    }
                )

        async with BoundaryGateway() as gateway:
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog")
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            if expected_error is None:
                assert await runtime.invoke(
                    runtime.snapshot.schemas[0], {"prompt": "unchanged"}
                ) == {"value": 7}
            else:
                with pytest.raises(GatewayError) as error:
                    await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "unchanged"})
                assert error.value.code == expected_error
                assert error.value.job_id == "original"
            assert polls == (1 if mode in ("absent", "false", "truthy") else 0)
            assert len(posts) == (
                4
                if mode == "repeat"
                else 1
                if mode in ("absent", "false", "truthy", "terminal", "failed", "cancelled", "delay")
                else 2
            )

    asyncio.run(scenario())


def test_cancellation_at_continuation_readiness_deletes_only_original_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        cancelled = asyncio.Event()
        posts = 0
        deletions: list[str] = []

        class CancelGateway(FakeGateway):
            async def _submit(self, request: web.Request) -> web.Response:
                nonlocal posts
                posts += 1
                cancelled.set()
                return web.json_response(
                    {"jobId": "original", "state": "running", "continuationRequired": True},
                    status=202,
                )

            async def _cancel(self, request: web.Request) -> web.Response:
                deletions.append(request.match_info["job_id"])
                return web.json_response({"jobId": "original", "state": "cancelled"})

        async with CancelGateway() as gateway:
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog")
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            with use_execution_context(
                ExecutionContext("native", None, cancelled=cancelled.is_set)
            ):
                with pytest.raises(RuntimeError, match="cancelled by the client"):
                    await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "cancel"})
            assert posts == 1
            assert deletions == ["original"]

    asyncio.run(scenario())


def test_project_run_credentials_isolate_concurrent_jobs_and_refresh_before_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        directory = tmp_path / "runs"
        directory.mkdir()
        files = {
            run: directory / hashlib.sha256(run.encode()).hexdigest() for run in ("film", "other")
        }
        for run, path in files.items():
            path.write_text(run, encoding="utf-8")
        authorizations: list[tuple[str, str]] = []

        class ProjectGateway(FakeGateway):
            def _authorized(self, request: web.Request) -> web.Response | None:
                bearer = request.headers.get("Authorization", "")
                authorizations.append((request.method, bearer))
                assert bearer in {
                    "Bearer film",
                    "Bearer other",
                    "Bearer film-next",
                    "Bearer other-next",
                }
                if request.method == "GET":
                    assert bearer.endswith("-next")
                return None

            async def _submit(self, request: web.Request) -> web.Response:
                body = await request.json()
                run = body["inputs"]["prompt"]
                assert request.headers["Authorization"] == f"Bearer {run}"
                response = await super()._submit(request)
                files[run].write_text(f"{run}-next", encoding="utf-8")
                return response

        async with ProjectGateway() as gateway:
            legacy = tmp_path / "legacy"
            legacy.write_text("must-not-be-used", encoding="utf-8")
            selected = replace(
                config(gateway.base_url, tmp_path / "catalog.json", token="must-not-be-used"),
                token_file=legacy,
                run_token_directory=directory,
            )
            runtime = await asyncio.to_thread(RemoteRuntime, selected)
            assert gateway.catalog_authorizations == [None]
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            source = input_asset(tmp_path / "inputs")

            async def invoke(run: str) -> Mapping[str, object]:
                with use_execution_context(ProjectRunContext(None, None, job_ref=run)):
                    return await runtime.invoke(
                        runtime.snapshot.schemas[0], {"prompt": run, "source": source}
                    )

            results = await asyncio.gather(invoke("film"), invoke("other"))
            for result in results:
                assert cast(AssetRef, result["image"]).read_bytes() == gateway.output_bytes
            assert sorted(authorizations) == sorted(
                [
                    ("POST", "Bearer film"),
                    ("POST", "Bearer film"),
                    ("GET", "Bearer film-next"),
                    ("POST", "Bearer other"),
                    ("POST", "Bearer other"),
                    ("GET", "Bearer other-next"),
                ]
            )
            assert gateway.download_authorizations and not any(gateway.download_authorizations)
            with pytest.raises(GatewayError, match="project-bound run"):
                await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "no context"})
            for run, empty in (("film", True), ("other", False)):
                if empty:
                    files[run].write_text("", encoding="utf-8")
                else:
                    files[run].unlink()
                with pytest.raises(GatewayError, match="token"):
                    await invoke(run)
            assert len(gateway.submissions) == 2
            assert legacy.read_text() == "must-not-be-used"
            assert selected.auth_token(required=False) == ""
            parsed = RemoteConfig.from_env({"DINKSTER_REMOTE_RUN_TOKEN_DIRECTORY": str(directory)})
            assert parsed.run_token_directory == directory

    asyncio.run(scenario())


@pytest.mark.parametrize("source", ["run", "file", "direct"])
@pytest.mark.parametrize(
    "credential",
    [
        '{"format":"dinkster.partner-run/1","engine_key":{"d":"synthetic-private-canary"}}',
        '{"engine_key":{"d":"synthetic-private-canary"',
        '["synthetic-private-canary"]',
        b'{"d":"synthetic-private-canary\xff"}',
    ],
    ids=["document", "malformed-document", "array", "invalid-encoding"],
)
def test_structured_credentials_make_no_requests(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, source: str, credential: str | bytes
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            directory = tmp_path / "runs"
            directory.mkdir()
            token_file = directory / hashlib.sha256(b"canary-run").hexdigest()
            if isinstance(credential, bytes):
                token_file.write_bytes(credential)
                direct = credential.decode("latin1")
            else:
                token_file.write_text(credential, encoding="utf-8")
                direct = credential
            selected = replace(
                config(gateway.base_url, tmp_path / "catalog.json", token="broader-fallback"),
                environment="production",
                token=direct if source == "direct" else "broader-fallback",
                token_file=token_file if source == "file" else None,
                run_token_directory=directory if source == "run" else None,
            )
            with use_execution_context(ProjectRunContext(None, None, job_ref="canary-run")):
                for required in (True, False):
                    with pytest.raises(GatewayError) as error:
                        selected.auth_token(required=required)
                    assert error.value.code == "unauthenticated"
                    assert "synthetic-private-canary" not in str(error.value)
                with pytest.raises(GatewayError):
                    await asyncio.to_thread(RemoteRuntime, selected)
            assert gateway.requests == []
            assert "synthetic-private-canary" not in caplog.text

    asyncio.run(scenario())


@pytest.mark.parametrize("source", ["run", "file"])
@pytest.mark.parametrize("boundary", ["catalog", "preview", "output", "cancel"])
def test_rotated_structured_credentials_stop_network_activity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    source: str,
    boundary: str,
) -> None:
    async def scenario() -> None:
        directory = tmp_path / "runs"
        directory.mkdir()
        token_file = directory / hashlib.sha256(b"canary-run").hexdigest()
        token_file.write_text("session-token", encoding="utf-8")
        reached = asyncio.Event()
        requests_at_rotation: list[tuple[str, str]] = []

        class RotatingGateway(FakeGateway):
            def rotate(self) -> None:
                token_file.write_text('{"d":"synthetic-private-canary"', encoding="utf-8")
                requests_at_rotation.extend(self.requests)
                reached.set()

            async def _submit(self, request: web.Request) -> web.Response:
                response = await super()._submit(request)
                if boundary == "preview":
                    self.rotate()
                return response

            async def _poll(self, request: web.Request) -> web.Response:
                response = await super()._poll(request)
                if boundary in ("output", "cancel"):
                    self.rotate()
                return response

        gateway = RotatingGateway()
        async with gateway:
            gateway.run_forever = boundary == "cancel"
            selected = replace(
                config(gateway.base_url, tmp_path / "catalog.json", token="broader-fallback"),
                environment="production",
                token_file=token_file,
                run_token_directory=directory if source == "run" else None,
            )
            runtime = await asyncio.to_thread(RemoteRuntime, selected)
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            with use_execution_context(ProjectRunContext(None, None, job_ref="canary-run")):
                if boundary == "catalog":
                    gateway.rotate()
                    with pytest.raises(GatewayError, match="not a bearer token"):
                        await runtime.catalog.refresh(conditional=False)
                elif boundary == "cancel":
                    task = asyncio.create_task(
                        runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "canary"})
                    )
                    await asyncio.wait_for(reached.wait(), 2)
                    task.cancel()
                    with pytest.raises(GatewayError, match="cancellation is unconfirmed"):
                        await task
                else:
                    with pytest.raises(GatewayError, match="not a bearer token") as error:
                        await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "canary"})
                    assert "synthetic-private-canary" not in str(error.value)
            assert reached.is_set()
            assert gateway.requests == requests_at_rotation
            assert "synthetic-private-canary" not in caplog.text

    asyncio.run(scenario())


@pytest.mark.parametrize("token", ["opaque-AZaz09._~+/==", "header.payload.signature", "null"])
def test_opaque_bearers_keep_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token: str
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            gateway.accepted_token = token
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog.json", token=token)
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            result = await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "opaque"})
            assert cast(AssetRef, result["image"]).read_bytes() == gateway.output_bytes
            assert gateway.catalog_authorizations == [f"Bearer {token}"]
            assert len(gateway.submissions) == 1
            assert gateway.download_authorizations == [None, None]

    asyncio.run(scenario())


def test_engine_partner_operations_decode_outputs_without_bearer_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog.json", token="")
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            data = b"chunked partner output" * 60_000
            digest = digest_bytes(data)
            descriptor = {
                "digest": digest,
                "size": len(data),
                "mediaType": "image/png",
            }
            refused = False

            async def partner_operation(
                operation: str,
                document: Mapping[str, object],
                payload: bytes = b"",
            ) -> tuple[dict[str, object], bytes]:
                assert document["gateway"] == gateway.base_url and payload == b""
                if refused:
                    raise RuntimeError("synthetic-engine-private-canary")
                if operation == "submit":
                    return {
                        "job": {
                            "jobId": "engine-job",
                            "state": "succeeded",
                            "outputs": {"image": descriptor},
                        }
                    }, b""
                assert operation == "read" and document["digest"] == digest
                offset = cast(int, document["offset"])
                return {"size": len(data)}, data[offset : offset + 1024 * 1024]

            context = ExecutionContext("native", None, partner_operation=partner_operation)
            with use_execution_context(context):
                result = await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "bound"})
                assert cast(AssetRef, result["image"]).read_bytes() == data
                descriptor["downloadUrl"] = gateway.base_url + "/private?signature=canary"
                with pytest.raises(GatewayError, match="must not contain a URL"):
                    await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "url-refused"})
                del descriptor["downloadUrl"]
                refused = True
                with pytest.raises(GatewayError, match="engine refused") as error:
                    await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "refused"})
                assert "private-canary" not in str(error.value)
            assert gateway.submissions == [] and gateway.download_authorizations == []

    asyncio.run(scenario())


def test_rotated_token_file_is_read_for_each_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            token_file = tmp_path / "token"
            token_file.write_text("", encoding="utf-8")
            runtime = await asyncio.to_thread(
                RemoteRuntime,
                replace(
                    config(gateway.base_url, tmp_path / "catalog.json", token="fallback"),
                    token_file=token_file,
                ),
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            with pytest.raises(GatewayError, match="token file is empty"):
                await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "hello"})
            assert gateway.submissions == []
            token_file.write_text("session-token", encoding="utf-8")
            await runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "hello"})
            assert len(gateway.submissions) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "controls",
    [
        {"DINKSTER_REMOTE_PARTNER_MODE": ""},
        {"DINKSTER_REMOTE_PARTNER_MODE": "paid"},
        {"DINKSTER_REMOTE_PARTNER_MODE": "FAKE"},
        {"DINKSTER_REMOTE_FAKE_OUTCOME": "unknown", "DINKSTER_REMOTE_PARTNER_MODE": "fake"},
        {"DINKSTER_REMOTE_FAKE_OUTCOME": "fail"},
        {
            "DINKSTER_REMOTE_ENVIRONMENT": "qa",
            "DINKSTER_REMOTE_PARTNER_MODE": "real",
            "DINKSTER_REMOTE_FAKE_OUTCOME": "success",
        },
    ],
)
def test_invalid_partner_controls_are_refused(controls: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="DINKSTER_REMOTE_(PARTNER_MODE|FAKE_OUTCOME)"):
        RemoteConfig.from_env(controls)


def test_remote_service_urls_require_https_outside_loopback() -> None:
    defaults = RemoteConfig.from_env({})
    assert defaults.catalog_base == ""
    assert defaults.gateway_base == ""
    assert defaults.request_timeout > 30
    assert RemoteRuntime(defaults).catalog.timeout == 5
    with pytest.raises(ValueError, match="must use HTTPS"):
        RemoteConfig.from_env(
            {
                "DINKSTER_REMOTE_CATALOG_BASE": "http://catalog.example.test",
                "DINKSTER_REMOTE_GATEWAY_BASE": "https://gateway.example.test",
            }
        )


@pytest.mark.parametrize(
    "download_url",
    [
        "http://127.0.0.1:8765/private",
        "https://127.0.0.2/private",
        "https://127.1/private",
        "https://[::ffff:127.0.0.1]/private",
        "https://2130706433/private",
        "https://worker.localhost/private",
    ],
)
def test_production_gateway_cannot_redirect_downloads_to_loopback(
    tmp_path: Path, download_url: str
) -> None:
    runtime = RemoteRuntime(
        replace(
            config("", tmp_path / "catalog.json"),
            gateway_base="https://gateway.example.test",
        )
    )
    descriptor = {
        "downloadUrl": download_url,
        "digest": digest_bytes(b"private"),
        "size": len(b"private"),
    }

    with pytest.raises(GatewayError, match="outside the configured test gateway"):
        runtime._download_identity(descriptor, "remote output")  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("project_run", [False, True])
def test_execution_context_cancellation_deletes_the_remote_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, project_run: bool
) -> None:
    async def scenario() -> None:
        async with FakeGateway() as gateway:
            gateway.run_forever = True
            directory = tmp_path / "run-tokens"
            directory.mkdir()
            run_token = directory / hashlib.sha256(b"cancel-run").hexdigest()
            run_token.write_text("session-token", encoding="utf-8")
            runtime = await asyncio.to_thread(
                RemoteRuntime,
                replace(
                    config(gateway.base_url, tmp_path / "catalog.json"),
                    run_token_directory=directory if project_run else None,
                ),
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            cancel_requested = asyncio.Event()
            with use_execution_context(
                ProjectRunContext(
                    "native", None, cancelled=cancel_requested.is_set, job_ref="cancel-run"
                )
            ):
                task = asyncio.create_task(
                    runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "hello"})
                )
            await asyncio.wait_for(gateway.submitted.wait(), 1)
            await asyncio.wait_for(gateway.polled.wait(), 1)
            if project_run:
                gateway.accepted_token = "cancel-token"
                run_token.write_text("cancel-token", encoding="utf-8")
            cancel_requested.set()
            with pytest.raises(RuntimeError, match="cancelled by the client"):
                await task
            await asyncio.wait_for(gateway.cancelled.wait(), 1)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "state,receipt_job_id",
    [("cancelled", "original"), ("completed", "original"), ("cancelled", "unrelated")],
)
def test_cancellation_before_submission_response_deletes_the_accepted_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, receipt_job_id: str
) -> None:
    async def scenario() -> None:
        accepted, deliver = asyncio.Event(), asyncio.Event()
        deleting, settle = asyncio.Event(), asyncio.Event()

        class DelayedGateway(FakeGateway):
            deletes = 0

            async def _submit(self, request: web.Request) -> web.Response:
                response = await super()._submit(request)
                accepted.set()
                await deliver.wait()
                return response

            async def _cancel(self, request: web.Request) -> web.Response:
                self.deletes += 1
                deleting.set()
                await settle.wait()
                await super()._cancel(request)
                identifier = (
                    request.match_info["job_id"] if receipt_job_id == "original" else receipt_job_id
                )
                return web.json_response({"jobId": identifier, "state": state})

        async with DelayedGateway() as gateway:
            gateway.run_forever = True
            runtime = await asyncio.to_thread(
                RemoteRuntime, config(gateway.base_url, tmp_path / "catalog.json")
            )
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            task = asyncio.create_task(
                runtime.invoke(runtime.snapshot.schemas[0], {"prompt": "cancel before receipt"})
            )
            await asyncio.wait_for(accepted.wait(), 1)
            task.cancel()
            deliver.set()
            await asyncio.wait_for(deleting.wait(), 1)
            task.cancel()
            settle.set()
            if state == "cancelled" and receipt_job_id == "original":
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(GatewayError, match="cancellation is unconfirmed"):
                    await task
            assert gateway.cancelled.is_set()
            assert gateway.deletes == 1
            assert len(gateway.submissions) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("explicit_url", [False, True])
def test_default_doctor_uses_configured_remote_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_url: bool
) -> None:
    from argparse import Namespace

    from dinkster_registry import InstallError
    from dinkster_server import PackInfo
    from dinkster_workers import load_manifest
    from dinkster_workers.catalog import read_catalog

    from dinkster import compose, manager, serve

    spec = compose.PackSpec(
        Path(__file__).parents[1] / "dinkster-pack.toml",
        trust_reserved=True,
        packs={"dinkster-nodes-remote": PackInfo("Remote Nodes")},
    )
    # Doctor scans sibling packs; keep that scan inside this test's tree.
    pack = tmp_path / "packs" / "remote"
    pack.mkdir(parents=True)
    manifest = pack / "dinkster-pack.toml"
    manifest.write_bytes(Path(spec.manifest).read_bytes())
    # Published archives omit tests, so provide an explicit authoring defect
    # instead of relying on this test module's host imports being scanned.
    (pack / "invalid_authoring.py").write_text("import dinkster_workers\n", encoding="utf-8")
    spec = replace(spec, manifest=manifest)

    def prepared(spec: compose.PackSpec, **kwargs: object) -> compose.PackSpec:
        return spec

    monkeypatch.setattr(compose, "default_pack_specs", lambda: (spec,))
    monkeypatch.setattr(serve, "_prepare_default_pack", prepared)

    async def scenario() -> None:
        async with FakeGateway() as gateway:
            monkeypatch.setenv(
                "DINKSTER_REMOTE_CATALOG_BASE", "" if explicit_url else gateway.base_url
            )
            args = Namespace(
                defaults=True,
                library_root="",
                accelerator="cpu",
                remote_catalog_base=gateway.base_url if explicit_url else None,
                remote_gateway_base=None,
            )
            # Authoring diagnostics still fail doctor without discarding valid schemas.
            with pytest.raises(InstallError, match="unhealthy packs"):
                await asyncio.to_thread(manager._cmd_doctor, args)  # pyright: ignore[reportPrivateUsage]
            catalog = read_catalog(load_manifest(spec.manifest))
            assert catalog is not None
            assert "dinkster.remote.image" in catalog.schemas
            assert gateway.catalog_headers

    asyncio.run(scenario())


@pytest.mark.parametrize("catalog_mode", ["live", "persisted", "stale"])
def test_isolated_worker_announces_catalog_epoch_and_composer_replaces_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    catalog_mode: str,
) -> None:
    async def scenario() -> None:
        from dinkster_workers import diagnose

        from dinkster.compose import PackSpec, ServingComposer

        async with FakeGateway() as gateway:
            token = tmp_path / "token"
            token.write_text("session-token", encoding="utf-8")
            monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path / "vault"))
            requests: asyncio.Queue[str] = asyncio.Queue()
            composer = ServingComposer(
                worker_env={"DINKSTER_ASSET_VAULT": str(tmp_path / "vault")},
                pack_scratch_root=tmp_path / "scratch",
                on_schema_reload=requests.put_nowait,
            )
            spec = PackSpec(
                manifest=Path(__file__).parents[1] / "dinkster-pack.toml",
                trust_reserved=True,
                env={
                    "DINKSTER_REMOTE_CATALOG_BASE": gateway.base_url,
                    "DINKSTER_REMOTE_GATEWAY_BASE": gateway.base_url,
                    "DINKSTER_REMOTE_AUTH_TOKEN_FILE": str(token),
                    "DINKSTER_REMOTE_CATALOG_POLL_INTERVAL": "0.02",
                },
                asset_vault_write=True,
                require_catalog=catalog_mode != "live",
            )
            try:
                if spec.require_catalog:
                    await asyncio.to_thread(diagnose, spec.manifest, environment=spec.env)
                initial = await composer.add_pack(spec)
                assert set(composer.composition.packs) == {"dinkster-nodes-remote"}
                assert "dinkster.remote.image" in composer.composition.schemas
                assert initial.execution_arms == {"dinkster.remote.image": ("native",)}
                if catalog_mode == "stale":
                    gateway.replace_catalog(remote_schema(), remote_schema("dinkster.remote.extra"))
                engine = composer.composition.make_engine(lambda _event: None)
                result = await engine.run(
                    Graph(
                        nodes={
                            "remote": GraphNode(
                                "dinkster.remote.image", {"prompt": "through the boundary"}
                            )
                        }
                    ),
                    ["remote"],
                )
                output = result.outputs["remote"]["image"].resolve()
                assert isinstance(output, AssetRef)
                assert output.read_bytes() == gateway.output_bytes
                record = composer._records["dinkster-nodes-remote"]  # pyright: ignore[reportPrivateUsage]
                token_before = record.worker.instance_token
                assert token_before is not None
                if catalog_mode == "stale":
                    assert await asyncio.wait_for(requests.get(), 3) == "dinkster-nodes-remote"
                    await composer.reload_pack("dinkster-nodes-remote")
                    current = composer._records["dinkster-nodes-remote"]  # pyright: ignore[reportPrivateUsage]
                    token_before = current.worker.instance_token
                    assert token_before is not None
                    assert "dinkster.remote.extra" in composer.composition.schemas
                    # Discard repeated notifications from polling during the reload.
                    while not requests.empty():
                        assert requests.get_nowait() == "dinkster-nodes-remote"
                composer._schema_reload_requested(  # pyright: ignore[reportPrivateUsage]
                    "dinkster-nodes-remote", "not-active"
                )
                assert requests.empty()

                gateway.replace_catalog(remote_schema("dinkster.remote.video", version=2))
                assert await asyncio.wait_for(requests.get(), 3) == "dinkster-nodes-remote"
                result = await composer.reload_pack("dinkster-nodes-remote")
                assert "dinkster.remote.image" in result.removed_types
                assert set(result.delta.schemas) == {"dinkster.remote.video"}
                assert result.delta.execution_arms == {"dinkster.remote.video": ("native",)}
                assert "dinkster.remote.image" not in composer.composition.schemas
                assert "dinkster.remote.video" in composer.composition.schemas
                current = composer._records[  # pyright: ignore[reportPrivateUsage]
                    "dinkster-nodes-remote"
                ]
                assert current.worker.instance_token != token_before
            finally:
                await composer.close()

    asyncio.run(scenario())
