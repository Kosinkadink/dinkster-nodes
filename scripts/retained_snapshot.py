"""Serve a GET-only API view of the same-run disposable scanner snapshot."""

import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from dinkster.registries import RegistryPublishError
from scripts.publish_official_packs import publish_official_packs

helper = "dinkster-pack-helpers"
video = "dinkster-video"
void = "dinkster-void"


def check_helper(lock, wheel, version):
    requirements = [Requirement(r) for r in lock["requirements"]]
    specs = [r.specifier for r in requirements if canonicalize_name(r.name) == helper]
    packages = [p for p in lock["packages"] if p["name"] == helper]
    if not specs and not packages:
        return 0
    if not specs or len(packages) != 1 or not all(version in s for s in specs):
        raise ValueError("missing or incompatible helper")
    package = packages[0]
    if (
        package["version"] != version
        or len(package["wheels"]) != 1
        or any(package["wheels"][0][k] != wheel[k] for k in ("filename", "size", "sha256"))
    ):
        raise ValueError("helper identity drift")
    return 1


def preflight(inputs, items, locks) -> dict:
    static = Path("scoped/static")
    responses = {}
    requests = []
    for name, item in items.items():
        path = f"/v1/packs/{name}/versions/{item['version']}"
        bindings = {}
        for variant, record in item["installLocks"].items():
            url = path + "/locks/" + variant
            responses[url] = (static / record["url"]).read_bytes()
            bindings[variant] = record | {"url": url}
        wheel = item["wheels"][0]
        responses[path] = json.dumps(
            dict(
                state="active",
                packName=name,
                version=item["version"],
                publishedBy={"principalId": "dinkster"},
                artifact={"digest": wheel["digest"], "size": wheel["size"]},
                installLocks=bindings,
            )
        ).encode()

    class API(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            requests.append(self.command)
            path = urlsplit(self.path).path
            if path.split("/")[3] in _absent:
                self.send_error(404)
                return
            raw = responses[path]
            if path.endswith("/locks/win-cpu") and path.split("/")[3] == _drift:
                raw = b"!" + raw[1:]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(raw)

    results = {}
    with ThreadingHTTPServer(("127.0.0.1", 0), API) as api, tempfile.TemporaryDirectory() as work:
        threading.Thread(target=api.serve_forever, daemon=True).start()
        for case, _absent, _drift in [
            ("missing-helper", {helper, video}, ""),
            ("missing-image", {"dinkster-image", video}, ""),
            ("retained-void-drift", {video}, void),
            ("missing-void", {video, void}, ""),
            ("candidate", {video}, ""),
            ("replay", set(), ""),
        ]:
            try:
                rows = publish_official_packs(
                    inputs / "engine",
                    inputs / "sources",
                    sorted(inputs.glob("bases/*/manifest.json")),
                    locks,
                    Path(work) / case,
                    preflight_registry=f"http://127.0.0.1:{api.server_port}",
                    candidate_releases=frozenset({video}),
                )
                missing = [r["pack"] for r in rows if r["state"] == "absent"]
                if set(missing) - {video}:
                    raise ValueError("missing retained consumer")
                results[case] = missing
            except (RegistryPublishError, ValueError) as err:
                results[case] = str(err)
        api.shutdown()
    assert results["candidate"] == [video] and results["replay"] == [], results
    for name, pack in [("missing-helper", helper), ("missing-image", "dinkster-image")]:
        assert pack in results[name] and "required provider is not active" in results[name], results
    assert (
        void in results["retained-void-drift"]
        and "cannot verify published lock" in results["retained-void-drift"]
    )
    assert results["missing-void"] == "missing retained consumer"
    return dict(results=results, gets=len(requests))
