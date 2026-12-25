"""Stand between the workflow compiler and an engine, and keep the job request the compiler
submits instead of passing it on, so the compiled graph can be read without running it.

    python capture_compiled.py LISTEN_PORT ENGINE_PORT OUT.json

Every other request goes to the engine on ENGINE_PORT and its answer back. The job request
is written to OUT.json and answered with 503, which ends the compiler's run.
"""

from __future__ import annotations

import http.server
import sys
import urllib.error
import urllib.request

LISTEN, ENGINE, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
# Headers that describe one connection, not the message carried over it.
PER_CONNECTION = {"host", "content-length", "connection", "transfer-encoding"}


class Handler(http.server.BaseHTTPRequestHandler):
    def forward(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.command == "POST" and self.path.split("?")[0].rstrip("/") == "/api/jobs":
            with open(OUT, "wb") as kept:
                kept.write(body)
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        headers = {k: v for k, v in self.headers.items() if k.lower() not in PER_CONNECTION}
        request = urllib.request.Request(
            f"http://127.0.0.1:{ENGINE}{self.path}",
            data=body or None,
            headers=headers,
            method=self.command,
        )
        try:
            response = urllib.request.urlopen(request)
        except urllib.error.HTTPError as refused:
            response = refused
        payload = response.read()
        self.send_response(response.status)
        for name, value in response.headers.items():
            if name.lower() not in PER_CONNECTION:
                self.send_header(name, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = forward

    def log_message(self, *args: object) -> None:
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", LISTEN), Handler).serve_forever()
