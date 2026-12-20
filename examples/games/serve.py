#!/usr/bin/env python3
"""Serve the Tortoise example games and proxy /v1/* to a running Tortoise server.

Tortoise does not send CORS headers, so the browser games talk to this
same-origin proxy instead. Standard library only.

    python3 examples/games/serve.py            # http://127.0.0.1:8765
    TORTOISE_URL=http://127.0.0.1:8000 PORT=8765 python3 examples/games/serve.py
"""
import http.client
import os
import sys
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = urllib.parse.urlparse(os.environ.get("TORTOISE_URL", "http://127.0.0.1:8000"))
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8765"))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def log_message(self, fmt, *args):
        if not self.path.startswith("/v1/"):
            super().log_message(fmt, *args)

    def _proxy(self, method):
        body = None
        if method == "POST":
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        conn = http.client.HTTPConnection(UPSTREAM.hostname, UPSTREAM.port or 80, timeout=600)
        try:
            conn.request(method, self.path, body=body,
                         headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
            resp = conn.getresponse()
        except OSError as e:
            self.send_error(502, f"Tortoise not reachable at {UPSTREAM.geturl()}: {e}")
            return
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                chunk = resp.read1(8192)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser went away; dropping the upstream connection frees the slot
        finally:
            conn.close()
        self.close_connection = True

    def do_GET(self):
        if self.path.startswith("/v1/"):
            return self._proxy("GET")
        return super().do_GET()

    def do_POST(self):
        if self.path.startswith("/v1/"):
            return self._proxy("POST")
        self.send_error(404)


if __name__ == "__main__":
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Tortoise games: http://{HOST}:{PORT}/  (proxying /v1 -> {UPSTREAM.geturl()})", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
