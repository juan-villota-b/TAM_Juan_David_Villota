"""Local stand-in for Caddy's handle_path /tam/*: strips the prefix and proxies."""

from __future__ import annotations

import http.client
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = ("127.0.0.1", 8013)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def proxy(self) -> None:
        if self.path == "/tam":
            self.send_response(308)
            self.send_header("Location", "/tam/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not self.path.startswith("/tam/"):
            body = b"dashboard stub"
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        upstream_path = self.path[4:]
        length = int(self.headers.get("Content-Length") or 0)
        payload = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items() if k.lower() != "host"}
        conn = http.client.HTTPConnection(*UPSTREAM)
        conn.request(self.command, upstream_path, body=payload, headers=headers)
        response = conn.getresponse()
        body = response.read()
        self.send_response(response.status)
        for key, value in response.getheaders():
            if key.lower() not in {"transfer-encoding", "connection", "content-length"}:
                self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = proxy
    do_POST = proxy
    do_HEAD = proxy

    def log_message(self, *_args) -> None:
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8014
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
