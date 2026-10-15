#!/usr/bin/env python3
"""Minimal reverse proxy between Open WebUI and hailo-ollama (standard library only).

hailo-ollama 5.1.1 only parses a minimal subset of the Ollama chat API. Open WebUI
always adds further fields (at least ``keep_alive``) to /api/chat requests, which
makes hailo-ollama fail with HTTP 500 ("Value is NOT a Primitive type").

This proxy forwards every request unchanged, except /api/chat and /api/generate,
where the JSON body is reduced to the fields hailo-ollama accepts. Streaming
responses are relayed chunk by chunk; every connection is closed afterwards.

Usage:
    python3 hailo_ollama_proxy.py
    # then start Open WebUI with OLLAMA_BASE_URL=http://127.0.0.1:8001

See ../README.md, section "Fix: reverse proxy that strips unsupported fields".
"""

import json
import http.client
import http.server
import socketserver

TARGET_HOST = "127.0.0.1"
TARGET_PORT = 8000  # hailo-ollama
LISTEN_PORT = 8001  # Open WebUI points here

ALLOWED_FIELDS = {"model", "messages", "prompt", "stream"}
FILTERED_PATHS = {"/api/chat", "/api/generate"}


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    def _forward(self, method):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""

        if self.path in FILTERED_PATHS and body:
            payload = json.loads(body)
            payload = {k: v for k, v in payload.items() if k in ALLOWED_FIELDS}
            body = json.dumps(payload).encode()

        conn = http.client.HTTPConnection(TARGET_HOST, TARGET_PORT)
        conn.request(method, self.path, body=body, headers={
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
        })
        response = conn.getresponse()

        self.send_response(response.status)
        content_type = response.getheader("Content-Type", "application/json")
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        self.end_headers()

        while True:
            chunk = response.read(4096)
            if not chunk:
                break
            self.wfile.write(chunk)
        conn.close()

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", LISTEN_PORT), ProxyHandler)
    print(f"Listening on 0.0.0.0:{LISTEN_PORT}, forwarding to "
          f"{TARGET_HOST}:{TARGET_PORT}, stripping fields outside "
          f"{ALLOWED_FIELDS} for {FILTERED_PATHS}.")
    server.serve_forever()
