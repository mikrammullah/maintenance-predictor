"""Shared fixtures: an isolated site folder per test, and a fake OpenAI-compatible server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


@pytest.fixture(autouse=True)
def isolated_site(tmp_path, monkeypatch):
    monkeypatch.setenv("MP_SITE_DIR", str(tmp_path / "site"))
    monkeypatch.setenv("MP_SETTINGS_FILE", str(tmp_path / "site.yaml"))
    monkeypatch.setenv("MP_SECRETS_FILE", str(tmp_path / ".secrets.env"))
    for v in ["LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY", "ADMIN_PASSWORD"]:
        monkeypatch.delenv(v, raising=False)
    return tmp_path



# ---------- OpenAI-compatible adapter against a fake server ----------
class _FakeServer(BaseHTTPRequestHandler):
    reply = ""
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeServer.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": _FakeServer.reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_llm_server(monkeypatch):
    for v in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    srv = HTTPServer(("127.0.0.1", 0), _FakeServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _FakeServer.seen = []
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


