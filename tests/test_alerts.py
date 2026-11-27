"""Alert channels. The HTTP target is a local server, not Slack or a real inbox."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from iad.qc.alerts import dispatch_alert


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self.server.posts.append((self.path, body))  # type: ignore[attr-defined]
        self.send_response(204)
        self.end_headers()

    def log_message(self, fmt: str, *args) -> None:
        return


@pytest.fixture
def sink():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    server.posts = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()


def test_log_is_written_when_no_channel_is_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("QC_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("QC_SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("QC_ALERT_EMAIL_TO", raising=False)
    log_path = tmp_path / "alerts.jsonl"
    result = dispatch_alert({"category": "toothbrush", "score": 2.0}, log_path=log_path)
    assert result["channels"] == ["log"]
    record = json.loads(log_path.read_text().strip())
    assert record["event"]["category"] == "toothbrush"


def test_webhook_and_slack_receive_json(sink: HTTPServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    port = sink.server_address[1]
    monkeypatch.setenv("QC_WEBHOOK_URL", f"http://127.0.0.1:{port}/hook")
    monkeypatch.setenv("QC_SLACK_WEBHOOK_URL", f"http://127.0.0.1:{port}/slack")
    monkeypatch.delenv("QC_ALERT_EMAIL_TO", raising=False)
    result = dispatch_alert(
        {"category": "bottle", "score": 3.5, "threshold": 1.7, "filename": "a.png"},
        log_path=tmp_path / "alerts.jsonl",
    )
    assert result["channels"] == ["webhook", "slack", "log"]
    posts = sink.posts  # type: ignore[attr-defined]
    paths = [path for path, _ in posts]
    assert paths == ["/hook", "/slack"]
    hook = json.loads(posts[0][1])
    slack = json.loads(posts[1][1])
    assert hook["filename"] == "a.png"
    assert "text" in slack and "bottle" in slack["text"]


def test_email_uses_smtp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sent = {}

    class _SMTP:
        def __init__(self, host, port, timeout=10):
            sent["host"] = host
            sent["port"] = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def ehlo(self):
            return

        def starttls(self):
            return

        def login(self, user, password):
            sent["user"] = user

        def send_message(self, message):
            sent["subject"] = message["Subject"]
            sent["to"] = message["To"]

    monkeypatch.delenv("QC_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("QC_SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.setenv("QC_ALERT_EMAIL_TO", "line@example.com")
    monkeypatch.setenv("QC_SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("QC_SMTP_PORT", "587")
    monkeypatch.setenv("QC_SMTP_FROM", "qc@example.com")
    monkeypatch.setenv("QC_SMTP_USER", "qc")
    monkeypatch.setenv("QC_SMTP_PASSWORD", "secret")
    monkeypatch.setattr("iad.qc.alerts.smtplib.SMTP", _SMTP)
    result = dispatch_alert({"category": "screw", "score": 4.0}, log_path=tmp_path / "alerts.jsonl")
    assert "email" in result["channels"]
    assert sent["host"] == "smtp.example.com"
    assert sent["to"] == "line@example.com"
    assert "screw" in sent["subject"]


def test_a_failing_webhook_does_not_drop_the_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QC_WEBHOOK_URL", "http://127.0.0.1:1/nowhere")
    monkeypatch.delenv("QC_SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("QC_ALERT_EMAIL_TO", raising=False)
    result = dispatch_alert({"category": "tile", "score": 1.0}, log_path=tmp_path / "alerts.jsonl")
    assert "webhook" in result["errors"]
    assert "log" in result["channels"]
    assert (tmp_path / "alerts.jsonl").is_file()
