"""Defect alerts. Webhook, Slack, and email are optional; the log always runs.

Set any of these environment variables. Unset channels are skipped.

- ``QC_WEBHOOK_URL``: POST the event JSON.
- ``QC_SLACK_WEBHOOK_URL``: POST ``{"text": "..."}`` to an incoming webhook.
- ``QC_ALERT_EMAIL_TO`` plus ``QC_SMTP_HOST`` and ``QC_SMTP_FROM``: send one mail.
- ``QC_ALERT_LOG``: JSONL path. Defaults to ``data/qc/alerts.jsonl``.
"""

from __future__ import annotations

import json
import os
import smtplib
import urllib.error
import urllib.request
from email.message import EmailMessage
from pathlib import Path


def alert_log_path() -> Path:
    raw = os.environ.get("QC_ALERT_LOG", "data/qc/alerts.jsonl")
    return Path(raw)


def dispatch_alert(event: dict, log_path: Path | None = None) -> dict:
    """Notify configured channels. Failures are recorded, not raised.

    A JSON line is always appended, so a missing webhook still leaves a trace.
    """
    path = log_path or alert_log_path()
    channels: list[str] = []
    errors: dict[str, str] = {}

    webhook = os.environ.get("QC_WEBHOOK_URL", "").strip()
    if webhook:
        try:
            _post_json(webhook, event)
            channels.append("webhook")
        except Exception as exc:  # noqa: BLE001 — one channel must not block the others
            errors["webhook"] = str(exc)

    slack = os.environ.get("QC_SLACK_WEBHOOK_URL", "").strip()
    if slack:
        try:
            _post_json(slack, {"text": _slack_text(event)})
            channels.append("slack")
        except Exception as exc:  # noqa: BLE001
            errors["slack"] = str(exc)

    if _email_configured():
        try:
            _send_email(event)
            channels.append("email")
        except Exception as exc:  # noqa: BLE001
            errors["email"] = str(exc)

    channels.append("log")
    record = {"event": event, "channels": channels, "errors": errors}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return {"channels": channels, "errors": errors, "log_path": str(path)}


def _post_json(url: str, payload: dict, timeout: float = 10.0) -> None:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "iad-qc/0.1"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


def _slack_text(event: dict) -> str:
    return (
        f"Defect alert: {event.get('category', 'unknown')} "
        f"score {event.get('score')} (threshold {event.get('threshold')}) "
        f"file {event.get('filename', '')}"
    )


def _email_configured() -> bool:
    return bool(
        os.environ.get("QC_ALERT_EMAIL_TO", "").strip()
        and os.environ.get("QC_SMTP_HOST", "").strip()
        and os.environ.get("QC_SMTP_FROM", "").strip()
    )


def _send_email(event: dict) -> None:
    message = EmailMessage()
    message["Subject"] = f"Defect alert: {event.get('category', 'part')}"
    message["From"] = os.environ["QC_SMTP_FROM"].strip()
    message["To"] = os.environ["QC_ALERT_EMAIL_TO"].strip()
    message.set_content(json.dumps(event, indent=2))
    host = os.environ["QC_SMTP_HOST"].strip()
    port = int(os.environ.get("QC_SMTP_PORT", "587"))
    user = os.environ.get("QC_SMTP_USER", "").strip()
    password = os.environ.get("QC_SMTP_PASSWORD", "")
    with smtplib.SMTP(host, port, timeout=10) as client:
        client.ehlo()
        if port != 25:
            try:
                client.starttls()
                client.ehlo()
            except smtplib.SMTPException:
                pass
        if user:
            client.login(user, password)
        client.send_message(message)


def read_recent_alerts(log_path: Path | None = None, limit: int = 20) -> list[dict]:
    path = log_path or alert_log_path()
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
