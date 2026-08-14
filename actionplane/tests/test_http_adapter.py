"""The plane holds the tool credential; the agent never sees it.

These tests run a real HTTP server so the forwarded request, header, and body are
observed rather than mocked.
"""

from __future__ import annotations

import json
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from conftest import ADMIN_TOKEN, agent_headers

received: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        length = int(self.headers.get("content-length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        received.append(
            {
                "path": self.path,
                "authorization": self.headers.get("authorization"),
                "body": json.loads(raw or b"{}"),
            }
        )
        payload = json.dumps({"id": 4242, "ok": True}).encode()
        self.send_response(201)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        return


@pytest.fixture
def upstream():
    received.clear()
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def http_client(tmp_path: Path, upstream: str, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    from actionplane.app import create_app

    monkeypatch.setenv("TEST_TOKEN_TICKET", "tok-ticket-bot-secret")
    monkeypatch.setenv("ACTIONPLANE_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("UPSTREAM_TOKEN", "super-secret-tool-credential")

    policy = tmp_path / "policy.yaml"
    policy.write_text(
        textwrap.dedent(
            f"""
            agents:
              - id: ticket-bot
                token_env: TEST_TOKEN_TICKET
                owner: krishna@example.com
                daily_budget_usd: 1.00
                tools: [tickets]
            tools:
              tickets:
                adapter: http
                base_url: {upstream}
                auth_header: "Bearer ${{UPSTREAM_TOKEN}}"
                actions:
                  comment:
                    method: POST
                    path: /repos/{{repo}}/issues/{{number}}/comments
                    json:
                      body: "{{body}}"
                    cost_usd: 0.01
            """
        )
    )
    with TestClient(create_app(policy, tmp_path / "audit.jsonl")) as client:
        yield client


def test_plane_forwards_the_call_with_its_own_credential(http_client):
    response = http_client.post(
        "/v1/act",
        json={
            "tool": "tickets",
            "action": "comment",
            "params": {"repo": "krishnav1/neurocuda", "number": 7, "body": "looking into it"},
        },
        headers=agent_headers(),
    )

    assert response.status_code == 200
    assert response.json()["upstream_status"] == 201
    assert response.json()["result"] == {"id": 4242, "ok": True}

    assert len(received) == 1
    assert received[0]["path"] == "/repos/krishnav1/neurocuda/issues/7/comments"
    assert received[0]["body"] == {"body": "looking into it"}
    assert received[0]["authorization"] == "Bearer super-secret-tool-credential"


def test_a_blocked_action_never_reaches_the_tool(http_client):
    response = http_client.post(
        "/v1/act",
        json={"tool": "tickets", "action": "wipe_database", "params": {}},
        headers=agent_headers(),
    )

    assert response.status_code == 403
    assert received == []


def test_dry_run_decides_and_logs_without_calling_the_tool(tmp_path: Path, upstream: str, monkeypatch):
    from fastapi.testclient import TestClient

    from actionplane.app import create_app

    monkeypatch.setenv("TEST_TOKEN_TICKET", "tok-ticket-bot-secret")
    monkeypatch.setenv("ACTIONPLANE_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("UPSTREAM_TOKEN", "super-secret-tool-credential")

    policy = tmp_path / "policy.yaml"
    policy.write_text(
        textwrap.dedent(
            f"""
            agents:
              - id: ticket-bot
                token_env: TEST_TOKEN_TICKET
                owner: krishna@example.com
                daily_budget_usd: 1.00
                tools: [tickets]
            tools:
              tickets:
                adapter: http
                base_url: {upstream}
                actions:
                  comment:
                    method: POST
                    path: /x
                    cost_usd: 0.01
            """
        )
    )
    with TestClient(create_app(policy, tmp_path / "audit.jsonl", dry_run=True)) as client:
        response = client.post(
            "/v1/act",
            json={"tool": "tickets", "action": "comment", "params": {}},
            headers=agent_headers(),
        )

    assert response.status_code == 200
    assert response.json()["dry_run"] is True
    assert received == []
