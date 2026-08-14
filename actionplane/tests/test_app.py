from __future__ import annotations

import json
from pathlib import Path

from conftest import READONLY_TOKEN, agent_headers, operator_headers

from actionplane.ledger import Ledger

COMMENT = {"tool": "tickets", "action": "comment", "params": {"repo": "allowed/repo", "body": "hi"}}


def act(client, body=None, token=None):
    payload = body or COMMENT
    headers = agent_headers(token) if token else agent_headers()
    return client.post("/v1/act", json=payload, headers=headers)


def test_unknown_token_is_rejected(client):
    response = client.post("/v1/act", json=COMMENT, headers={"authorization": "Bearer nope"})
    assert response.status_code == 401


def test_allowed_action_executes_and_is_logged(client):
    response = act(client)
    assert response.status_code == 200
    body = response.json()
    assert body["outcome"] == "allow"
    assert body["cost_usd"] == 0.1

    records = list(Ledger(client.ledger_path).read())
    kinds = [record["type"] for record in records]
    assert kinds == ["decision", "execution"]
    assert records[0]["agent"] == "ticket-bot"
    assert records[0]["owner"] == "krishna@example.com"
    assert records[1]["ok"] is True


def test_denied_action_returns_the_reason_and_is_still_logged(client):
    response = act(client, {**COMMENT, "params": {"repo": "someone/else", "body": "hi"}})
    assert response.status_code == 403
    assert response.json()["outcome"] == "denied_constraint"

    records = list(Ledger(client.ledger_path).read())
    assert [record["type"] for record in records] == ["decision"]
    assert records[0]["outcome"] == "denied_constraint"


def test_audit_log_records_policy_values_but_digests_the_payload(client):
    act(client, {**COMMENT, "params": {"repo": "allowed/repo", "body": "secret-ish"}})
    record = list(Ledger(client.ledger_path).read())[0]

    assert record["params_policy_values"] == {"repo": "allowed/repo", "body": "secret-ish"}
    assert record["params_keys"] == ["body", "repo"]
    assert len(record["params_sha256"]) == 64


def test_rate_limit_is_enforced_across_requests(client):
    for _ in range(3):
        assert act(client).status_code == 200
    blocked = act(client)
    assert blocked.status_code == 429
    assert blocked.json()["outcome"] == "denied_rate_limit"


def test_budget_is_enforced_across_requests(client):
    payout = {"tool": "payments", "action": "payout", "params": {"amount_usd": 0.6, "vendor_id": "vnd_abc"}}
    assert act(client, payout).status_code == 200
    second = act(client, payout)
    assert second.status_code == 402
    assert "daily budget" in second.json()["reason"]


def test_kill_switch_blocks_everything_until_resumed(client):
    assert client.post("/v1/kill", json={"reason": "incident"}, headers=operator_headers()).status_code == 200
    blocked = act(client)
    assert blocked.status_code == 423
    assert "incident" in blocked.json()["reason"]

    assert client.post("/v1/resume", json={}, headers=operator_headers()).status_code == 200
    assert act(client).status_code == 200


def test_kill_switch_can_target_one_agent(client):
    client.post("/v1/kill", json={"agent": "readonly-bot", "reason": "misbehaving"}, headers=operator_headers())

    assert act(client, token=READONLY_TOKEN).status_code == 423
    assert act(client).status_code == 200


def test_kill_switch_requires_the_operator_token(client):
    response = client.post("/v1/kill", json={}, headers=agent_headers())
    assert response.status_code == 401


def test_agent_cannot_read_the_audit_log(client):
    assert client.get("/v1/audit", headers=agent_headers()).status_code == 401
    assert client.get("/v1/status", headers=agent_headers()).status_code == 401


def test_destructive_action_waits_for_a_human_then_runs(client):
    response = act(client, {"tool": "tickets", "action": "purge", "params": {"repo": "allowed/repo"}})
    assert response.status_code == 202
    approval_id = response.json()["approval_id"]

    pending = client.get("/v1/approvals", headers=operator_headers()).json()["pending"]
    assert [item["approval_id"] for item in pending] == [approval_id]

    approved = client.post(
        f"/v1/approvals/{approval_id}",
        json={"approve": True, "by": "krishna@example.com"},
        headers=operator_headers(),
    )
    assert approved.status_code == 200
    assert approved.json()["outcome"] == "allow"

    records = list(Ledger(client.ledger_path).read())
    approval = [record for record in records if record["type"] == "approval"][0]
    assert approval["approved"] is True
    assert approval["by"] == "krishna@example.com"


def test_denied_approval_never_executes(client):
    response = act(client, {"tool": "tickets", "action": "purge", "params": {}})
    approval_id = response.json()["approval_id"]

    denied = client.post(
        f"/v1/approvals/{approval_id}",
        json={"approve": False, "by": "krishna@example.com", "reason": "not today"},
        headers=operator_headers(),
    )
    assert denied.json()["outcome"] == "denied_by_human"

    records = list(Ledger(client.ledger_path).read())
    assert not [record for record in records if record["type"] == "execution"]


def test_idempotency_key_prevents_a_second_execution(client):
    body = {**COMMENT, "idempotency_key": "abc-123"}
    first = act(client, body)
    second = act(client, body)

    assert first.status_code == second.status_code == 200
    assert second.json()["replayed"] is True

    executions = [record for record in Ledger(client.ledger_path).read() if record["type"] == "execution"]
    assert len(executions) == 1


def test_status_reports_spend_against_budget(client):
    act(client)
    status = client.get("/v1/status", headers=operator_headers()).json()

    assert status["agents"]["ticket-bot"]["spend_usd_today"] == 0.1
    assert status["agents"]["ticket-bot"]["daily_budget_usd"] == 1.0
    assert status["ledger_records"] >= 2


def test_audit_verify_endpoint_reports_a_broken_chain(client):
    act(client)
    assert client.get("/v1/audit/verify", headers=operator_headers()).json()["ok"] is True

    path: Path = client.ledger_path
    lines = path.read_text().splitlines()
    record = json.loads(lines[0])
    record["cost_usd"] = 0.0
    lines[0] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")

    result = client.get("/v1/audit/verify", headers=operator_headers()).json()
    assert result["ok"] is False
    assert result["broken_at"] == 1


def test_budget_and_kill_state_survive_a_restart(policy_file: Path, tmp_path: Path):
    from fastapi.testclient import TestClient

    from actionplane.app import create_app

    ledger_path = tmp_path / "audit.jsonl"
    payout = {"tool": "payments", "action": "payout", "params": {"amount_usd": 0.6, "vendor_id": "vnd_abc"}}

    with TestClient(create_app(policy_file, ledger_path)) as first:
        assert first.post("/v1/act", json=payout, headers=agent_headers()).status_code == 200
        first.post("/v1/kill", json={"agent": "readonly-bot", "reason": "left stopped"}, headers=operator_headers())

    with TestClient(create_app(policy_file, ledger_path)) as second:
        assert second.post("/v1/act", json=payout, headers=agent_headers()).status_code == 402
        assert second.post("/v1/act", json=COMMENT, headers=agent_headers(READONLY_TOKEN)).status_code == 423
        assert second.get("/v1/status", headers=operator_headers()).json()["agents"]["ticket-bot"][
            "spend_usd_today"
        ] == 0.6
