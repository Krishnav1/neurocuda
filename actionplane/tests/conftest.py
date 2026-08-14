from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

TICKET_TOKEN = "tok-ticket-bot-secret"
READONLY_TOKEN = "tok-readonly-bot-secret"
ADMIN_TOKEN = "tok-operator-secret"

POLICY = """
agents:
  - id: ticket-bot
    token_env: TEST_TOKEN_TICKET
    owner: krishna@example.com
    daily_budget_usd: 1.00
    tools: [tickets, payments]
  - id: readonly-bot
    token_env: TEST_TOKEN_READONLY
    owner: ops@example.com
    daily_budget_usd: 1.00
    tools: [tickets]

tools:
  tickets:
    adapter: echo
    actions:
      comment:
        cost_usd: 0.10
        max_per_hour: 3
        constraints:
          repo:
            in: [allowed/repo]
          body:
            max_len: 20
      purge:
        requires_approval: true
        cost_usd: 0.10
  payments:
    adapter: echo
    actions:
      payout:
        cost_from_param: amount_usd
        constraints:
          amount_usd:
            max: 5.00
          vendor_id:
            matches: "^vnd_[a-z0-9]{3}$"
"""


@pytest.fixture
def policy_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("TEST_TOKEN_TICKET", TICKET_TOKEN)
    monkeypatch.setenv("TEST_TOKEN_READONLY", READONLY_TOKEN)
    monkeypatch.setenv("ACTIONPLANE_ADMIN_TOKEN", ADMIN_TOKEN)
    path = tmp_path / "policy.yaml"
    path.write_text(textwrap.dedent(POLICY))
    return path


@pytest.fixture
def client(policy_file: Path, tmp_path: Path):
    from fastapi.testclient import TestClient

    from actionplane.app import create_app

    app = create_app(policy_file, tmp_path / "audit.jsonl")
    with TestClient(app) as test_client:
        test_client.ledger_path = tmp_path / "audit.jsonl"
        yield test_client


def agent_headers(token: str = TICKET_TOKEN) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


def operator_headers() -> dict[str, str]:
    return {"authorization": f"Bearer {ADMIN_TOKEN}"}
