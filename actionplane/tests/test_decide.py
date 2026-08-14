from __future__ import annotations

from pathlib import Path

import pytest

from actionplane.config import PolicyError, load_policy
from actionplane.decide import (
    ALLOW,
    DENY_BUDGET,
    DENY_CONSTRAINT,
    DENY_KILLED,
    DENY_RATE_LIMIT,
    DENY_TOOL_NOT_GRANTED,
    DENY_UNKNOWN_ACTION,
    NEEDS_APPROVAL,
    Usage,
    decide,
)


@pytest.fixture
def policy(policy_file: Path):
    return load_policy(policy_file)


def call(policy, agent_id="ticket-bot", tool="tickets", action="comment", params=None, usage=None, **kwargs):
    return decide(
        policy,
        policy.agents[agent_id],
        tool,
        action,
        params if params is not None else {"repo": "allowed/repo", "body": "hi"},
        usage or Usage(),
        **kwargs,
    )


def test_allows_an_action_that_matches_policy(policy):
    decision = call(policy)
    assert decision.outcome == ALLOW
    assert decision.cost_usd == pytest.approx(0.10)
    assert decision.http_status == 200


def test_kill_switch_beats_every_other_rule(policy):
    decision = call(policy, killed=True, kill_reason="incident 42")
    assert decision.outcome == DENY_KILLED
    assert "incident 42" in decision.reason
    assert decision.http_status == 423


def test_agent_cannot_use_a_tool_it_was_not_granted(policy):
    decision = call(policy, agent_id="readonly-bot", tool="payments", action="payout", params={})
    assert decision.outcome == DENY_TOOL_NOT_GRANTED


def test_undeclared_action_is_refused(policy):
    decision = call(policy, action="delete_everything")
    assert decision.outcome == DENY_UNKNOWN_ACTION


def test_constraint_blocks_a_repo_outside_the_allow_list(policy):
    decision = call(policy, params={"repo": "someone/else", "body": "hi"})
    assert decision.outcome == DENY_CONSTRAINT
    assert "someone/else" in decision.reason


def test_missing_constrained_parameter_fails_closed(policy):
    decision = call(policy, params={"body": "hi"})
    assert decision.outcome == DENY_CONSTRAINT
    assert "'repo' is required" in decision.reason


def test_max_len_constraint_is_enforced(policy):
    decision = call(policy, params={"repo": "allowed/repo", "body": "x" * 21})
    assert decision.outcome == DENY_CONSTRAINT
    assert "over the limit" in decision.reason


def test_regex_constraint_is_enforced(policy):
    decision = call(
        policy, tool="payments", action="payout", params={"amount_usd": 1.0, "vendor_id": "bad-id"}
    )
    assert decision.outcome == DENY_CONSTRAINT
    assert "does not match" in decision.reason


def test_numeric_max_constraint_caps_a_payout(policy):
    decision = call(
        policy, tool="payments", action="payout", params={"amount_usd": 5.01, "vendor_id": "vnd_abc"}
    )
    assert decision.outcome == DENY_CONSTRAINT
    assert "exceeds the maximum" in decision.reason


def test_rate_limit_blocks_the_fourth_call_in_an_hour(policy):
    decision = call(policy, usage=Usage(action_count_last_hour=3))
    assert decision.outcome == DENY_RATE_LIMIT
    assert decision.http_status == 429


def test_budget_blocks_an_action_that_would_overspend(policy):
    decision = call(policy, usage=Usage(spend_usd_today=0.95))
    assert decision.outcome == DENY_BUDGET
    assert decision.http_status == 402


def test_budget_allows_spending_exactly_to_the_limit(policy):
    decision = call(policy, usage=Usage(spend_usd_today=0.90))
    assert decision.outcome == ALLOW


def test_payout_amount_is_priced_as_spend(policy):
    decision = call(
        policy, tool="payments", action="payout", params={"amount_usd": 0.75, "vendor_id": "vnd_abc"}
    )
    assert decision.outcome == ALLOW
    assert decision.cost_usd == pytest.approx(0.75)


def test_payout_amount_counts_against_the_daily_budget(policy):
    decision = call(
        policy,
        tool="payments",
        action="payout",
        params={"amount_usd": 0.75, "vendor_id": "vnd_abc"},
        usage=Usage(spend_usd_today=0.50),
    )
    assert decision.outcome == DENY_BUDGET


def test_destructive_action_needs_a_human(policy):
    decision = call(policy, action="purge", params={})
    assert decision.outcome == NEEDS_APPROVAL
    assert decision.http_status == 202


def test_policy_rejects_tokens_written_into_the_file(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "agents:\n  - id: a\n    token: literal\n    daily_budget_usd: 1\n    tools: [t]\n"
        "tools:\n  t:\n    adapter: echo\n    actions:\n      x: {}\n"
    )
    with pytest.raises(PolicyError, match="token_env is required"):
        load_policy(path)


def test_policy_rejects_unknown_constraint_operator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("T", "tok")
    path = tmp_path / "bad.yaml"
    path.write_text(
        "agents:\n  - id: a\n    token_env: T\n    daily_budget_usd: 1\n    tools: [t]\n"
        "tools:\n  t:\n    adapter: echo\n    actions:\n      x:\n        constraints:\n"
        "          repo:\n            starts_with: foo\n"
    )
    with pytest.raises(PolicyError, match="unknown constraint operator"):
        load_policy(path)
