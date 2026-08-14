"""The decision: may this agent take this action right now?

Pure functions only. No network, no clock of its own, no logging. Everything the
decision depends on is passed in, which is what makes the rules testable and the
audit log trustworthy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .config import ActionRule, Agent, Policy

ALLOW = "allow"
NEEDS_APPROVAL = "needs_approval"

DENY_KILLED = "denied_kill_switch"
DENY_TOOL_NOT_GRANTED = "denied_tool_not_granted"
DENY_UNKNOWN_ACTION = "denied_unknown_action"
DENY_CONSTRAINT = "denied_constraint"
DENY_RATE_LIMIT = "denied_rate_limit"
DENY_BUDGET = "denied_budget"

_HTTP_STATUS = {
    DENY_KILLED: 423,
    DENY_TOOL_NOT_GRANTED: 403,
    DENY_UNKNOWN_ACTION: 403,
    DENY_CONSTRAINT: 403,
    DENY_RATE_LIMIT: 429,
    DENY_BUDGET: 402,
}


@dataclass(frozen=True)
class Usage:
    """What this agent has already done, as of the moment of the request."""

    spend_usd_today: float = 0.0
    action_count_last_hour: int = 0


@dataclass(frozen=True)
class Decision:
    outcome: str
    reason: str
    cost_usd: float = 0.0
    rule: ActionRule | None = None

    @property
    def allowed(self) -> bool:
        return self.outcome == ALLOW

    @property
    def denied(self) -> bool:
        return self.outcome.startswith("denied_")

    @property
    def http_status(self) -> int:
        if self.outcome == ALLOW:
            return 200
        if self.outcome == NEEDS_APPROVAL:
            return 202
        return _HTTP_STATUS.get(self.outcome, 403)


def resolve_cost(rule: ActionRule, params: dict[str, Any]) -> tuple[float, str | None]:
    cost = rule.cost_usd
    if rule.cost_from_param:
        raw = params.get(rule.cost_from_param)
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            return cost, f"{rule.cost_from_param!r} must be a number to price this action"
        if raw < 0:
            return cost, f"{rule.cost_from_param!r} must not be negative"
        cost += float(raw)
    return cost, None


def check_constraints(rule: ActionRule, params: dict[str, Any]) -> str | None:
    for param, spec in rule.constraints.items():
        if param not in params:
            return f"{param!r} is required by policy but was not supplied"
        value = params[param]

        if "in" in spec and value not in spec["in"]:
            return f"{param}={value!r} is not in the allowed list {spec['in']}"
        if "not_in" in spec and value in spec["not_in"]:
            return f"{param}={value!r} is explicitly blocked"
        if "max" in spec:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return f"{param!r} must be a number to compare against max"
            if value > spec["max"]:
                return f"{param}={value} exceeds the maximum of {spec['max']}"
        if "min" in spec:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return f"{param!r} must be a number to compare against min"
            if value < spec["min"]:
                return f"{param}={value} is below the minimum of {spec['min']}"
        if "matches" in spec:
            if not isinstance(value, str) or not re.fullmatch(spec["matches"], value):
                return f"{param}={value!r} does not match the required pattern {spec['matches']!r}"
        if "max_len" in spec:
            try:
                length = len(value)
            except TypeError:
                return f"{param!r} has no length to compare against max_len"
            if length > spec["max_len"]:
                return f"{param!r} is {length} long, over the limit of {spec['max_len']}"
    return None


def decide(
    policy: Policy,
    agent: Agent,
    tool: str,
    action: str,
    params: dict[str, Any],
    usage: Usage,
    *,
    killed: bool = False,
    kill_reason: str | None = None,
) -> Decision:
    if killed:
        detail = f": {kill_reason}" if kill_reason else ""
        return Decision(DENY_KILLED, f"the kill switch is engaged{detail}")

    if tool not in agent.tools:
        return Decision(DENY_TOOL_NOT_GRANTED, f"agent {agent.id!r} is not granted the tool {tool!r}")

    rule = policy.rule(tool, action)
    if rule is None:
        return Decision(DENY_UNKNOWN_ACTION, f"{tool}.{action} is not a declared action")

    failure = check_constraints(rule, params)
    if failure:
        return Decision(DENY_CONSTRAINT, failure, rule=rule)

    cost, cost_error = resolve_cost(rule, params)
    if cost_error:
        return Decision(DENY_CONSTRAINT, cost_error, rule=rule)

    if rule.max_per_hour is not None and usage.action_count_last_hour >= rule.max_per_hour:
        return Decision(
            DENY_RATE_LIMIT,
            f"{tool}.{action} is capped at {rule.max_per_hour} per hour and "
            f"{usage.action_count_last_hour} have already run",
            cost,
            rule,
        )

    if usage.spend_usd_today + cost > agent.daily_budget_usd + 1e-9:
        return Decision(
            DENY_BUDGET,
            f"this action costs ${cost:.4f}; agent {agent.id!r} has spent "
            f"${usage.spend_usd_today:.4f} of its ${agent.daily_budget_usd:.2f} daily budget",
            cost,
            rule,
        )

    if rule.requires_approval:
        return Decision(NEEDS_APPROVAL, f"{tool}.{action} requires a human decision before it runs", cost, rule)

    return Decision(ALLOW, "allowed by policy", cost, rule)
