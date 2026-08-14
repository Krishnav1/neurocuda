"""Policy loading and validation.

A policy file is the whole contract: which agents exist, which tool actions they
may take, what each action costs, and which actions a human must approve.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class PolicyError(ValueError):
    """Raised when a policy file is malformed or references a missing secret."""


_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")

CONSTRAINT_OPS = {"in", "not_in", "max", "min", "matches", "max_len"}


@dataclass(frozen=True)
class ActionRule:
    name: str
    method: str = "POST"
    path: str = "/"
    json_template: dict[str, Any] | None = None
    cost_usd: float = 0.0
    cost_from_param: str | None = None
    max_per_hour: int | None = None
    requires_approval: bool = False
    constraints: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class Tool:
    name: str
    adapter: str
    base_url: str | None
    auth_header: str | None
    actions: dict[str, ActionRule]


@dataclass(frozen=True)
class Agent:
    id: str
    token: str
    owner: str
    daily_budget_usd: float
    tools: tuple[str, ...]


@dataclass(frozen=True)
class Policy:
    agents: dict[str, Agent]
    tools: dict[str, Tool]
    path: Path | None = None

    def agent_by_token(self, token: str) -> Agent | None:
        for agent in self.agents.values():
            if _constant_time_eq(agent.token, token):
                return agent
        return None

    def rule(self, tool: str, action: str) -> ActionRule | None:
        found = self.tools.get(tool)
        if found is None:
            return None
        return found.actions.get(action)


def _constant_time_eq(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    result = 0
    for x, y in zip(a, b):
        result |= ord(x) ^ ord(y)
    return result == 0


def _expand_env(value: str, *, where: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        resolved = os.environ.get(name)
        if resolved is None:
            raise PolicyError(f"{where} references ${{{name}}} but that environment variable is not set")
        return resolved

    return _ENV_PATTERN.sub(replace, value)


def _parse_action(name: str, raw: dict[str, Any]) -> ActionRule:
    if not isinstance(raw, dict):
        raise PolicyError(f"action {name!r} must be a mapping")

    constraints = raw.get("constraints") or {}
    if not isinstance(constraints, dict):
        raise PolicyError(f"action {name!r}: constraints must be a mapping")
    for param, spec in constraints.items():
        if not isinstance(spec, dict) or not spec:
            raise PolicyError(f"action {name!r}: constraint on {param!r} must be a non-empty mapping")
        unknown = set(spec) - CONSTRAINT_OPS
        if unknown:
            raise PolicyError(
                f"action {name!r}: unknown constraint operator(s) {sorted(unknown)} on {param!r}; "
                f"supported: {sorted(CONSTRAINT_OPS)}"
            )

    cost = raw.get("cost_usd", 0.0)
    if not isinstance(cost, (int, float)) or cost < 0:
        raise PolicyError(f"action {name!r}: cost_usd must be a non-negative number")

    max_per_hour = raw.get("max_per_hour")
    if max_per_hour is not None and (not isinstance(max_per_hour, int) or max_per_hour < 0):
        raise PolicyError(f"action {name!r}: max_per_hour must be a non-negative integer")

    return ActionRule(
        name=name,
        method=str(raw.get("method", "POST")).upper(),
        path=str(raw.get("path", "/")),
        json_template=raw.get("json"),
        cost_usd=float(cost),
        cost_from_param=raw.get("cost_from_param"),
        max_per_hour=max_per_hour,
        requires_approval=bool(raw.get("requires_approval", False)),
        constraints=constraints,
    )


def _parse_tool(name: str, raw: dict[str, Any]) -> Tool:
    if not isinstance(raw, dict):
        raise PolicyError(f"tool {name!r} must be a mapping")

    adapter = str(raw.get("adapter", "echo"))
    if adapter not in {"echo", "http"}:
        raise PolicyError(f"tool {name!r}: adapter must be 'echo' or 'http', got {adapter!r}")

    base_url = raw.get("base_url")
    if adapter == "http" and not base_url:
        raise PolicyError(f"tool {name!r}: adapter 'http' requires base_url")

    auth_header = raw.get("auth_header")
    if auth_header:
        auth_header = _expand_env(str(auth_header), where=f"tool {name!r} auth_header")

    actions_raw = raw.get("actions") or {}
    if not actions_raw:
        raise PolicyError(f"tool {name!r}: at least one action must be declared")

    actions = {key: _parse_action(key, value) for key, value in actions_raw.items()}
    return Tool(name=name, adapter=adapter, base_url=base_url, auth_header=auth_header, actions=actions)


def _parse_agent(raw: dict[str, Any], tools: dict[str, Tool]) -> Agent:
    if not isinstance(raw, dict):
        raise PolicyError("each entry under 'agents' must be a mapping")

    agent_id = raw.get("id")
    if not agent_id:
        raise PolicyError("agent entry is missing 'id'")

    token_env = raw.get("token_env")
    if not token_env:
        raise PolicyError(f"agent {agent_id!r}: token_env is required so tokens never live in the policy file")
    token = os.environ.get(str(token_env))
    if not token:
        raise PolicyError(f"agent {agent_id!r}: environment variable {token_env} is not set")

    budget = raw.get("daily_budget_usd")
    if not isinstance(budget, (int, float)) or budget < 0:
        raise PolicyError(f"agent {agent_id!r}: daily_budget_usd must be a non-negative number")

    granted = tuple(raw.get("tools") or ())
    unknown = [name for name in granted if name not in tools]
    if unknown:
        raise PolicyError(f"agent {agent_id!r}: grants unknown tool(s) {unknown}")

    return Agent(
        id=str(agent_id),
        token=token,
        owner=str(raw.get("owner", "unassigned")),
        daily_budget_usd=float(budget),
        tools=granted,
    )


def load_policy(path: str | Path) -> Policy:
    path = Path(path)
    if not path.exists():
        raise PolicyError(f"policy file not found: {path}")

    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise PolicyError("policy file must contain a mapping at the top level")

    tools_raw = raw.get("tools") or {}
    if not tools_raw:
        raise PolicyError("policy must declare at least one tool")
    tools = {name: _parse_tool(name, value) for name, value in tools_raw.items()}

    agents_raw = raw.get("agents") or []
    if not agents_raw:
        raise PolicyError("policy must declare at least one agent")
    agents: dict[str, Agent] = {}
    for entry in agents_raw:
        agent = _parse_agent(entry, tools)
        if agent.id in agents:
            raise PolicyError(f"duplicate agent id {agent.id!r}")
        agents[agent.id] = agent

    tokens = {agent.token for agent in agents.values()}
    if len(tokens) != len(agents):
        raise PolicyError("two agents share the same token; every agent needs its own identity")

    return Policy(agents=agents, tools=tools, path=path)
