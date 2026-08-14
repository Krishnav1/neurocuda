"""Execution of an approved action against the real tool.

The control plane never lets an agent hold the upstream credential. The agent
presents its own token, the plane decides, and only then does the plane use the
tool credential from its own environment.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import ActionRule, Tool


class AdapterError(RuntimeError):
    pass


@dataclass
class ExecutionResult:
    status: int
    body: Any
    duration_ms: int
    dry_run: bool = False


def _render(template: Any, params: dict[str, Any]) -> Any:
    if isinstance(template, str):
        try:
            return template.format(**params)
        except KeyError as exc:
            raise AdapterError(f"template needs parameter {exc.args[0]!r} which was not supplied") from exc
    if isinstance(template, dict):
        return {key: _render(value, params) for key, value in template.items()}
    if isinstance(template, list):
        return [_render(item, params) for item in template]
    return template


def execute(
    tool: Tool,
    rule: ActionRule,
    params: dict[str, Any],
    *,
    dry_run: bool = False,
    timeout: float = 10.0,
) -> ExecutionResult:
    started = time.perf_counter()

    if tool.adapter == "echo" or dry_run:
        body = {"echoed": params, "tool": tool.name, "action": rule.name}
        return ExecutionResult(200, body, _elapsed_ms(started), dry_run=dry_run or tool.adapter == "echo")

    url = f"{str(tool.base_url).rstrip('/')}{_render(rule.path, params)}"
    headers = {"accept": "application/json"}
    if tool.auth_header:
        headers["authorization"] = tool.auth_header

    payload = _render(rule.json_template, params) if rule.json_template is not None else None

    try:
        response = httpx.request(rule.method, url, headers=headers, json=payload, timeout=timeout)
    except httpx.HTTPError as exc:
        raise AdapterError(f"{tool.name}.{rule.name} could not reach {url}: {exc}") from exc

    try:
        body = response.json()
    except ValueError:
        body = response.text

    return ExecutionResult(response.status_code, body, _elapsed_ms(started))


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
