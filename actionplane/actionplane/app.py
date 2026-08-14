"""HTTP surface of the control plane.

An agent asks for permission and gets execution in the same call:

    POST /v1/act  { tool, action, params }

The plane authenticates the agent, applies policy, reserves budget, writes the
decision to the ledger, and only then talks to the tool.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .adapters import AdapterError, execute
from .config import Agent, Policy, load_policy
from .dashboard import DASHBOARD_HTML
from .decide import ALLOW, NEEDS_APPROVAL, Decision, decide
from .ledger import Ledger
from .state import State, iso, utc_now


class ActRequest(BaseModel):
    tool: str
    action: str
    params: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    reason: str | None = None


class KillRequest(BaseModel):
    agent: str | None = None
    reason: str | None = None


class ApprovalDecision(BaseModel):
    approve: bool
    by: str
    reason: str | None = None


def _params_fingerprint(params: dict[str, Any], decision: Decision) -> dict[str, Any]:
    """Log what policy actually judged, plus a digest of everything else."""
    watched: dict[str, Any] = {}
    if decision.rule is not None:
        for key in decision.rule.constraints:
            if key in params:
                watched[key] = params[key]
        if decision.rule.cost_from_param and decision.rule.cost_from_param in params:
            watched[decision.rule.cost_from_param] = params[decision.rule.cost_from_param]
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    return {
        "params_keys": sorted(params),
        "params_policy_values": watched,
        "params_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
    }


def create_app(
    policy_path: str | Path,
    ledger_path: str | Path = "audit.jsonl",
    *,
    dry_run: bool = False,
    admin_token: str | None = None,
) -> FastAPI:
    policy: Policy = load_policy(policy_path)
    ledger = Ledger(ledger_path)
    state = State(ledger)
    admin = admin_token or os.environ.get("ACTIONPLANE_ADMIN_TOKEN")
    if not admin:
        raise RuntimeError("set ACTIONPLANE_ADMIN_TOKEN so kill-switch and audit endpoints are not open to anyone")

    pending: dict[str, dict[str, Any]] = {}
    replies: dict[str, dict[str, Any]] = {}
    guard = threading.Lock()

    app = FastAPI(title="ActionPlane", version="0.1.0", docs_url="/docs")

    def current_agent(authorization: str = Header(default="")) -> Agent:
        token = authorization.removeprefix("Bearer ").strip()
        agent = policy.agent_by_token(token) if token else None
        if agent is None:
            raise HTTPException(status_code=401, detail="unknown or missing agent token")
        return agent

    def require_operator(authorization: str = Header(default="")) -> str:
        token = authorization.removeprefix("Bearer ").strip()
        if token != admin:
            raise HTTPException(status_code=401, detail="operator token required")
        return token

    def log_decision(
        request_id: str,
        agent: Agent,
        body: ActRequest,
        decision: Decision,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "ts": iso(utc_now()),
            "type": "decision",
            "request_id": request_id,
            "agent": agent.id,
            "owner": agent.owner,
            "tool": body.tool,
            "action": body.action,
            "outcome": decision.outcome,
            "reason": decision.reason,
            "cost_usd": round(decision.cost_usd, 6),
            "idempotency_key": body.idempotency_key,
            "agent_reason": body.reason,
            **_params_fingerprint(body.params, decision),
        }
        entry.update(extra or {})
        return ledger.append(entry)

    def run_action(request_id: str, agent: Agent, body: ActRequest, decision: Decision) -> JSONResponse:
        tool = policy.tools[body.tool]
        assert decision.rule is not None
        try:
            result = execute(tool, decision.rule, body.params, dry_run=dry_run)
        except AdapterError as exc:
            ledger.append(
                {
                    "ts": iso(utc_now()),
                    "type": "execution",
                    "request_id": request_id,
                    "agent": agent.id,
                    "tool": body.tool,
                    "action": body.action,
                    "ok": False,
                    "error": str(exc),
                }
            )
            raise HTTPException(status_code=502, detail=f"tool call failed: {exc}") from exc

        ledger.append(
            {
                "ts": iso(utc_now()),
                "type": "execution",
                "request_id": request_id,
                "agent": agent.id,
                "tool": body.tool,
                "action": body.action,
                "ok": 200 <= result.status < 300,
                "upstream_status": result.status,
                "duration_ms": result.duration_ms,
                "dry_run": result.dry_run,
            }
        )
        payload = {
            "request_id": request_id,
            "outcome": ALLOW,
            "cost_usd": round(decision.cost_usd, 6),
            "upstream_status": result.status,
            "dry_run": result.dry_run,
            "result": result.body,
        }
        if body.idempotency_key:
            replies[f"{agent.id}:{body.idempotency_key}"] = payload
        return JSONResponse(payload, status_code=200)

    @app.post("/v1/act")
    def act(body: ActRequest, agent: Agent = Depends(current_agent)) -> JSONResponse:
        now = utc_now()
        request_id = uuid.uuid4().hex

        if body.idempotency_key:
            cached = replies.get(f"{agent.id}:{body.idempotency_key}")
            if cached is not None:
                return JSONResponse({**cached, "replayed": True}, status_code=200)

        kill = state.kill_state(agent.id)
        usage = state.usage(agent.id, body.tool, body.action, now)

        with guard:
            decision = decide(
                policy,
                agent,
                body.tool,
                body.action,
                body.params,
                usage,
                killed=kill.engaged,
                kill_reason=kill.reason,
            )
            if decision.outcome in {ALLOW, NEEDS_APPROVAL}:
                state.commit(agent.id, body.tool, body.action, decision.cost_usd, now)

        if decision.denied:
            log_decision(request_id, agent, body, decision)
            return JSONResponse(
                {
                    "request_id": request_id,
                    "outcome": decision.outcome,
                    "reason": decision.reason,
                    "cost_usd": round(decision.cost_usd, 6),
                },
                status_code=decision.http_status,
            )

        if decision.outcome == NEEDS_APPROVAL:
            approval_id = uuid.uuid4().hex[:12]
            log_decision(request_id, agent, body, decision, {"approval_id": approval_id})
            pending[approval_id] = {
                "approval_id": approval_id,
                "request_id": request_id,
                "agent": agent.id,
                "tool": body.tool,
                "action": body.action,
                "params": body.params,
                "cost_usd": decision.cost_usd,
                "requested_at": iso(now),
                "reason": body.reason,
                "_decision": decision,
                "_body": body,
                "_agent": agent,
            }
            return JSONResponse(
                {
                    "request_id": request_id,
                    "outcome": NEEDS_APPROVAL,
                    "approval_id": approval_id,
                    "reason": decision.reason,
                    "cost_usd": round(decision.cost_usd, 6),
                },
                status_code=202,
            )

        log_decision(request_id, agent, body, decision)
        return run_action(request_id, agent, body, decision)

    @app.get("/v1/approvals")
    def list_approvals(_: str = Depends(require_operator)) -> dict[str, Any]:
        return {
            "pending": [
                {key: value for key, value in item.items() if not key.startswith("_")} for item in pending.values()
            ]
        }

    @app.post("/v1/approvals/{approval_id}")
    def decide_approval(
        approval_id: str, body: ApprovalDecision, _: str = Depends(require_operator)
    ) -> JSONResponse:
        item = pending.pop(approval_id, None)
        if item is None:
            raise HTTPException(status_code=404, detail="no such pending approval")

        ledger.append(
            {
                "ts": iso(utc_now()),
                "type": "approval",
                "request_id": item["request_id"],
                "approval_id": approval_id,
                "agent": item["agent"],
                "tool": item["tool"],
                "action": item["action"],
                "approved": body.approve,
                "by": body.by,
                "reason": body.reason,
            }
        )

        if not body.approve:
            return JSONResponse(
                {"approval_id": approval_id, "outcome": "denied_by_human", "by": body.by}, status_code=200
            )

        return run_action(item["request_id"], item["_agent"], item["_body"], item["_decision"])

    @app.post("/v1/kill")
    def kill(body: KillRequest, _: str = Depends(require_operator)) -> dict[str, Any]:
        at = iso(utc_now())
        ledger.append(
            {"ts": at, "type": "kill", "agent": body.agent, "reason": body.reason, "by": "operator"}
        )
        result = state.set_kill(engaged=True, agent_id=body.agent, reason=body.reason, by="operator", at=at)
        return {"killed": True, "scope": body.agent or "global", **vars(result)}

    @app.post("/v1/resume")
    def resume(body: KillRequest, _: str = Depends(require_operator)) -> dict[str, Any]:
        at = iso(utc_now())
        ledger.append(
            {"ts": at, "type": "resume", "agent": body.agent, "reason": body.reason, "by": "operator"}
        )
        state.set_kill(engaged=False, agent_id=body.agent, reason=body.reason, by="operator", at=at)
        return {"killed": False, "scope": body.agent or "global"}

    @app.get("/v1/status")
    def status(_: str = Depends(require_operator)) -> dict[str, Any]:
        now = utc_now()
        snapshot = state.snapshot(list(policy.agents), now)
        for agent_id, info in snapshot["agents"].items():
            info["daily_budget_usd"] = policy.agents[agent_id].daily_budget_usd
            info["owner"] = policy.agents[agent_id].owner
        snapshot["ledger_records"] = ledger.seq
        snapshot["pending_approvals"] = len(pending)
        snapshot["dry_run"] = dry_run
        return snapshot

    @app.get("/v1/audit")
    def audit(limit: int = 50, _: str = Depends(require_operator)) -> dict[str, Any]:
        return {"records": ledger.tail(limit)}

    @app.get("/v1/audit/verify")
    def audit_verify(_: str = Depends(require_operator)) -> dict[str, Any]:
        return vars(ledger.verify())

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        return HTMLResponse(DASHBOARD_HTML)

    app.state.policy = policy
    app.state.ledger = ledger
    app.state.plane_state = state
    return app
