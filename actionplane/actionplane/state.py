"""Runtime counters and the kill switch, rebuilt from the ledger on startup.

Budgets that reset when the process restarts are not budgets, so spend and kill
state are replayed from the audit log rather than held only in memory.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Deque

from .decide import ALLOW, Usage
from .ledger import Ledger

HOUR_SECONDS = 3600.0


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@dataclass
class KillState:
    engaged: bool = False
    reason: str | None = None
    by: str | None = None
    at: str | None = None


class State:
    """Spend, rate windows, and kill switches for every agent."""

    def __init__(self, ledger: Ledger):
        self._lock = threading.Lock()
        self._spend: dict[tuple[str, str], float] = defaultdict(float)
        self._events: dict[tuple[str, str, str], Deque[float]] = defaultdict(deque)
        self._global_kill = KillState()
        self._agent_kill: dict[str, KillState] = {}
        self._replay(ledger)

    def _replay(self, ledger: Ledger) -> None:
        for record in ledger.read():
            kind = record.get("type")
            if kind == "decision" and record.get("outcome") == ALLOW:
                ts = parse_iso(record["ts"])
                self._spend[(record["agent"], ts.date().isoformat())] += float(record.get("cost_usd", 0.0))
                key = (record["agent"], record["tool"], record["action"])
                self._events[key].append(ts.timestamp())
            elif kind in {"kill", "resume"}:
                engaged = kind == "kill"
                target = record.get("agent")
                state = KillState(engaged, record.get("reason"), record.get("by"), record.get("ts"))
                if target:
                    self._agent_kill[target] = state
                else:
                    self._global_kill = state

    def _prune(self, key: tuple[str, str, str], now: float) -> None:
        window = self._events[key]
        cutoff = now - HOUR_SECONDS
        while window and window[0] < cutoff:
            window.popleft()

    def usage(self, agent_id: str, tool: str, action: str, now: datetime) -> Usage:
        with self._lock:
            key = (agent_id, tool, action)
            self._prune(key, now.timestamp())
            return Usage(
                spend_usd_today=self._spend[(agent_id, now.date().isoformat())],
                action_count_last_hour=len(self._events[key]),
            )

    def commit(self, agent_id: str, tool: str, action: str, cost_usd: float, now: datetime) -> None:
        """Reserve spend and count the action at decision time, not after it returns."""
        with self._lock:
            self._spend[(agent_id, now.date().isoformat())] += cost_usd
            self._events[(agent_id, tool, action)].append(now.timestamp())

    def kill_state(self, agent_id: str) -> KillState:
        with self._lock:
            if self._global_kill.engaged:
                return self._global_kill
            return self._agent_kill.get(agent_id, KillState())

    def set_kill(self, *, engaged: bool, agent_id: str | None, reason: str | None, by: str, at: str) -> KillState:
        state = KillState(engaged, reason, by, at)
        with self._lock:
            if agent_id:
                self._agent_kill[agent_id] = state
            else:
                self._global_kill = state
        return state

    def snapshot(self, agents: list[str], now: datetime) -> dict[str, Any]:
        today = now.date().isoformat()
        with self._lock:
            per_agent = {
                agent: {
                    "spend_usd_today": round(self._spend[(agent, today)], 6),
                    "killed": self._global_kill.engaged or self._agent_kill.get(agent, KillState()).engaged,
                }
                for agent in agents
            }
            return {
                "day": today,
                "global_kill": vars(self._global_kill),
                "agents": per_agent,
            }
