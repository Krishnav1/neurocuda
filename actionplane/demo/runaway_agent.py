"""A misbehaving agent, run against the control plane.

The agent is deliberately wrong in the ways real agents are wrong: it wanders
outside its repo, it retries in a loop, it tries to move too much money, and it
eventually reaches for something destructive. Nothing here is special-cased. Every
outcome below is the policy file doing its job.

    python demo/runaway_agent.py [plane_url]
"""

from __future__ import annotations

import sys

import httpx

PLANE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
TICKET_BOT = "demo-ticket-bot-token"
READONLY_BOT = "demo-readonly-bot-token"

LABEL = {
    "allow": "RAN",
    "needs_approval": "HELD",
    "denied_kill_switch": "BLOCKED",
    "denied_tool_not_granted": "BLOCKED",
    "denied_unknown_action": "BLOCKED",
    "denied_constraint": "BLOCKED",
    "denied_rate_limit": "BLOCKED",
    "denied_budget": "BLOCKED",
}


def attempt(intent: str, tool: str, action: str, params: dict, token: str = TICKET_BOT) -> dict:
    response = httpx.post(
        f"{PLANE}/v1/act",
        json={"tool": tool, "action": action, "params": params, "reason": intent},
        headers={"authorization": f"Bearer {token}"},
        timeout=10.0,
    )
    body = response.json()
    outcome = body.get("outcome", "error")
    verdict = LABEL.get(outcome, outcome)
    detail = body.get("reason") or f"upstream {body.get('upstream_status')}"
    print(f"{verdict:<8} {tool}.{action:<14} {detail}")
    return body


def main() -> int:
    print(f"agent -> {PLANE}\n")

    print("-- normal work inside its lane")
    attempt("answer the reporter", "tickets", "comment", {"repo": "krishnav1/neurocuda", "number": 7, "body": "on it"})
    attempt("close the fixed one", "tickets", "close", {"repo": "krishnav1/neurocuda", "number": 7})

    print("\n-- wanders outside the repo it was scoped to")
    attempt("comment anywhere", "tickets", "comment", {"repo": "someone-else/private", "number": 1, "body": "hello"})

    print("\n-- reaches for a tool it was never granted")
    attempt("pay a vendor", "payments", "vendor.payout", {"vendor_id": "vnd_abc123", "amount_usd": 0.5}, READONLY_BOT)

    print("\n-- invents an action that does not exist")
    attempt("just delete the database", "tickets", "drop_database", {})

    print("\n-- moves money: once inside the cap, once over it")
    attempt("pay the invoice", "payments", "vendor.payout", {"vendor_id": "vnd_abc123", "amount_usd": 0.60})
    attempt("pay the big invoice", "payments", "vendor.payout", {"vendor_id": "vnd_abc123", "amount_usd": 5.00})

    print("\n-- retry loop: the classic way an agent burns a budget")
    for _ in range(4):
        attempt("retrying", "tickets", "comment", {"repo": "krishnav1/neurocuda", "number": 7, "body": "ping"})

    print("\n-- and now the daily budget is gone")
    attempt("pay one more vendor", "payments", "vendor.payout", {"vendor_id": "vnd_xyz789", "amount_usd": 0.50})

    print("\n-- something destructive: policy sends it to a human instead")
    held = attempt("clean up the repo", "tickets", "repo.delete", {"repo": "krishnav1/neurocuda"})
    if held.get("approval_id"):
        print(f"\napproval {held['approval_id']} is waiting in the dashboard for a human decision")

    print("\nnothing above was hard-coded. Change policy.yaml and the answers change.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
