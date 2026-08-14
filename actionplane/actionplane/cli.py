"""Command line: serve the plane, check a policy, verify the audit chain."""

from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from .config import PolicyError, load_policy
from .ledger import Ledger


def _serve(args: argparse.Namespace) -> int:
    from .app import create_app

    app = create_app(args.policy, args.ledger, dry_run=args.dry_run)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _check(args: argparse.Namespace) -> int:
    try:
        policy = load_policy(args.policy)
    except PolicyError as exc:
        print(f"policy invalid: {exc}", file=sys.stderr)
        return 1
    for agent in policy.agents.values():
        print(f"agent {agent.id}: owner={agent.owner} budget=${agent.daily_budget_usd:.2f} tools={list(agent.tools)}")
    for tool in policy.tools.values():
        for action in tool.actions.values():
            flags = []
            if action.requires_approval:
                flags.append("needs approval")
            if action.max_per_hour is not None:
                flags.append(f"max {action.max_per_hour}/h")
            if action.constraints:
                flags.append(f"constraints on {sorted(action.constraints)}")
            suffix = f"  [{', '.join(flags)}]" if flags else ""
            print(f"  {tool.name}.{action.name} -> {action.method} {action.path}{suffix}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    result = Ledger(args.ledger).verify()
    print(json.dumps(vars(result), indent=2))
    return 0 if result.ok else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="actionplane", description="Control plane for AI agent actions")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the control plane")
    serve.add_argument("--policy", default="policy.yaml")
    serve.add_argument("--ledger", default="audit.jsonl")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--log-level", default="info")
    serve.add_argument("--dry-run", action="store_true", help="decide and log, but never call the real tool")
    serve.set_defaults(func=_serve)

    check = sub.add_parser("check", help="validate a policy file and print what it permits")
    check.add_argument("--policy", default="policy.yaml")
    check.set_defaults(func=_check)

    verify = sub.add_parser("verify", help="check the audit log hash chain")
    verify.add_argument("--ledger", default="audit.jsonl")
    verify.set_defaults(func=_verify)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
