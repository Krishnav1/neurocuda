#!/usr/bin/env bash
# Start the demo: fake upstream tool + the control plane on http://127.0.0.1:8080
set -euo pipefail

cd "$(dirname "$0")/.."

export ACTIONPLANE_ADMIN_TOKEN="${ACTIONPLANE_ADMIN_TOKEN:-demo-operator-token}"
export ACTIONPLANE_TOKEN_TICKET_BOT="${ACTIONPLANE_TOKEN_TICKET_BOT:-demo-ticket-bot-token}"
export ACTIONPLANE_TOKEN_READONLY_BOT="${ACTIONPLANE_TOKEN_READONLY_BOT:-demo-readonly-bot-token}"
export TICKETS_TOKEN="${TICKETS_TOKEN:-tool-credential-the-agent-never-sees}"
export PAYMENTS_TOKEN="${PAYMENTS_TOKEN:-payments-credential-the-agent-never-sees}"

rm -f demo/demo_audit.jsonl

python3 demo/fake_tool.py 9099 &
TOOL_PID=$!
trap 'kill "$TOOL_PID" 2>/dev/null || true' EXIT

sleep 1
echo "operator token: $ACTIONPLANE_ADMIN_TOKEN"
python3 -m actionplane.cli serve \
  --policy demo/demo_policy.yaml \
  --ledger demo/demo_audit.jsonl \
  --host 127.0.0.1 --port 8080
