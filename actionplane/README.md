# ActionPlane

**No AI agent acts on a real system unless the action is identified, budgeted, logged, and killable.**

An agent asks the plane for permission and gets execution in the same call. The plane checks who is asking, whether the action is declared, whether the arguments are inside policy, whether the rate and money limits still allow it, and whether a human has to sign off. Then — and only then — it calls the tool, using a credential the agent never sees.

```
agent ──POST /v1/act──▶  identity → allow-list → argument guards → rate → budget → approval
                          │                                                          │
                          ├── denied ──▶ 402 / 403 / 423 / 429 + audit record         │
                          └── allowed ─▶ tool call with the plane's credential ◀──────┘
                                          │
                                          └── hash-chained audit record
```

Gartner expects **over 40% of agentic AI projects to be cancelled by the end of 2027** — cost overruns, unclear value, weak risk controls. Not because models are too weak. Observability tools tell you what an agent *did*. This decides what it is *allowed to do*.

---

## Quickstart

```bash
pip install -e .

export ACTIONPLANE_ADMIN_TOKEN=operator-token
export ACTIONPLANE_TOKEN_TICKET_BOT=ticket-bot-token
export GITHUB_TOKEN=ghp_...                    # the plane holds this, not the agent

actionplane check --policy policy.example.yaml  # what does this policy actually permit?
actionplane serve --policy policy.example.yaml  # http://127.0.0.1:8080
```

The agent's whole integration is one call:

```bash
curl -X POST http://127.0.0.1:8080/v1/act \
  -H "authorization: Bearer ticket-bot-token" \
  -d '{"tool":"github","action":"issues.comment",
       "params":{"repo":"krishnav1/neurocuda","number":7,"body":"on it"}}'
```

### See it contain a misbehaving agent

```bash
./demo/serve.sh                      # fake upstream tool + the plane
python3 demo/runaway_agent.py        # an agent that wanders, loops, and overspends
```

```
RAN      tickets.comment        upstream 201
BLOCKED  tickets.comment        repo='someone-else/private' is not in the allowed list ['krishnav1/neurocuda']
BLOCKED  payments.vendor.payout agent 'readonly-bot' is not granted the tool 'payments'
BLOCKED  tickets.drop_database  tickets.drop_database is not a declared action
BLOCKED  payments.vendor.payout amount_usd=5.0 exceeds the maximum of 0.75
BLOCKED  tickets.comment        tickets.comment is capped at 4 per hour and 4 have already run
BLOCKED  payments.vendor.payout this action costs $0.5000; agent 'ticket-bot' has spent $0.7000 of its $1.00 daily budget
HELD     tickets.repo.delete    requires a human decision before it runs
```

Open `http://127.0.0.1:8080` for the operator dashboard: spend against budget per agent, every blocked attempt with its reason, pending approvals, and the kill switch.

---

## Policy is the product

One file decides everything. It carries no secrets, so it can live in git next to the code it governs and be reviewed like code.

```yaml
agents:
  - id: ticket-bot
    token_env: ACTIONPLANE_TOKEN_TICKET_BOT   # tokens come from the environment, never the file
    owner: krishna@example.com                # a human is accountable for this agent
    daily_budget_usd: 2.00
    tools: [github, payments]

tools:
  payments:
    adapter: http
    base_url: https://payments.internal.example.com
    auth_header: "Bearer ${PAYMENTS_TOKEN}"
    actions:
      vendor.payout:
        method: POST
        path: /v1/payouts
        cost_from_param: amount_usd     # the money moved *is* the spend, so the budget caps real payouts
        max_per_hour: 5
        constraints:
          amount_usd: { max: 1.00 }
          vendor_id: { matches: "^vnd_[a-z0-9]{6}$" }
```

Argument guards: `in`, `not_in`, `max`, `min`, `matches`, `max_len`. A constraint that names a parameter requires it — a missing argument is a denial, not a default.

---

## What it enforces

| Guarantee | How |
|---|---|
| **Identity** | Every action carries an agent id and a named human owner. Unknown token → 401. |
| **Least privilege** | An action must be declared in policy for that tool, and the tool granted to that agent. Anything else → 403. |
| **Argument guards** | Repo allow-lists, payout ceilings, id patterns, length caps. Fails closed. |
| **Rate limits** | Per action, per hour — the retry loop stops itself → 429. |
| **Budget** | Dollars per agent per day, reserved at decision time. Money-moving actions price themselves → 402. |
| **Human approval** | Destructive actions return `202` and wait. Nothing runs until a person decides. |
| **Kill switch** | Global or per agent, one call → 423 on everything. |
| **Tamper-evident audit** | Append-only JSONL, each record hashed with the previous. `actionplane verify` reports the exact record where the chain breaks. |
| **Credential isolation** | Agents present their own token. Tool credentials stay in the plane's environment. |
| **Restart safety** | Spend and kill state replay from the ledger, so a restart is not a fresh budget. |
| **No double execution** | `idempotency_key` replays the recorded result instead of paying twice. |

Payloads are not logged verbatim. Each record keeps the parameters policy actually judged, the list of parameter names, and a SHA-256 of the whole argument set.

---

## API

| Endpoint | Who | Purpose |
|---|---|---|
| `POST /v1/act` | agent | Ask, and execute if allowed |
| `GET /v1/status` | operator | Spend vs budget, kill state, record count |
| `GET /v1/audit`, `GET /v1/audit/verify` | operator | Read the log, check the chain |
| `GET /v1/approvals`, `POST /v1/approvals/{id}` | operator | See and decide what is held |
| `POST /v1/kill`, `POST /v1/resume` | operator | Stop everything, or one agent |
| `GET /` | operator | Dashboard |

CLI: `actionplane serve` (add `--dry-run` to decide and log without touching the tool), `actionplane check`, `actionplane verify`.

---

## Tested

```
$ python3 -m pytest -q
40 passed
```

Covered: every deny path, budget arithmetic at the boundary, rate windows, approval approve/deny, idempotent replay, kill switch (global and per agent), operator-only endpoints, chain verification against edited and deleted records, a real forwarded HTTP call with header and body asserted, and budget plus kill state surviving a process restart.

---

## Not built yet

Being explicit, because this is an early plane and the gaps matter:

- **Single process.** Counters are in-memory and rebuilt from the ledger at startup. Multiple replicas would need a shared store (Postgres or Redis) before the budget is authoritative across them.
- **Pending approvals are in memory.** A restart drops them; the agent must ask again. The decision to hold is durable in the ledger, but the held arguments are not.
- **No MCP transport yet.** The decision core is transport-agnostic; MCP `tools/call` is the next adapter after HTTP.
- **No SSO/SCIM/SIEM export.** Operator auth is a single shared token today.
- **Ledger rotation, retention, and cost reconciliation** against real provider invoices are not implemented.
- **`cost_usd` is declared, not metered.** It prices the action from policy, not from a vendor bill.

---

## Where this goes

The same object governs anything that acts. Today it is tickets, repos, and payouts. The layer a factory needs in a few years — a robot policy asking permission before it moves, with a budget, an audit trail, and a hard stop — is the same control plane with a different adapter.

MIT licensed. Intended to move into its own repository; it currently lives here for review convenience.
