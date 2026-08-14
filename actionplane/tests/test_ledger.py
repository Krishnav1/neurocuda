from __future__ import annotations

import json
from pathlib import Path

from actionplane.ledger import GENESIS, Ledger


def test_chain_links_each_record_to_the_previous(tmp_path: Path):
    ledger = Ledger(tmp_path / "audit.jsonl")
    first = ledger.append({"type": "decision", "outcome": "allow"})
    second = ledger.append({"type": "decision", "outcome": "denied_budget"})

    assert first["prev_hash"] == GENESIS
    assert second["prev_hash"] == first["hash"]
    assert ledger.verify().ok


def test_verify_detects_an_edited_record(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    ledger = Ledger(path)
    ledger.append({"type": "decision", "agent": "ticket-bot", "cost_usd": 0.10})
    ledger.append({"type": "decision", "agent": "ticket-bot", "cost_usd": 0.10})

    lines = path.read_text().splitlines()
    tampered = json.loads(lines[0])
    tampered["cost_usd"] = 0.0
    lines[0] = json.dumps(tampered, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")

    result = Ledger(path).verify()
    assert not result.ok
    assert result.broken_at == 1
    assert "hash" in (result.reason or "")


def test_verify_detects_a_deleted_record(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    ledger = Ledger(path)
    for _ in range(3):
        ledger.append({"type": "decision", "outcome": "allow"})

    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")

    result = Ledger(path).verify()
    assert not result.ok
    assert result.broken_at == 3


def test_reopening_continues_the_chain(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    first = Ledger(path)
    first.append({"type": "decision", "outcome": "allow"})

    second = Ledger(path)
    record = second.append({"type": "decision", "outcome": "allow"})

    assert record["seq"] == 2
    assert second.verify().ok
