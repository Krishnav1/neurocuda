"""Append-only, hash-chained audit log.

Every decision is written before the action runs and updated once it returns, so a
crash mid-action still leaves evidence. Each record carries the hash of the one
before it: deleting or editing a line breaks verification.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

GENESIS = "0" * 64


def _canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def record_hash(record: dict[str, Any]) -> str:
    body = {key: value for key, value in record.items() if key != "hash"}
    return hashlib.sha256(_canonical(body).encode()).hexdigest()


@dataclass
class VerifyResult:
    ok: bool
    records: int
    broken_at: int | None = None
    reason: str | None = None


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0
        self._prev_hash = GENESIS
        if self.path.exists():
            for record in self.read():
                self._seq = record["seq"]
                self._prev_hash = record["hash"]

    @property
    def seq(self) -> int:
        return self._seq

    def append(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            record = {"seq": self._seq, "prev_hash": self._prev_hash, **entry}
            record["hash"] = record_hash(record)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(_canonical(record) + "\n")
                handle.flush()
            self._prev_hash = record["hash"]
            return record

    def read(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return iter(())

        def generate() -> Iterator[dict[str, Any]]:
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        yield json.loads(line)

        return generate()

    def tail(self, limit: int = 50) -> list[dict[str, Any]]:
        records = list(self.read())
        return records[-limit:]

    def verify(self) -> VerifyResult:
        expected_prev = GENESIS
        expected_seq = 0
        count = 0
        for record in self.read():
            count += 1
            expected_seq += 1
            if record.get("seq") != expected_seq:
                return VerifyResult(False, count, record.get("seq"), "sequence number is out of order")
            if record.get("prev_hash") != expected_prev:
                return VerifyResult(False, count, record["seq"], "prev_hash does not match the previous record")
            if record.get("hash") != record_hash(record):
                return VerifyResult(False, count, record["seq"], "record contents do not match its hash")
            expected_prev = record["hash"]
        return VerifyResult(True, count)
