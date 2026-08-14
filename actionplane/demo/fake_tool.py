"""A stand-in for the internal systems an agent would touch.

Used by the demo so the scenario is a real HTTP call across a real socket, without
needing anybody's production credentials.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

CALLS: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def _read(self) -> dict:
        length = int(self.headers.get("content-length", 0))
        return json.loads(self.rfile.read(length) or b"{}") if length else {}

    def _respond(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self) -> None:
        payload = self._read()
        CALLS.append({"method": self.command, "path": self.path, "body": payload})
        print(f"  [tool] {self.command} {self.path} {payload}", flush=True)
        if self.path.startswith("/v1/payouts"):
            self._respond(201, {"payout_id": f"pay_{len(CALLS):04d}", "status": "sent"})
        else:
            self._respond(201, {"id": len(CALLS), "ok": True})

    do_POST = _handle
    do_PATCH = _handle
    do_DELETE = _handle

    def log_message(self, *args) -> None:
        return


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9099
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"fake tool listening on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
