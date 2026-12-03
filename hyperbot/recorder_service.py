"""The order-book recorder as an always-on cloud service (Railway: a separate service with its own volume).

`hyperbot serve` runs this instead of the trading bot when HL_ROLE=recorder. It records with
`recorder.record`, deletes days older than HL_RECORD_KEEP_DAYS, and serves the files over HTTP so they
can be downloaded for research:

    GET /health                              no auth: {"ok": true, ...}
    GET /files                               list of {path, bytes}            (needs the token)
    GET /files/<YYYYMMDD>/<HH>.jsonl.gz      one hourly file                  (needs the token)

The token is HL_RECORDER_TOKEN, sent as `Authorization: Bearer <token>`. Without one the file routes
refuse every request. The service has no exchange key and cannot trade.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

FILE_RE = re.compile(r"^(\d{8})/(\d{2})\.jsonl\.gz$")


def prune(out_dir: Path, keep_days: int, now: datetime | None = None) -> list[str]:
    """Delete day folders older than `keep_days` full days. Returns the names removed."""
    if keep_days <= 0:
        return []
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=keep_days)).strftime("%Y%m%d")
    gone = []
    for d in Path(out_dir).iterdir() if Path(out_dir).is_dir() else []:
        if d.is_dir() and d.name.isdigit() and len(d.name) == 8 and d.name < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            gone.append(d.name)
    return sorted(gone)


def make_handler(out_dir: Path, token: str):
    root = Path(out_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the token-bearing request lines out of the logs
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authed(self) -> bool:
            given = self.headers.get("Authorization", "")
            return bool(token) and hmac.compare_digest(given, f"Bearer {token}")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                files = list(root.rglob("*.jsonl.gz")) if root.is_dir() else []
                newest = max((f.stat().st_mtime for f in files), default=0)
                return self._send(200, json.dumps({"ok": True, "files": len(files), "last_write_s_ago": round(time.time() - newest) if newest else None}).encode())
            if not self._authed():
                return self._send(401, b'{"error": "missing or wrong bearer token"}')
            if path == "/files":
                rows = [{"path": f"{f.parent.name}/{f.name}", "bytes": f.stat().st_size} for f in sorted(root.rglob("*.jsonl.gz"))]
                return self._send(200, json.dumps(rows).encode())
            if path.startswith("/files/"):
                rel = path[len("/files/"):]
                if not FILE_RE.match(rel):  # only day/hour files: no path tricks
                    return self._send(404, b'{"error": "not found"}')
                f = root / rel
                if not f.is_file():
                    return self._send(404, b'{"error": "not found"}')
                return self._send(200, f.read_bytes(), "application/gzip")
            return self._send(404, b'{"error": "not found"}')

    return Handler


def run(log: Callable[[str], None] = print) -> None:
    from .recorder import record

    out = Path(os.getenv("HL_RECORD_DIR", "/data/book"))
    keep = int(float(os.getenv("HL_RECORD_KEEP_DAYS", "30") or 30))
    coins = [c.strip() for c in os.getenv("HL_RECORD_COINS", "BTC,ETH,SOL,HYPE,XRP,DOGE,SUI,ZEC").split(",") if c.strip()]
    binance = os.getenv("HL_RECORD_BINANCE", "yes").strip().lower() not in ("0", "no", "false", "off")
    token = os.getenv("HL_RECORDER_TOKEN", "").strip()
    port = int(os.getenv("PORT", "8080"))
    out.mkdir(parents=True, exist_ok=True)
    if not token:
        log("recorder: HL_RECORDER_TOKEN is not set: file downloads are refused")
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(out, token))
    threading.Thread(target=server.serve_forever, daemon=True, name="recorder-http").start()

    def janitor():
        while True:
            gone = prune(out, keep)
            if gone:
                log(f"recorder: deleted {len(gone)} day(s) older than {keep} days: {', '.join(gone)}")
            time.sleep(3600)

    threading.Thread(target=janitor, daemon=True, name="recorder-prune").start()
    log(f"recorder: writing to {out}, keeping {keep} days, files on port {port}")
    record(coins, out, log=log, binance=binance)
