"""One-line, greppable records of what each external data source actually returned.

`[DATA_OK]` means the request succeeded, the body parsed, the expected structure was there and it held
valid data. A connection that opened, or an HTTP 200 with nothing usable in it, is never DATA_OK:
that is `[DATA_EMPTY]` or `[DATA_ERROR]`. `[DATA_STALE]` says the data is older than it should be.
`fetched_at` is when we received the response; publication or market times are separate fields.

No article text, keys or other sensitive values are logged.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Callable


def utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _emit(line: str) -> None:
    print(line, flush=True)


# Replaceable so tests (and a different logger) can capture the lines.
sink: Callable[[str], None] = _emit


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def data_ok(source: str, dtype: str, fetched_at: float | None = None, after: dict | None = None, **fields) -> str:
    parts = [f"{k}={_fmt(v)}" for k, v in fields.items()] + [f"fetched_at={utc_iso(fetched_at)}"]
    parts += [f"{k}={_fmt(v)}" for k, v in (after or {}).items()]
    line = f"[DATA_OK] source={source} type={dtype} " + " ".join(parts)
    sink(line)
    return line


def data_error(source: str, dtype: str, error) -> str:
    text = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    reason = " ".join(text.split())[:160]
    line = f"[DATA_ERROR] source={source} type={dtype} error={reason}"
    sink(line)
    return line


def data_empty(source: str, dtype: str) -> str:
    line = f"[DATA_EMPTY] source={source} type={dtype} count=0"
    sink(line)
    return line


def data_stale(source: str, dtype: str, age_s: float) -> str:
    line = f"[DATA_STALE] source={source} type={dtype} age={int(age_s)}s"
    sink(line)
    return line
