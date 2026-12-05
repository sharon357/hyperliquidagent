"""The per-source [DATA_*] log lines (Deribit, CoinDesk, Cointelegraph, Decrypt, alternative.me, CoinGecko) and [TOOL_*] lines."""
import json
import time

import pytest

from hyperbot import context as cx
from hyperbot import datalog, sentiment
from hyperbot.agent import tool_result_line


@pytest.fixture
def lines(monkeypatch):
    out = []
    monkeypatch.setattr(datalog, "sink", out.append)
    return out


class Resp:
    def __init__(self, payload=None, content=b""):
        self._p, self.content = payload, content

    def json(self):
        return self._p


# ---------------------------------------------------------------- Deribit
def test_dvol_ok_empty_error_stale(lines, monkeypatch):
    now = 1700000000.0
    rows = [[(now - 3600) * 1000, 50, 51, 49, 50.0], [(now - 30) * 1000, 51, 53, 50, 52.0]]
    monkeypatch.setattr(cx, "_get", lambda *a, **k: {"result": {"data": rows}})
    assert cx.dvol("BTC", now=lambda: now) == (52.0, 2.0)
    assert lines[-1] == "[DATA_OK] source=deribit type=volatility_index value=52 fetched_at=2023-11-14T22:13:20Z age=30s currency=BTC"
    monkeypatch.setattr(cx, "_get", lambda *a, **k: {"result": {"data": []}})
    assert cx.dvol("BTC", now=lambda: now) is None and lines[-1] == "[DATA_EMPTY] source=deribit type=volatility_index count=0"

    def boom(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(cx, "_get", boom)
    assert cx.dvol("BTC", now=lambda: now) is None and lines[-1].startswith("[DATA_ERROR] source=deribit type=volatility_index error=BTC: ConnectionError: down")
    monkeypatch.setattr(cx, "_get", lambda *a, **k: {"result": {"data": [[(now - 7200) * 1000, 1, 1, 1, 50.0]]}})
    assert cx.dvol("BTC", now=lambda: now) is None and lines[-1] == "[DATA_STALE] source=deribit type=volatility_index age=7200s"
    assert sum("DATA_OK" in x for x in lines) == 1  # only the valid read


def test_dvol_malformed_rows_are_errors(lines, monkeypatch):
    now = 1700000000.0
    for rows in ([[now * 1000]], [[now * 1000, 1, 1, 1, "not-a-number"]]):
        lines.clear()
        monkeypatch.setattr(cx, "_get", lambda *a, _rows=rows, **k: {"result": {"data": _rows}})
        assert cx.dvol("BTC", now=lambda: now) is None
        assert len(lines) == 1 and lines[0].startswith(
            "[DATA_ERROR] source=deribit type=volatility_index error=BTC:"
        )
        assert "DATA_OK" not in lines[0]


# ---------------------------------------------------------------- news / sentiment
def rss(*dates, titles=None):
    items = "".join(
        f"<item><title>{(titles or {}).get(i, f'Bitcoin story {i}')}</title>" + (f"<pubDate>{d}</pubDate>" if d else "") + "</item>"
        for i, d in enumerate(dates)
    )
    return f"<rss><channel>{items}</channel></rss>".encode()


def rfc(offset_s):
    from email.utils import format_datetime
    from datetime import datetime, timezone

    return format_datetime(datetime.fromtimestamp(time.time() - offset_s, timezone.utc))


def only_feed(monkeypatch, content, fail=None):
    """Serve `content` for every feed (or raise `fail`), and return the logged lines for one read of news()."""
    def fake(method, url, **k):
        if fail:
            raise fail
        return Resp(content=content)

    monkeypatch.setattr(sentiment, "_request", fake)


@pytest.mark.parametrize("name", ["coindesk", "cointelegraph", "decrypt"])
def test_each_rss_source_logs_ok_with_count_and_newest_age(lines, monkeypatch, name):
    only_feed(monkeypatch, rss(rfc(600), rfc(7200)))
    assert len(sentiment.news()) == 6
    ok = [x for x in lines if f"source={name} " in x]
    assert len(ok) == 1 and ok[0].startswith(f"[DATA_OK] source={name} type=rss_articles count=2 fetched_at=")
    age = int(ok[0].rsplit("newest_age=", 1)[1].rstrip("s"))
    assert 600 <= age <= 662  # publication times are kept to the minute


def test_rss_empty_error_invalid_xml(lines, monkeypatch):
    only_feed(monkeypatch, b"<rss><channel></channel></rss>")
    sentiment.news()
    assert "[DATA_EMPTY] source=coindesk type=rss_articles count=0" in lines and not any("DATA_OK" in x for x in lines)
    lines.clear()
    only_feed(monkeypatch, b"", fail=TimeoutError("slow"))
    sentiment.news()
    assert "[DATA_ERROR] source=decrypt type=rss_articles error=TimeoutError: slow" in lines
    lines.clear()
    only_feed(monkeypatch, b"<html>not rss")
    assert sentiment.news() == []
    assert sum(x.startswith("[DATA_ERROR]") and "invalid XML" in x for x in lines) == 3 and not any("DATA_OK" in x for x in lines)


def test_rss_stale_is_only_stale_never_ok(lines, monkeypatch):
    only_feed(monkeypatch, rss(rfc(5 * 86400), rfc(6 * 86400)))
    sentiment.news()
    assert len(lines) == 3 and all(x.startswith("[DATA_STALE] source=") and "type=rss_articles age=43" in x for x in lines)
    assert not any("DATA_OK" in x for x in lines)


def test_rss_missing_or_malformed_dates_are_not_counted(lines, monkeypatch):
    only_feed(monkeypatch, rss(None, "not a date", None))  # articles, but no usable publication date
    assert len(sentiment.news()) == 9  # still returned to the manager, as before
    assert len(lines) == 3 and all("[DATA_ERROR]" in x and "none with a valid publication date" in x for x in lines)
    assert not any("DATA_OK" in x for x in lines)
    lines.clear()
    only_feed(monkeypatch, rss(rfc(60), None, "garbage"))  # one dated article: counted alone, the rest reported
    sentiment.news()
    assert lines[0].startswith("[DATA_OK] source=coindesk type=rss_articles count=1 ") and lines[0].endswith("undated_skipped=2")


def fng(value="25", label="Fear", ts=None, n=8):
    ts = str(int(time.time())) if ts is None else ts
    row = {"value": value, "value_classification": label}
    if ts != "omit":
        row["timestamp"] = ts
    return {"data": [dict(row) for _ in range(n)]}


def test_fear_greed_ok_logs_value_class_and_age(lines, monkeypatch):
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp(fng(ts=str(int(time.time()) - 3600))))
    assert sentiment.fear_greed()["value"] == 25
    assert len(lines) == 1 and lines[0].startswith("[DATA_OK] source=alternative_me type=fear_greed_index value=25 classification=Fear fetched_at=")
    assert lines[0].endswith("age=3600s") or lines[0].endswith("age=3601s")


def test_fear_greed_stale_is_only_stale_never_ok(lines, monkeypatch):
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp(fng(ts=str(int(time.time()) - 3 * 86400))))
    sentiment.fear_greed()
    assert len(lines) == 1 and lines[0].startswith("[DATA_STALE] source=alternative_me type=fear_greed_index age=259")


@pytest.mark.parametrize("payload", [fng(ts="omit"), fng(ts="soon"), fng(ts="0"), fng(value="x"), fng(value="140"), fng(label=" ")])
def test_fear_greed_invalid_or_incomplete_is_error(lines, monkeypatch, payload):
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp(payload))
    with pytest.raises(ValueError):
        sentiment.fear_greed()
    assert len(lines) == 1 and lines[0].startswith("[DATA_ERROR] source=alternative_me type=fear_greed_index error=invalid response")


def test_fear_greed_empty_and_request_error(lines, monkeypatch):
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"data": []}))
    with pytest.raises(ValueError):
        sentiment.fear_greed()
    assert lines == ["[DATA_EMPTY] source=alternative_me type=fear_greed_index count=0"]
    lines.clear()

    def boom(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(sentiment, "_request", boom)
    with pytest.raises(ConnectionError):
        sentiment.fear_greed()
    assert lines == ["[DATA_ERROR] source=alternative_me type=fear_greed_index error=ConnectionError: down"]


def test_trending_ok_empty_error(lines, monkeypatch):
    coins = [{"item": {"symbol": "abc", "name": "ABC", "market_cap_rank": 5, "data": {}}}, {"item": {"symbol": "xyz", "name": "XYZ"}}]
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"coins": coins}))
    assert len(sentiment.trending()) == 2
    assert len(lines) == 1 and lines[0].startswith("[DATA_OK] source=coingecko type=trending_items count=2 fetched_at=")
    assert "age" not in lines[0]  # the endpoint gives no publication time, so none is claimed
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"coins": []}))
    assert sentiment.trending() == [] and lines[-1] == "[DATA_EMPTY] source=coingecko type=trending_items count=0"
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"coins": [{"item": {}}]}))
    assert sentiment.trending() == [] and lines[-1] == "[DATA_EMPTY] source=coingecko type=trending_items count=0"
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"unexpected": 1}))
    with pytest.raises(ValueError):
        sentiment.trending()
    assert lines[-1].startswith("[DATA_ERROR] source=coingecko type=trending_items")


def test_trending_request_failure_is_logged(lines, monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("CoinGecko unavailable")

    monkeypatch.setattr(sentiment, "_request", boom)
    with pytest.raises(TimeoutError):
        sentiment.trending()
    assert lines == [
        "[DATA_ERROR] source=coingecko type=trending_items error=TimeoutError: CoinGecko unavailable"
    ]


@pytest.mark.parametrize("entry", [
    {"item": None},
    {"item": "not-an-object"},
    None,
    {"item": {"symbol": "abc", "data": []}},
])
def test_trending_malformed_nested_entries_are_logged(lines, monkeypatch, entry):
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"coins": [entry]}))
    with pytest.raises(ValueError):
        sentiment.trending()
    assert len(lines) == 1 and lines[0].startswith(
        "[DATA_ERROR] source=coingecko type=trending_items error=invalid response:"
    )
    assert "DATA_OK" not in lines[0]


def test_search_news_logs(lines, monkeypatch):
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp(content=rss(rfc(60))))
    assert sentiment.search_news("bitcoin")
    assert lines[-1].startswith("[DATA_OK] source=google_news type=rss_search_articles count=")
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp(content=b"<rss><channel></channel></rss>"))
    assert sentiment.search_news("zzz") == []
    assert lines[-1] == "[DATA_EMPTY] source=google_news type=rss_search_articles count=0"


# ---------------------------------------------------------------- manager tools
def test_tool_result_lines():
    ok = json.dumps({"fear_greed": {"value": 25}, "headlines": [1, 2, 3], "errors": []})
    assert tool_result_line("get_sentiment", ok, False) == "[TOOL_OK] tool=get_sentiment fear_greed=25 headlines=3"
    part = json.dumps({"fear_greed": {"value": 25}, "headlines": [], "errors": ["news: Timeout"]})
    assert tool_result_line("get_sentiment", part, False).startswith("[TOOL_PARTIAL] tool=get_sentiment fear_greed=25 headlines=0")
    no_fg = json.dumps({"headlines": [1], "errors": ["fear_greed: ValueError"]})
    assert tool_result_line("get_sentiment", no_fg, False).startswith("[TOOL_PARTIAL] tool=get_sentiment fear_greed=missing headlines=1")
    empty_heads = json.dumps({"fear_greed": {"value": 25}, "headlines": [], "errors": []})
    assert tool_result_line("get_sentiment", empty_heads, False).startswith("[TOOL_PARTIAL]") and "no headlines" in tool_result_line("get_sentiment", empty_heads, False)
    assert tool_result_line("get_trending", json.dumps({"trending": [1, 2]}), False) == "[TOOL_OK] tool=get_trending trending_items=2"
    assert tool_result_line("get_trending", json.dumps({"trending": []}), False) == "[TOOL_EMPTY] tool=get_trending trending_items=0"
    assert tool_result_line("search_news", json.dumps({"results": [1]}), False) == "[TOOL_OK] tool=search_news results=1"
    assert tool_result_line("search_news", json.dumps({"results": []}), False) == "[TOOL_EMPTY] tool=search_news results=0"
    assert tool_result_line("search_news", json.dumps({"error": "RuntimeError: x"}), True) == "[TOOL_ERROR] tool=search_news error=RuntimeError: x"


def test_run_tool_emits_call_then_result(lines):
    from hyperbot.agent import TradingAgent as Agent

    a = Agent.__new__(Agent)
    a.on_event = lambda *x: None
    a.action_tools = set()
    a.dispatch = lambda name, args: (json.dumps({"trending": [1, 2, 3]}), False)
    a._run_tool("get_trending", {}, [])
    assert lines == ["[TOOL_CALL] tool=get_trending", "[TOOL_OK] tool=get_trending trending_items=3"]
    lines.clear()
    a._run_tool("get_market_pulse", {}, [])  # not a logged tool here
    a._run_tool("close_position", {"coin": "BTC"}, [])
    assert lines == []
