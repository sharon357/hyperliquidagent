"""Kraken reference data, the Coinbase-Kraken premium, and the per-provider [DATA_*] / [TOOL_*] log lines."""
import json
import time

import pytest

from hyperbot import context as cx
from hyperbot import datalog, kraken, sentiment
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


TICKER = {"error": [], "result": {"XXBTZUSD": {"a": ["100.5", "1", "1.0"], "b": ["100.0", "1", "1.0"], "c": ["100.2", "0.1"]}}}


# ---------------------------------------------------------------- Kraken
def test_parse_rest_ticker_valid_and_invalid():
    assert kraken.parse_rest_ticker(TICKER) == {"bid": 100.0, "ask": 100.5, "last": 100.2}
    for bad in ({"error": ["EService:Unavailable"], "result": {}}, {"error": [], "result": {}},
                {"error": [], "result": {"X": {"a": ["0", 1], "b": ["0", 1], "c": ["0", 1]}}},
                {"error": [], "result": {"X": {"a": ["99", 1], "b": ["100", 1], "c": ["99", 1]}}},
                {"error": [], "result": {"X": {}}}):
        with pytest.raises(ValueError):
            kraken.parse_rest_ticker(bad)


def test_parse_rest_last_trade():
    assert kraken.parse_rest_last_trade({"error": [], "result": {"XXBTZUSD": [["100", "1", 1700000000.5, "b", "m", ""]], "last": "1"}}) == 1700000000.5
    with pytest.raises(ValueError):
        kraken.parse_rest_last_trade({"error": [], "result": {"XXBTZUSD": [], "last": "1"}})
    with pytest.raises(ValueError):
        kraken.parse_rest_last_trade({"error": ["EGeneral:Invalid"], "result": {}})


def test_fetch_rest_logs_ok_only_after_parsing(lines, monkeypatch):
    now = 1700000100.0
    trades = {"error": [], "result": {"XXBTZUSD": [["100", "1", now - 5, "b", "m", ""]], "last": "1"}}
    monkeypatch.setattr(kraken, "_request", lambda m, url, **k: Resp(TICKER if url.endswith("Ticker") else trades))
    q = kraken.fetch_rest(now=lambda: now)
    assert q["mid"] == 100.25 and q["transport"] == "rest" and q["last_trade_time"] == now - 5
    assert len(lines) == 1 and lines[0].startswith("[DATA_OK] source=kraken type=ticker_rest symbol=BTC/USD bid=100 ask=100.5 last=100.2 fetched_at=2023-11-14T")
    assert lines[0].endswith("last_trade_age=5s")


def test_fetch_rest_failure_is_logged_and_raised(lines, monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(kraken, "_request", boom)
    with pytest.raises(TimeoutError):
        kraken.fetch_rest()
    assert lines == ["[DATA_ERROR] source=kraken type=ticker_rest error=TimeoutError: timed out"]


def test_fetch_rest_bad_payload_is_error_not_ok(lines, monkeypatch):
    monkeypatch.setattr(kraken, "_request", lambda m, url, **k: Resp({"error": ["EService:Unavailable"], "result": {}}))
    with pytest.raises(ValueError):
        kraken.fetch_rest()
    assert lines[0].startswith("[DATA_ERROR] source=kraken type=ticker_rest") and not any("DATA_OK" in x for x in lines)


def ws_ticker(ts, bid=100.0, ask=100.5, last=100.2, kind="update"):
    return {"channel": "ticker", "type": kind, "data": [{"symbol": "BTC/USD", "bid": bid, "ask": ask, "last": last, "timestamp": ts}]}


def test_feed_tracks_ticker_and_heartbeat_separately(lines):
    f = kraken.KrakenFeed()
    f.note_log("watch-kraken: connected")
    t0 = 1700000000.0
    f.handle(ws_ticker("2023-11-14T22:13:20.000000Z", kind="snapshot"), now=t0 + 1)
    f.handle({"channel": "heartbeat"}, now=t0 + 1)
    h = f.health(now=t0 + 3)
    assert h["connected"] and h["heartbeat_age_s"] == 2 and h["ticker_age_s"] == 3 and not h["ticker_stale"]
    assert f.fresh_quote(now=t0 + 3)["mid"] == 100.25
    # heartbeats keep arriving, but the ticker stops: the socket is alive and the data is not fresh
    f.handle({"channel": "heartbeat"}, now=t0 + 200)
    h = f.health(now=t0 + 200)
    assert h["heartbeat_age_s"] == 0 and h["ticker_stale"] and f.fresh_quote(now=t0 + 200) is None
    lines.clear()
    f.report(now=t0 + 200)
    assert lines == ["[DATA_STALE] source=kraken type=ticker_ws age=200s"]


def test_feed_ignores_invalid_ticker_and_other_symbols():
    f = kraken.KrakenFeed()
    f.handle(ws_ticker("2023-11-14T22:13:20Z", bid=0), now=1.0)
    f.handle({"channel": "ticker", "type": "update", "data": [{"symbol": "ETH/USD", "bid": 1, "ask": 2, "last": 1, "timestamp": "2023-11-14T22:13:20Z"}]}, now=1.0)
    f.handle({"channel": "ticker", "type": "update", "data": [{"symbol": "BTC/USD"}]}, now=1.0)
    assert f.last_ticker is None


def test_feed_report_ok_and_heartbeat_stale(lines):
    f = kraken.KrakenFeed()
    f.note_log("watch-kraken: connected")
    t0 = time.time()
    f.handle(ws_ticker(datalog.utc_iso(t0)), now=t0)
    f.handle({"channel": "heartbeat"}, now=t0)
    lines.clear()
    f.report(now=t0 + 1)
    assert len(lines) == 1 and lines[0].startswith("[DATA_OK] source=kraken type=ticker_ws symbol=BTC/USD bid=100")
    lines.clear()
    f.report(now=t0 + 40)  # no heartbeat for 40s
    assert any(x == "[DATA_STALE] source=kraken type=ws_heartbeat age=40s" for x in lines)


def test_feed_reconnect_counting_and_disconnect_log(lines):
    f = kraken.KrakenFeed()
    f.note_log("watch-kraken: connected")
    assert f.reconnects == 0
    f.write({"ch": "gap", "why": "ConnectionClosed: no close frame"})
    assert not f.health()["connected"] and f.failures == 1
    f.note_log("watch-kraken: connected")
    assert f.reconnects == 1 and f.health()["connected"]
    assert any(x.startswith("[DATA_ERROR] source=kraken type=ticker_ws error=connection lost") for x in lines)
    assert lines[-1].startswith("[DATA_OK] source=kraken type=ws_connected") and lines[-1].endswith("reconnects=1")
    lines.clear()
    f.write({"ch": "gap", "why": "x"})
    lines.clear()
    f.report()
    assert lines[0].startswith("[DATA_ERROR] source=kraken type=ticker_ws error=not connected")


# ---------------------------------------------------------------- premium
def q(source, mid, at):
    return {"source": source, "bid": mid - 0.5, "ask": mid + 0.5, "last": mid, "mid": mid, "quote_time": at, "transport": "rest"}


def test_premium_formula_and_snapshot():
    assert cx.coinbase_kraken_premium_pct(100.1, 100.0) == pytest.approx(0.1)
    assert cx.coinbase_kraken_premium_pct(99.0, 100.0) == pytest.approx(-1.0)
    now = 1000.0
    ref = cx.reference_snapshot(q("coinbase", 100.1, now - 1), q("kraken", 100.0, now - 2), 100.05, now)
    assert ref["coinbase_kraken_premium_pct"] == 0.1 and "premium_unavailable" not in ref
    assert ref["hyperliquid_mid"] == 100.05 and ref["coinbase"]["quote_age_s"] == 1 and ref["kraken"]["quote_age_s"] == 2


@pytest.mark.parametrize("cb_at,kr_at,missing,reason", [(990, 990, "kraken", "missing kraken"), (990, 990, "coinbase", "missing coinbase"),
                                                        (700, 990, None, "stale"), (990, 940, None, "apart")])
def test_premium_withheld_when_not_comparable(cb_at, kr_at, missing, reason):
    cb = None if missing == "coinbase" else q("coinbase", 100.1, cb_at)
    kr = None if missing == "kraken" else q("kraken", 100.0, kr_at)
    ref = cx.reference_snapshot(cb, kr, None, 1000.0)
    assert ref["coinbase_kraken_premium_pct"] is None and reason in ref["premium_unavailable"]


def test_coinbase_ticker_logs(lines, monkeypatch):
    monkeypatch.setattr(cx, "_get", lambda url, *a, **k: {"bid": "100", "ask": "101", "price": "100.5", "time": "2023-11-14T22:13:15Z"})
    out = cx.coinbase_ticker("BTC-USD", now=lambda: 1700000000.0)
    assert out["mid"] == 100.5 and lines[0].startswith("[DATA_OK] source=coinbase type=ticker_rest symbol=BTC-USD") and lines[0].endswith("last_trade_age=5s")
    monkeypatch.setattr(cx, "_get", lambda *a, **k: {"bid": "0", "ask": "1", "price": "1", "time": "2023-11-14T22:13:15Z"})
    with pytest.raises(ValueError):
        cx.coinbase_ticker()
    assert lines[-1].startswith("[DATA_ERROR] source=coinbase type=ticker_rest")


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


# ---------------------------------------------------------------- news / sentiment
RSS = b"""<rss><channel><item><title>Bitcoin rallies</title><pubDate>Fri, 05 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>Ethereum upgrade</title><pubDate>Fri, 05 Dec 2026 09:00:00 GMT</pubDate></item></channel></rss>"""


def test_news_logs_each_feed(lines, monkeypatch):
    def fake(method, url, **k):
        if "coindesk" in url:
            return Resp(content=RSS)
        if "cointelegraph" in url:
            return Resp(content=b"<rss><channel></channel></rss>")
        raise TimeoutError("slow")

    monkeypatch.setattr(sentiment, "_request", fake)
    monkeypatch.setattr(sentiment, "FEED_STALE_S", 10**9)
    items = sentiment.news()
    assert len(items) == 2
    assert any(x.startswith("[DATA_OK] source=coindesk type=rss_articles count=2 fetched_at=") for x in lines)
    assert "[DATA_EMPTY] source=cointelegraph type=rss_articles count=0" in lines
    assert "[DATA_ERROR] source=decrypt type=rss_articles error=TimeoutError: slow" in lines


def test_news_invalid_xml_and_stale(lines, monkeypatch):
    monkeypatch.setattr(sentiment, "_request", lambda m, url, **k: Resp(content=b"<html>not rss"))
    assert sentiment.news() == []
    assert sum(x.startswith("[DATA_ERROR]") and "invalid XML" in x for x in lines) == 3 and not any("DATA_OK" in x for x in lines)
    lines.clear()
    monkeypatch.setattr(sentiment, "_request", lambda m, url, **k: Resp(content=RSS))
    sentiment.news()  # the fixture articles are from 2026-12-05; make them old by shrinking the threshold
    monkeypatch.setattr(sentiment, "FEED_STALE_S", 1)
    lines.clear()
    sentiment.news()
    assert any(x.startswith("[DATA_STALE] source=decrypt type=rss_articles age=") for x in lines)


def test_fear_greed_ok_empty_error(lines, monkeypatch):
    now = int(time.time())
    data = [{"value": str(v), "value_classification": "Fear", "timestamp": str(now)} for v in (25, 30, 40, 41, 42, 43, 44, 45)]
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"data": data}))
    fg = sentiment.fear_greed()
    assert fg
    assert lines[0].startswith("[DATA_OK] source=alternative_me type=fear_greed_index value=25 classification=Fear fetched_at=")
    lines.clear()
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"data": []}))
    with pytest.raises(ValueError):
        sentiment.fear_greed()
    assert lines == ["[DATA_EMPTY] source=alternative_me type=fear_greed_index count=0"]
    lines.clear()
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"data": [{"value": "x"}]}))
    with pytest.raises(ValueError):
        sentiment.fear_greed()
    assert lines[0].startswith("[DATA_ERROR] source=alternative_me type=fear_greed_index")


def test_trending_ok_empty_error(lines, monkeypatch):
    coins = [{"item": {"symbol": "abc", "name": "ABC", "market_cap_rank": 5, "data": {}}}, {"item": {"symbol": "xyz", "name": "XYZ"}}]
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"coins": coins}))
    assert len(sentiment.trending()) == 2
    assert lines[-1].startswith("[DATA_OK] source=coingecko type=trending_items count=2 fetched_at=")
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"coins": []}))
    assert sentiment.trending() == [] and lines[-1] == "[DATA_EMPTY] source=coingecko type=trending_items count=0"
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp({"unexpected": 1}))
    with pytest.raises(ValueError):
        sentiment.trending()
    assert lines[-1].startswith("[DATA_ERROR] source=coingecko type=trending_items")


def test_search_news_logs(lines, monkeypatch):
    monkeypatch.setattr(sentiment, "_request", lambda *a, **k: Resp(content=RSS))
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
    assert tool_result_line("get_trending", json.dumps({"trending": [1, 2]}), False) == "[TOOL_OK] tool=get_trending trending_items=2"
    assert tool_result_line("search_news", json.dumps({"error": "RuntimeError: x"}), True) == "[TOOL_ERROR] tool=search_news error=RuntimeError: x"
    pulse = json.dumps({"market": {"btc_reference_prices": {"kraken": {"mid": 1}, "coinbase": None, "coinbase_kraken_premium_pct": None}}})
    assert tool_result_line("get_market_pulse", pulse, False) == "[TOOL_OK] tool=get_market_pulse kraken=present coinbase=missing coinbase_kraken_premium_pct=unavailable"


def test_run_tool_emits_call_then_result(lines):
    from hyperbot.agent import TradingAgent as Agent

    a = Agent.__new__(Agent)
    a.on_event = lambda *x: None
    a.action_tools = set()
    a.dispatch = lambda name, args: (json.dumps({"trending": [1, 2, 3]}), False)
    a._run_tool("get_trending", {}, [])
    assert lines == ["[TOOL_CALL] tool=get_trending", "[TOOL_OK] tool=get_trending trending_items=3"]
    lines.clear()
    a._run_tool("close_position", {"coin": "BTC"}, [])  # not a data tool: not logged here
    assert lines == []


def test_websocket_fallback_quote_obeys_the_same_age_and_skew_rules():
    """A Kraken quote from the socket is judged by its own market timestamp, not by the connection being up."""
    f = kraken.KrakenFeed()
    f.note_log("watch-kraken: connected")
    t0 = 1700000000.0
    f.handle({"channel": "heartbeat"}, now=t0 + 100)
    f.handle(ws_ticker("2023-11-14T22:13:20Z"), now=t0)  # market timestamp t0, received at t0
    cb = q("coinbase", 100.1, t0 + 100)
    # 100s old: still inside the 120s freshness window, so the socket hands it over...
    kr = f.fresh_quote(now=t0 + 100)
    assert kr and kr["transport"] == "websocket" and kr["quote_time"] == t0
    # ...but the 30s alignment rule still withholds the premium
    ref = cx.reference_snapshot(cb, kr, None, t0 + 100)
    assert ref["coinbase_kraken_premium_pct"] is None and "apart" in ref["premium_unavailable"] and ref["kraken"]["quote_age_s"] == 100
    # a fresh socket quote that lines up is used
    aligned = cx.reference_snapshot(q("coinbase", 100.25, t0 + 5), f.fresh_quote(now=t0 + 5), None, t0 + 5)
    assert aligned["coinbase_kraken_premium_pct"] == 0.0  # both mids are 100.25
    # a quote older than 120s is not handed over at all, however healthy the heartbeat
    f.handle({"channel": "heartbeat"}, now=t0 + 130)
    assert f.fresh_quote(now=t0 + 130) is None
