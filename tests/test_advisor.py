import numpy as np
import pandas as pd
import pytest

from twbot.advisor import analyst, similarity as sim
from twbot.advisor.features import compute_features, signals_from_features
from twbot.advisor.regime import judge
from twbot.advisor.reviewer import Review
from twbot.advisor.fundamentals import FundamentalReport, revenue_table
from twbot.advisor.scanner import breadth, scan
from twbot.market.exchange import parse_tpex_insti, parse_twse_t86, pick_quote_table, roc_to_date
from tests.synthetic import make_stock


def test_features_no_lookahead():
    df = make_stock(1, n=400)
    f1 = compute_features(df)
    f2 = compute_features(df.iloc[:300])
    cols = [c for c in f2.columns]
    pd.testing.assert_frame_equal(f1.iloc[:300][cols], f2[cols])


def test_simulate_rule_stop_take_and_gap():
    path = pd.DataFrame({"open": [0, -0.12, 0], "high": [0.01, -0.1, 0], "low": [-0.01, -0.13, 0], "close": [0, -0.11, 0]})
    r, d, why = sim.simulate_rule(path, sim.ExitRule(0.07, None, 10))
    assert why == "停損" and d == 2
    assert r == pytest.approx(-0.12 - sim.ROUND_TRIP_COST)      # 跳空跌破停損 → 以開盤價出場
    path = pd.DataFrame({"open": [0, 0.02], "high": [0.03, 0.15], "low": [-0.01, 0.01], "close": [0.02, 0.1]})
    r, d, why = sim.simulate_rule(path, sim.ExitRule(0.07, 0.12, 10))
    assert why == "停利" and r == pytest.approx(0.12 - sim.ROUND_TRIP_COST)
    path = pd.DataFrame({"open": [0] * 5, "high": [0.01] * 5, "low": [-0.01] * 5, "close": [0, 0, 0, 0, 0.03]})
    r, d, why = sim.simulate_rule(path, sim.ExitRule(0.07, None, 5))
    assert why == "到期" and d == 5 and r == pytest.approx(0.03 - sim.ROUND_TRIP_COST)


def test_analogs_do_not_overlap_today_and_are_declustered():
    df = make_stock(3, n=1500)
    f = compute_features(df)
    asof = f.index[-1]
    an = sim.find_analogs(f, asof, k=30, cluster_gap=10, min_forward=20)
    assert len(an) == 30
    pos = np.sort(f.index.get_indexer(an.index))
    assert pos.max() <= len(f) - 1 - 20
    assert (np.diff(pos) > 10).all()


def test_similarity_finds_planted_pattern():
    """人工植入：每當出現特定型態（大量長紅），之後 10 日必漲 → 相似情境勝率應明顯偏高。"""
    rng = np.random.default_rng(7)
    n = 2000
    dates = pd.bdate_range("2015-01-01", periods=n)
    ret = rng.normal(0, 0.012, n)
    vol = rng.lognormal(15, 0.2, n)
    events = np.arange(100, n - 40, 60)
    for e in events:
        ret[e] = 0.07
        vol[e] *= 4
        ret[e + 1:e + 11] += 0.01
    close = 100 * np.exp(np.cumsum(ret))
    df = pd.DataFrame({"open": close / np.exp(ret * 0.3), "close": close, "volume": vol}, index=dates)
    df["high"] = df[["open", "close"]].max(axis=1) * 1.003
    df["low"] = df[["open", "close"]].min(axis=1) * 0.997
    f = compute_features(df)
    asof = dates[events[-1]]
    res = sim.analyze(df.loc[:asof], f.loc[:asof], asof, "X", k=15)
    assert res.n >= 12
    assert res.horizon_stats.loc["持有10日", "勝率"] >= 0.75
    assert res.best_rule is not None and res.best_rule["平均報酬"] > 0.03


def test_signals_and_scan_on_synthetic_panel():
    stocks = {str(1101 + i): make_stock(i, n=120, start="2026-06-01") for i in range(40)}
    panel = {c: pd.DataFrame({s: d[c] for s, d in stocks.items()}) for c in
             ["open", "high", "low", "close", "volume", "value", "foreign_net", "trust_net", "dealer_net"]}
    panel["_meta"] = pd.DataFrame({"name": {s: f"股{s}" for s in stocks}, "market": {s: "上市" for s in stocks}})
    out = scan(panel, min_avg_value=0, top_n=10)
    assert len(out) <= 10
    if len(out):
        assert out["技術分數"].is_monotonic_decreasing
    b = breadth(panel)
    assert 0 <= b <= 1
    s = signals_from_features(stocks["1101"], compute_features(stocks["1101"]))
    assert s.dtypes.eq(bool).all()


def test_regime():
    up = pd.Series(np.linspace(100, 200, 120), index=pd.bdate_range("2026-01-01", periods=120))
    assert judge(up, 0.6).label == "多頭"
    assert judge(up[::-1].set_axis(up.index), 0.2).label == "空頭"
    assert judge(up.iloc[:30]).label == "盤整"


def test_exchange_parsers():
    js = {"stat": "OK", "tables": [
        {"fields": ["指數", "收盤指數"], "data": [["發行量加權股價指數", "38,886.28"]]},
        {"fields": ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價", "最低價", "收盤價"],
         "data": [["2330", "台積電 ", "1,000", "5", "1,000,000", "1,000.00", "1,010.00", "990.00", "1,005.00"],
                  ["9999", "停牌", "0", "0", "0", "--", "--", "--", "--"]]}]}
    q = pick_quote_table(js)
    assert q.loc[0, "stock_id"] == "2330" and q.loc[0, "close"] == 1005.0 and q.loc[0, "volume"] == 1000
    assert np.isnan(q.loc[1, "close"])
    fields = ["證券代號", "證券名稱", "外陸資買進股數(不含外資自營商)", "外陸資賣出股數(不含外資自營商)", "外陸資買賣超股數(不含外資自營商)",
              "外資自營商買進股數", "外資自營商賣出股數", "外資自營商買賣超股數", "投信買進股數", "投信賣出股數", "投信買賣超股數",
              "自營商買賣超股數", "自營商買進股數(自行買賣)", "自營商賣出股數(自行買賣)", "自營商買賣超股數(自行買賣)",
              "自營商買進股數(避險)", "自營商賣出股數(避險)", "自營商買賣超股數(避險)", "三大法人買賣超股數"]
    row = ["2303", "聯電", "42,047,154", "25,922,921", "16,124,233", "0", "0", "10", "274,000", "7,025,000", "-6,751,000",
           "-101,551", "1,496,000", "1,804,000", "-308,000", "1,372,390", "1,165,941", "206,449", "9,271,682"]
    t = parse_twse_t86(fields, [row]).iloc[0]
    assert t["foreign_net"] == 16124243 and t["trust_net"] == -6751000 and t["dealer_net"] == -101551
    r = ["00411A", "x", "1,585,000", "844,000", "741,000", "0", "0", "0", "1,585,000", "844,000", "741,000", "0", "0", "5",
         "0", "0", "0", "2,754,169", "2,312,413", "441,756", "2,754,169", "2,312,413", "441,756", "1,182,756"]
    t = parse_tpex_insti([], [r]).iloc[0]
    assert t["foreign_net"] == 741000 and t["trust_net"] == 5 and t["dealer_net"] == 441756
    assert roc_to_date("115年12月08日") == pd.Timestamp("2026-12-08")
    assert roc_to_date("1151207") == pd.Timestamp("2026-12-07")
    assert roc_to_date("115/12/10") == pd.Timestamp("2026-12-10")


def test_revenue_table_yoy_and_known_date():
    rows = []
    for y in (2025, 2026):
        for m in range(1, 11):
            rows.append({"date": f"{y}-{m + 1:02d}-01", "revenue": 100 * (1.2 if y == 2026 else 1.0),
                         "revenue_year": y, "revenue_month": m, "create_time": f"{y}-{m + 1:02d}-10"})
    t = revenue_table(pd.DataFrame(rows))
    assert t["yoy"].iloc[-1] == pytest.approx(0.2)
    assert t["known_date"].iloc[-1] == pd.Timestamp("2026-11-10")


def test_analyst_plan_prices():
    df = make_stock(5, n=1500)
    f = compute_features(df)
    knn = sim.analyze(df, f, f.index[-1], "X", k=30)
    rv = Review("X", knn, None, {}, f.iloc[-1], df)
    cand = pd.Series({"技術分數": 60, "收盤": float(df["close"].iloc[-1]), "訊號": "量增突破", "名稱": "測試"})
    p = analyst.evaluate("X", cand, FundamentalReport("X", score=70), rv, ["⚠️ 注意股（交易異常，易被處置）"])
    assert p.stop < p.close <= p.buy_high
    assert p.buy_low <= p.close
    assert p.target > p.close
    assert 0 <= p.total <= 100
    assert analyst.round_tick(123.37) == 123.5 and analyst.round_tick(9.876) == 9.88


class FakeExchange:
    def __init__(self):
        self.calls = 0

    def twse_quotes(self, d):
        self.calls += 1
        if d.weekday() == 2 and d.day <= 7:   # 每月第一個週三當休市
            df = pd.DataFrame(columns=["stock_id"]); df.attrs["holiday"] = True; return df
        df = pd.DataFrame({"stock_id": ["2330", "0050"], "name": ["台積電", "元大台灣50"], "open": 100.0, "high": 101.0,
                           "low": 99.0, "close": 100.0 + d.day, "volume": 1e6, "value": 1e8})
        df.attrs["taiex"] = 20000.0 + d.day
        return df

    def twse_inst(self, d):
        return pd.DataFrame({"stock_id": ["2330"], "foreign_net": [10.0], "trust_net": [1.0], "dealer_net": [0.0]})

    def tpex_quotes(self, d):
        return pd.DataFrame({"stock_id": ["6488"], "name": ["環球晶"], "open": 50.0, "high": 51.0, "low": 49.0,
                             "close": 50.0, "volume": 1e5, "value": 5e6})

    def tpex_inst(self, d):
        return pd.DataFrame(columns=["stock_id", "foreign_net", "trust_net", "dealer_net"])


def test_market_store_update_and_panel(tmp_path):
    from datetime import date
    from twbot.market.store import MarketStore
    st = MarketStore(tmp_path)
    ex = FakeExchange()
    got = st.update(ex, end=date(2026, 12, 4), backfill_days=20)
    assert len(got) >= 20
    n_calls = ex.calls
    st.update(ex, end=date(2026, 12, 4), backfill_days=20)
    assert ex.calls == n_calls            # 已補齊就不再請求
    p = st.panel(10)
    assert p["close"].shape == (10, 3) and p["_meta"].loc["6488", "market"] == "上櫃"
    assert p["foreign_net"]["2330"].iloc[-1] == 10.0
    assert len(st.index_series()) >= 20


def test_finmind_incremental_tail(tmp_path, monkeypatch):
    from twbot.data.finmind import FinMindClient
    c = FinMindClient(tmp_path, token="", sleep_sec=0)
    calls = []

    def fake(ds, sid, start, end):
        calls.append((start, end))
        d = pd.bdate_range(start, end)
        return pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "stock_id": sid, "close": range(len(d))})
    monkeypatch.setattr(c, "_request", fake)
    a = c.fetch("TaiwanStockPrice", "2330", "2026-01-01", "2026-06-30")
    b = c.fetch("TaiwanStockPrice", "2330", "2026-01-01", "2026-07-31")
    assert calls[1][0] > "2026-06-01"          # 第二次只補尾端
    assert b["date"].is_unique and b["date"].max() >= "2026-07-30" and len(b) > len(a)
    c.fetch("TaiwanStockMonthRevenue", "2330", "2025-01-01", "2026-07-31", max_age_days=3)
    c.fetch("TaiwanStockMonthRevenue", "2330", "2025-01-01", "2026-07-31", max_age_days=3)
    assert len(calls) == 3                      # 財報類在有效期內用快取


def test_rebound_signals_detect_crash_and_reversal():
    from twbot.advisor.features import rebound_signals
    d = make_stock(11, n=300)
    k = np.r_[np.ones(len(d) - 9), np.linspace(0.97, 0.78, 8), 0.78]
    for c in ["open", "high", "low", "close"]:
        d[c] = d[c] * k
    prev = d["close"].iloc[-2]
    d.iloc[-1, d.columns.get_loc("open")] = prev * 0.99
    d.iloc[-1, d.columns.get_loc("close")] = prev * 1.04
    d.iloc[-1, d.columns.get_loc("high")] = prev * 1.05
    d.iloc[-1, d.columns.get_loc("low")] = prev * 0.98
    s = rebound_signals(d, compute_features(d))
    assert s["超跌"].iloc[-4:-1].any()
    assert s["止跌紅K"].iloc[-1]
    assert not s["止跌紅K"].iloc[:-20].all()


def _pick(sid, total, kind="trend", close=100.0, signals="量增突破"):
    return analyst.Pick(sid, f"股{sid}", signals, total, 50, 60, 50, close, 99, 101, 93, 110, 20, "x", kind=kind)


def test_watchlist_add_promote_expire():
    from datetime import date, timedelta
    from twbot.advisor import watchlist as w
    from twbot.advisor.regime import Regime, REGIMES
    reg = Regime("空頭", **REGIMES["空頭"], note="")
    wl = w.load(__import__("pathlib").Path("/nonexistent.csv"))
    wl, ev = w.update(wl, date(2026, 12, 1), reg, [], [_pick("1111", 66), _pick("2222", 40)], [], [_pick("3333", 52, "rebound", signals="超跌")])
    assert set(wl["stock_id"]) == {"1111", "3333"}
    assert "盤整門檻" in wl.set_index("stock_id").loc["1111", "missing"]
    wl, ev = w.update(wl, date(2026, 12, 2), reg, [_pick("1111", 75)], [], [], [_pick("3333", 50, "rebound", close=80.0, signals="超跌")])
    assert "1111" not in set(wl["stock_id"]) and any(e["event"] == "升級為觀察股" for e in ev)
    assert "3333" not in set(wl["stock_id"]) and any("停損" in e["event"] for e in ev)   # 跌破停損移出、當天不再加回
    wl, ev = w.update(wl, date(2026, 12, 3), reg, [], [_pick("4444", 65)], [], [])
    assert list(wl["stock_id"]) == ["4444"]
    d = date(2026, 12, 4)
    for i in range(6):     # 不再出現在候選 → 滿 5 天移出
        wl, ev = w.update(wl, d + timedelta(days=i), reg, [], [], [], [])
    assert wl.empty


def test_clean_secret():
    from twbot.data.finmind import _clean_secret
    assert _clean_secret('  "abc.DEF-1"\n', "X") == "abc.DEF-1"
    assert _clean_secret("Secret：abc", "X") == ""


def test_news_dedupe_and_summary():
    from twbot.advisor import news
    items = [
        {"date": "2026-12-08 09:00", "title": "技嘉AI伺服器接單強勁 營收創新高", "source": "鉅亨網", "link": "a", "tone": "利多"},
        {"date": "2026-12-08 10:00", "title": "技嘉AI伺服器接單強勁，營收創新高 - Yahoo股市", "source": "Yahoo股市", "link": "b", "tone": "利多"},
        {"date": "2026-12-07 10:00", "title": "外資賣超技嘉 股價重挫", "source": "FinMind", "link": "c", "tone": "利空"},
    ]
    d = news.dedupe(items)
    assert len(d) == 2 and d[0]["count"] == 2 and set(d[0]["sources"]) == {"鉅亨網", "Yahoo股市"}
    s = news.summarize(d)
    assert s["pos"] == 1 and s["neg"] == 1 and "2 則不重複" in s["text"]
    assert news._clean("a&#10;<b>b</b>") == "a b"
    assert news._short("材料-KY") == "材料"


def test_mis_kill_score():
    from twbot.advisor.analyst import Pick, mis_kill_score
    p = Pick("2376", "技嘉", "超跌、止跌紅K、法人回補", 65, 60, 80, 60, 100, 98, 101, 94, 110, 10, "", None, [],
             kind="rebound", extra={"ret20": -0.2})
    sc, lab, parts = mis_kill_score(p, {"pos": 1, "neg": 0, "neu": 2}, -0.08)
    assert lab == "高" and sc >= 75 and parts["大盤連動"] == 100
    p.fund = 40
    sc2, lab2, _ = mis_kill_score(p, None, -0.08)
    assert sc2 <= 50 and lab2 == "低"


def _bars(rows):
    idx = pd.to_datetime([r[0] for r in rows])
    return pd.DataFrame([r[1:] for r in rows], index=idx, columns=["open", "high", "low", "close"])


def test_replay_entry_stop_target():
    from twbot.advisor import replay
    pick = pd.Series({"date": "2026-12-08", "stock_id": "2376", "name": "技嘉", "kind": "rebound",
                      "buy_high": 100, "stop": 93, "target": 110, "hold_days": 5})
    # 隔天開 102、最低 99 → 100 成交；第三天碰 110 停利
    t = replay.simulate(pick, _bars([("2026-12-08", 100, 101, 98, 100), ("2026-12-09", 102, 103, 99, 101),
                                     ("2026-12-10", 101, 105, 100, 104), ("2026-12-11", 106, 111, 105, 109)]))
    assert t.status == "停利出場" and t.entry == 100 and t.exit == 110 and abs(t.ret - (0.10 - 0.00785)) < 1e-9
    # 進場後跌破停損
    t = replay.simulate(pick, _bars([("2026-12-09", 99, 100, 97, 98), ("2026-12-10", 95, 96, 90, 91)]))
    assert t.status == "停損出場" and t.entry == 99 and t.exit == 93
    # 開盤跳空破停損不進場
    t = replay.simulate(pick, _bars([("2026-12-09", 92, 94, 90, 93)]))
    assert t.status == "不進場"
    # 一直沒回到 100 以下
    t = replay.simulate(pick, _bars([("2026-12-09", 103, 105, 102, 104)]))
    assert t.status == "等待進場" and pd.isna(t.ret)
    t = replay.simulate(pick, _bars([("2026-12-09", 103, 105, 102, 104), ("2026-12-10", 104, 106, 103, 105),
                                     ("2026-12-11", 105, 107, 104, 106)]))
    assert t.status == "沒進場"
    # 持有中
    t = replay.simulate(pick, _bars([("2026-12-09", 100, 102, 99, 101), ("2026-12-10", 101, 104, 100, 103)]))
    assert t.status == "持有中" and t.days == 2 and abs(t.day_ret - (103 / 101 - 1)) < 1e-9
