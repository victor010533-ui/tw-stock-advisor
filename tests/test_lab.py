"""策略實驗室測試：出場規則計算、無未來資料、離線端到端。"""
import numpy as np
import pandas as pd

from tests.synthetic import make_stock
from twbot.lab import sim
from twbot.lab.data import LabData
from twbot.lab.strategies import STRATEGIES, indicators, market_context


def _P(rows):
    """rows: list of (O,H,L,C) 每天相對進場價。"""
    a = np.full((1, sim.H, 4), np.nan, dtype=np.float32)
    for i, r in enumerate(rows):
        a[0, i] = r
    return {"O": a[..., 0], "H": a[..., 1], "L": a[..., 2], "C": a[..., 3],
            "X": np.zeros((1, sim.H), bool)}


def test_take_profit_and_stop_priority():
    P = _P([(0, 0.01, -0.01, 0.0), (0.0, 0.06, -0.01, 0.05), (0.05, 0.05, 0.05, 0.05)])
    ret, held = sim.apply_rule(P, sim.Rule(0.05, 0.05, 3))
    assert abs(ret[0] - (0.05 - sim.COST)) < 1e-6 and held[0] == 2
    # 同一天同時碰停損停利 → 先停損
    P = _P([(0, 0.06, -0.06, 0.0), (0, 0, 0, 0)])
    ret, held = sim.apply_rule(P, sim.Rule(0.05, 0.05, 2))
    assert abs(ret[0] - (-0.05 - sim.COST_DAYTRADE)) < 1e-6 and held[0] == 1


def test_gap_below_stop_exits_at_open():
    P = _P([(0, 0.01, -0.01, 0.0), (-0.09, -0.08, -0.10, -0.09)])
    ret, _ = sim.apply_rule(P, sim.Rule(0.05, None, 5))
    assert abs(ret[0] - (-0.09 - sim.COST)) < 1e-6


def test_expiry_and_incomplete():
    P = _P([(0, 0.01, -0.01, 0.01), (0.01, 0.02, 0.0, 0.02), (0.02, 0.03, 0.01, 0.03)])
    ret, held = sim.apply_rule(P, sim.Rule(0.05, None, 3))
    assert abs(ret[0] - (0.03 - sim.COST)) < 1e-6 and held[0] == 3
    ret, _ = sim.apply_rule(P, sim.Rule(0.05, None, 5))   # 資料不夠 → NaN
    assert np.isnan(ret[0])


def test_ma5_exit_next_open():
    P = _P([(0, 0.01, -0.01, 0.0), (0.02, 0.03, 0.01, 0.02), (0.04, 0.05, 0.03, 0.04)])
    P["X"][0, 1] = True
    ret, held = sim.apply_rule(P, sim.Rule(0.05, None, 5, True))
    assert abs(ret[0] - (0.04 - sim.COST)) < 1e-6 and held[0] == 3


def _stock(seed, n=700):
    df = make_stock(seed, n=n, start="2019-01-01")
    df["raw_close"] = df["close"]
    return df


def test_signals_do_not_look_ahead():
    full = indicators(_stock(1))
    cut = 500
    part = indicators(_stock(1).iloc[:cut])
    closes = pd.DataFrame({"A": full["close"]})
    vals = pd.DataFrame({"A": full["value20"]})
    for key, (_, fn) in STRATEGIES.items():
        a, mode = fn(full, {})
        b, _ = fn(part, {})
        a = a.fillna(False).iloc[:cut]
        b = b.fillna(False)
        assert (a == b).all(), key
    for col in ["ma200", "rsi2", "bb_w_q20", "days_since_h60", "vratio", "tangle"]:
        x, y = full[col].iloc[:cut], part[col]
        assert np.allclose(x.fillna(-9), y.fillna(-9)), col


def test_spread_adjustment(tmp_path):
    lab = LabData(tmp_path)
    df = _stock(2, n=100)[["open", "high", "low", "close", "volume", "value"]].copy()
    # 第 60 天除息 5 元：參考價 = 前收 − 5，spread 相對參考價
    df["spread"] = df["close"].diff().fillna(0)
    i = 60
    drop = 5.0
    df.iloc[i:, :4] -= drop
    df.iloc[i, df.columns.get_loc("spread")] = df["close"].iloc[i] - (df["close"].iloc[i - 1] + 0 - drop)
    for c in ["foreign_net", "trust_net", "dealer_net", "margin_balance"]:
        df[c] = 0.0
    adj = lab.adjust(df)
    r = adj["close"].pct_change()
    raw_r = (df["close"] / df["close"].shift(1) - 1).iloc[20:]
    assert lab.n_events == 1
    assert abs(r.loc[df.index[i]] - (df["close"].iloc[i] / (df["close"].iloc[i - 1] - drop) - 1)) < 1e-9
    assert raw_r.loc[df.index[i]] < -0.03 and abs(r.loc[df.index[i]]) < 0.06


def test_market_context_runs():
    a, b = indicators(_stock(3)), indicators(_stock(4))
    closes = pd.DataFrame({"1111": a["close"], "2222": b["close"], "3333": a["close"] * 1.01})
    vals = pd.DataFrame({"1111": a["value20"], "2222": b["value20"], "3333": a["value20"] / 2})
    ctx = market_context(closes, vals, pd.Series({"1111": "X", "2222": "X", "3333": "X"}))
    assert "X" in ctx["leader_id"] and ctx["leader_ret1"]["X"].notna().sum() > 100


def test_offline_end_to_end(tmp_path):
    from scripts import strategy_lab
    lab_dir = tmp_path / "lab"
    lab = LabData(lab_dir)
    ids = [f"{1100 + i}" for i in range(12)]
    for k, sid in enumerate(ids):
        df = make_stock(10 + k, n=1500, start="2016-01-01")
        df["spread"] = df["close"].diff().fillna(0)
        df = df[["open", "high", "low", "close", "volume", "value", "spread", "foreign_net", "trust_net",
                 "dealer_net", "margin_balance"]]
        df.index.name = "date"
        df.to_csv(lab.path(sid))
    pd.DataFrame({"stock_id": ids, "name": ids, "market": "上市", "avg_value": 1.0}).to_csv(
        lab_dir / "universe.csv", index=False)
    pd.DataFrame({"stock_id": ids, "stock_name": ids, "industry_category": ["A"] * 6 + ["B"] * 6,
                  "type": "twse"}).to_csv(lab_dir / "info.csv", index=False)
    out = tmp_path / "out"
    rc = strategy_lab.main(["--offline", "--lab-dir", str(lab_dir), "--out", str(out), "--oos", "2019-06-01",
                            "--start", "2016-01-01"])
    assert rc == 0
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "總表" in md
    s = pd.read_csv(out / "summary.csv")
    assert len(s) > 5
