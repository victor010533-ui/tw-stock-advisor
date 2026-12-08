"""回顧員：對觀察股做歷史回顧。

1. 相似情境回測（similarity）：今天的技術＋籌碼＋營收狀態，在這檔股票歷史上最像的 k 個時點，之後怎麼走。
2. 同訊號回測：歷史上出現同樣掃盤訊號的時點。
3. 策略回測：用既有回測引擎（breakout / inst_follow）跑這檔股票的歷史交易，看勝率與持有天數。
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..backtest.engine import run_backtest
from ..backtest.metrics import summarize
from ..data.finmind import FinMindClient
from ..data.loader import load_price, load_stock
from ..strategies import InstitutionalFollow, VolumeBreakout
from . import similarity as sim
from .features import compute_features, rebound_signals, signals_from_features

HISTORY_START = "2012-01-01"


@dataclass
class Review:
    stock_id: str
    knn: sim.SimilarityResult | None
    same_signal: sim.SimilarityResult | None
    strategy_stats: dict
    features_today: pd.Series | None
    df: pd.DataFrame | None
    note: str = ""


_MARKET_CACHE: dict[str, pd.Series] = {}


def market_close(client: FinMindClient, end: str) -> pd.Series:
    if end not in _MARKET_CACHE:
        try:
            df = load_price(client, "TAIEX", HISTORY_START, end, adjusted=False)
            _MARKET_CACHE[end] = df["close"]
        except Exception as e:  # noqa: BLE001
            print(f"  取得加權指數失敗：{e}")
            _MARKET_CACHE[end] = pd.Series(dtype=float)
    return _MARKET_CACHE[end]


def review(client: FinMindClient, sid: str, end: str, today_signals: list[str] | None = None,
           revenue_yoy: pd.Series | None = None, k: int = 40, run_strategies: bool = True,
           kind: str = "trend") -> Review:
    """kind='trend'：順勢觀察股；kind='rebound'：錯殺反彈（同訊號改比對歷史上的超跌日）。"""
    try:
        df = load_stock(client, sid, HISTORY_START, end)
    except Exception as e:  # noqa: BLE001
        if "402" in str(e):
            raise
        return Review(sid, None, None, {}, None, None, note=f"歷史資料取得失敗：{e}")
    if len(df) < 300:
        return Review(sid, None, None, {}, None, df, note="上市櫃時間太短，歷史樣本不足")
    mkt = market_close(client, end)
    f = compute_features(df, market=mkt if len(mkt) else None, revenue_yoy=revenue_yoy)
    asof = f.index[-1]
    grid = (5, 10, 20) if kind == "rebound" else sim.HOLD_GRID
    knn = sim.analyze(df, f, asof, sid, k=k, mode="knn", hold_grid=grid)

    same = None
    sigs = rebound_signals(df, f) if kind == "rebound" else signals_from_features(df, f)
    use = ["超跌"] if kind == "rebound" else [s for s in (today_signals or []) if s in sigs.columns]
    if kind == "rebound":
        run_strategies = False
    if use:
        mask = sigs[use].any(axis=1)
        same = sim.analyze(df, f, asof, sid, k=60, mode="signal", signal_mask=mask, hold_grid=grid)

    strat = {}
    if run_strategies:
        start_bt = (pd.Timestamp(HISTORY_START) + pd.DateOffset(months=4)).strftime("%Y-%m-%d")
        for name, s in [("量能突破", VolumeBreakout(min_avg_value=0)), ("法人連買", InstitutionalFollow(min_avg_value=0))]:
            try:
                res = run_backtest({sid: df}, s, start_bt, end, max_positions=1)
                if len(res.trades):
                    st = summarize(res.equity["equity"], res.trades, 1_000_000)
                    strat[name] = {k2: st[k2] for k2 in ("交易次數", "勝率", "平均每筆報酬", "平均持有天數", "獲利因子")}
            except Exception as e:  # noqa: BLE001
                strat[name] = {"錯誤": str(e)[:80]}
    return Review(sid, knn, same, strat, f.iloc[-1], df)
