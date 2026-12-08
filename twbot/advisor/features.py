"""技術/籌碼特徵：掃盤員與相似情境回測共用，只用當日（含）以前的資料。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def consecutive(s: pd.Series) -> pd.Series:
    s = s.fillna(False).astype(bool)
    return s.astype(int).groupby((~s).cumsum()).cumsum()


def compute_features(df: pd.DataFrame, market: pd.Series | None = None,
                     revenue_yoy: pd.Series | None = None) -> pd.DataFrame:
    """回傳與 df 同 index 的特徵表。

    df 需有 open/high/low/close/volume，可選 foreign_net/trust_net/margin_balance。
    market：大盤收盤價（同日期 index），用來算大盤 20 日漲跌。
    revenue_yoy：月營收年增率，index 為「可得知日」（公布日），會向前填補。
    """
    c = df["close"]
    ma5, ma10, ma20, ma60 = (c.rolling(n).mean() for n in (5, 10, 20, 60))
    vol20 = df["volume"].rolling(20).mean().shift(1)
    hi20 = c.rolling(20).max().shift(1)
    lo60, hi60 = df["low"].rolling(60).min(), df["high"].rolling(60).max()
    a = atr(df)
    f = pd.DataFrame(index=df.index)
    f["ret5"] = c.pct_change(5, fill_method=None)
    f["ret20"] = c.pct_change(20, fill_method=None)
    f["bias20"] = c / ma20 - 1
    f["trend"] = ma20 / ma60 - 1
    f["ma20_slope"] = ma20.pct_change(5, fill_method=None)
    f["vol_ratio"] = np.log((df["volume"] / vol20).clip(lower=1e-3))
    f["pos60"] = ((c - lo60) / (hi60 - lo60).replace(0, np.nan)).clip(0, 1)
    f["rsi14"] = rsi(c) / 100
    f["atr_pct"] = a / c
    f["day_ret"] = c.pct_change(fill_method=None)
    if {"foreign_net", "trust_net"} <= set(df.columns):
        smart = df["foreign_net"].fillna(0) + df["trust_net"].fillna(0)
        f["inst5"] = smart.rolling(5).sum() / (df["volume"].rolling(20).mean() * 5)
        f["inst_streak"] = consecutive(smart > 0).clip(upper=10) / 10
        f["trust5"] = df["trust_net"].fillna(0).rolling(5).sum() / (df["volume"].rolling(20).mean() * 5)
    if "margin_balance" in df.columns and df["margin_balance"].notna().any():
        f["margin5"] = df["margin_balance"].pct_change(5, fill_method=None).clip(-1, 1)
    if market is not None and len(market):
        m = market.reindex(df.index).ffill()
        f["mkt20"] = m.pct_change(20, fill_method=None)
        f["mkt_trend"] = m.rolling(20).mean() / m.rolling(60).mean() - 1
    if revenue_yoy is not None and len(revenue_yoy):
        r = revenue_yoy.sort_index()
        r = r[~r.index.duplicated(keep="last")]
        f["rev_yoy"] = r.reindex(df.index.union(r.index)).ffill().reindex(df.index).clip(-1, 3)

    # 輔助欄（不當作相似度特徵）
    f["_ma5"], f["_ma10"], f["_ma20"], f["_ma60"] = ma5, ma10, ma20, ma60
    f["_atr"] = a
    f["_hi20"] = hi20
    f["_vol20"] = vol20
    f["_low10"] = df["low"].rolling(10).min()
    return f.replace([np.inf, -np.inf], np.nan)


# 相似度預設權重（未列出的特徵不使用）
DEFAULT_WEIGHTS = {
    "ret5": 1.0, "ret20": 1.0, "bias20": 1.0, "trend": 1.0, "ma20_slope": 0.7,
    "vol_ratio": 0.8, "pos60": 1.0, "rsi14": 0.7, "atr_pct": 0.5,
    "inst5": 1.0, "inst_streak": 0.6, "trust5": 0.5, "margin5": 0.5,
    "mkt20": 0.8, "mkt_trend": 0.8, "rev_yoy": 0.8,
}


def signals_from_features(df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """掃盤員的訊號（布林），回測與每日掃盤共用。"""
    c = df["close"]
    s = pd.DataFrame(index=df.index)
    s["量增突破"] = (c > f["_hi20"]) & (df["volume"] >= 1.5 * f["_vol20"]) & (c > f["_ma20"]) & (f["day_ret"] < 0.095)
    s["多頭排列"] = (f["_ma5"] > f["_ma10"]) & (f["_ma10"] > f["_ma20"]) & (f["_ma20"] > f["_ma60"]) & (f["ma20_slope"] > 0)
    s["回測月線"] = (f["_ma20"] > f["_ma60"]) & (f["ma20_slope"] > 0) & (f["bias20"].abs() < 0.02) & (f["day_ret"] > 0)
    if "inst_streak" in f:
        s["法人連買"] = (f["inst_streak"] >= 0.3) & (f["inst5"] >= 0.05) & (c > f["_ma20"])
        s["投信認養"] = (f["trust5"] >= 0.03) & (c > f["_ma20"])
    if "rev_yoy" in f:
        s["營收成長"] = f["rev_yoy"] >= 0.2
    return s.fillna(False).astype(bool)


def rebound_signals(df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """錯殺反彈訊號：
    超跌：20 日跌 ≥15% 或 5 日跌 ≥8%，且 RSI14 < 32、月線乖離 < -8%
    止跌：近 3 日內曾超跌，今天收紅 K 且（收盤站上昨日高點，或下影線 ≥ 實體 2 倍）
    法人回補：近 3 日內曾超跌，外資＋投信今天轉為買超（前 3 日合計為賣超）
    """
    c, o, h, l = df["close"], df["open"], df["high"], df["low"]
    s = pd.DataFrame(index=df.index)
    over = ((f["ret20"] <= -0.15) | (f["ret5"] <= -0.08)) & (f["rsi14"] < 0.32) & (f["bias20"] < -0.08)
    recent = over.fillna(False).astype(int).rolling(3, min_periods=1).max().astype(bool)
    body = (c - o).abs()
    lower_shadow = pd.concat([c, o], axis=1).min(axis=1) - l
    red = (c > o) & (f["day_ret"] > 0)
    s["超跌"] = over
    s["止跌紅K"] = recent & red & ((c > h.shift(1)) | (lower_shadow >= 2 * body.clip(lower=c * 0.002)))
    if {"foreign_net", "trust_net"} <= set(df.columns):
        smart = df["foreign_net"].fillna(0) + df["trust_net"].fillna(0)
        s["法人回補"] = recent & (smart > 0) & (smart.shift(1).rolling(3).sum() < 0)
    return s.fillna(False).astype(bool)


REBOUND_POINTS = {"止跌紅K": 35, "法人回補": 25, "超跌": 15}

SIGNAL_POINTS = {"量增突破": 30, "法人連買": 25, "投信認養": 20, "多頭排列": 15, "回測月線": 15, "營收成長": 15}
