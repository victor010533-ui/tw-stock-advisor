"""掃盤員：每天收盤後掃全市場（上市＋上櫃普通股），用技術、籌碼、營收訊號挑出 20~30 檔候選。"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .features import REBOUND_POINTS, SIGNAL_POINTS, compute_features, rebound_signals, signals_from_features

COMMON_STOCK = re.compile(r"^[1-9]\d{3}$")


def scan(panel: dict, revenue: pd.DataFrame | None = None, excluded: set[str] | None = None,
         min_price: float = 10.0, min_avg_value: float = 5e7, top_n: int = 30,
         market_close: pd.Series | None = None) -> pd.DataFrame:
    """回傳候選表（index=stock_id）：名稱、市場、收盤、訊號、技術分數與主要特徵。"""
    excluded = excluded or set()
    meta = panel["_meta"]
    close = panel["close"]
    last_day = close.index[-1]
    rev_map = revenue.set_index("stock_id")["yoy"].to_dict() if revenue is not None and len(revenue) else {}

    rows = []
    for sid in close.columns:
        if not COMMON_STOCK.match(str(sid)) or sid in excluded:
            continue
        c = close[sid].dropna()
        if len(c) < 30 or c.index[-1] != last_day or c.iloc[-1] < min_price:
            continue
        val = panel["value"][sid].dropna()
        if val.iloc[-20:].mean() < min_avg_value:
            continue
        df = pd.DataFrame({k: panel[k][sid] for k in ["open", "high", "low", "close", "volume", "value",
                                                      "foreign_net", "trust_net"]}).dropna(subset=["close"])
        f = compute_features(df, market=market_close)
        sig = signals_from_features(df, f).iloc[-1]
        yoy = rev_map.get(sid, np.nan)
        hits = [k for k, v in sig.items() if v]
        if pd.notna(yoy) and yoy >= 0.2:
            hits.append("營收成長")
        if not hits:
            continue
        last = f.iloc[-1]
        score = sum(SIGNAL_POINTS.get(h, 10) for h in hits)
        # 動能加分：20 日漲幅適中（5%~25%）最好，漲太多扣分
        r20 = last["ret20"]
        if pd.notna(r20):
            score += 10 if 0.05 <= r20 <= 0.25 else (-10 if r20 > 0.4 else 0)
        if pd.notna(last["bias20"]) and last["bias20"] > 0.15:
            score -= 10
        rows.append({
            "stock_id": sid, "名稱": meta["name"].get(sid, ""), "市場": meta["market"].get(sid, ""),
            "收盤": float(c.iloc[-1]), "漲跌%": float(last["day_ret"]), "訊號": "、".join(hits),
            "技術分數": float(min(score, 100)), "20日漲幅": float(r20) if pd.notna(r20) else np.nan,
            "月線乖離": float(last["bias20"]) if pd.notna(last["bias20"]) else np.nan,
            "量比": float(np.exp(last["vol_ratio"])) if pd.notna(last["vol_ratio"]) else np.nan,
            "法人5日買超比": float(last.get("inst5", np.nan)),
            "20日均成交值(億)": float(val.iloc[-20:].mean() / 1e8),
            "營收年增": yoy,
        })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).set_index("stock_id")
    return out.sort_values(["技術分數", "20日均成交值(億)"], ascending=False).head(top_n)


def scan_rebound(panel: dict, revenue: pd.DataFrame | None = None, excluded: set[str] | None = None,
                 min_price: float = 10.0, min_avg_value: float = 5e7, top_n: int = 15,
                 market_close: pd.Series | None = None) -> pd.DataFrame:
    """錯殺反彈掃盤：近 3 日超跌，且最好已出現止跌紅K或法人回補；月營收衰退的直接略過。"""
    excluded = excluded or set()
    meta, close = panel["_meta"], panel["close"]
    last_day = close.index[-1]
    rev_map = revenue.set_index("stock_id")["yoy"].to_dict() if revenue is not None and len(revenue) else {}
    rows = []
    for sid in close.columns:
        if not COMMON_STOCK.match(str(sid)) or sid in excluded:
            continue
        c = close[sid].dropna()
        if len(c) < 30 or c.index[-1] != last_day or c.iloc[-1] < min_price:
            continue
        val = panel["value"][sid].dropna()
        if val.iloc[-20:].mean() < min_avg_value:
            continue
        yoy = rev_map.get(sid, np.nan)
        if pd.notna(yoy) and yoy < 0:
            continue
        df = pd.DataFrame({k: panel[k][sid] for k in ["open", "high", "low", "close", "volume", "value",
                                                      "foreign_net", "trust_net"]}).dropna(subset=["close"])
        f = compute_features(df, market=market_close)
        rs = rebound_signals(df, f)
        if not rs["超跌"].iloc[-3:].any():
            continue
        today = rs.iloc[-1]
        hits = [k for k in ("止跌紅K", "法人回補") if k in today and today[k]]
        status = "已出現止跌訊號" if hits else "超跌、等止跌"
        last = f.iloc[-1]
        score = sum(REBOUND_POINTS[h] for h in hits) + (REBOUND_POINTS["超跌"] if today["超跌"] else 0)
        if pd.notna(yoy):
            score += 25 if yoy >= 0.3 else (15 if yoy >= 0.1 else 5)
        if pd.notna(last["ret20"]) and last["ret20"] <= -0.2:
            score += 10
        rows.append({
            "stock_id": sid, "名稱": meta["name"].get(sid, ""), "市場": meta["market"].get(sid, ""),
            "收盤": float(c.iloc[-1]), "漲跌%": float(last["day_ret"]), "訊號": "、".join(["超跌"] + hits),
            "狀態": status, "技術分數": float(min(score, 100)),
            "20日漲幅": float(last["ret20"]) if pd.notna(last["ret20"]) else np.nan,
            "月線乖離": float(last["bias20"]) if pd.notna(last["bias20"]) else np.nan,
            "RSI": float(last["rsi14"] * 100), "量比": float(np.exp(last["vol_ratio"])) if pd.notna(last["vol_ratio"]) else np.nan,
            "法人5日買超比": float(last.get("inst5", np.nan)),
            "20日均成交值(億)": float(val.iloc[-20:].mean() / 1e8), "營收年增": yoy,
            "近10日低點": float(df["low"].iloc[-10:].min()), "月線": float(last["_ma20"]),
        })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).set_index("stock_id")
    return out.sort_values(["技術分數", "20日均成交值(億)"], ascending=False).head(top_n)


def breadth(panel: dict) -> float | None:
    """站上 20 日均線的普通股比例。"""
    c = panel["close"]
    cols = [s for s in c.columns if COMMON_STOCK.match(str(s))]
    c = c[cols]
    if len(c) < 20:
        return None
    ma = c.rolling(20, min_periods=15).mean()
    last, m = c.iloc[-1], ma.iloc[-1]
    ok = last.notna() & m.notna()
    return float((last[ok] > m[ok]).mean()) if ok.any() else None
