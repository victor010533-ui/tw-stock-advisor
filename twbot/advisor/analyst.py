"""分析師：合併掃盤（技術/籌碼）、財報、歷史回顧與風險，評分並挑出觀察股，給進場區間、停損、目標與持有天數。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .fundamentals import FundamentalReport
from .regime import Regime
from .reviewer import Review

W_TECH, W_FUND, W_HIST = 0.35, 0.25, 0.40
RISK_PENALTY = {"注意股": 8, "成交值偏低": 5, "乖離": 5, "漲停": 5, "除權息": 0}


def tick(price: float) -> float:
    """台股升降單位。"""
    for lim, t in [(10, 0.01), (50, 0.05), (100, 0.1), (500, 0.5), (1000, 1.0)]:
        if price < lim:
            return t
    return 5.0


def round_tick(price: float, mode: str = "near") -> float:
    t = tick(price)
    f = {"near": np.round, "down": np.floor, "up": np.ceil}[mode]
    return float(round(f(price / t) * t, 2))


def hist_score(rv: Review) -> tuple[float, str]:
    vals, notes = [], []
    for res, name in [(rv.knn, "相似情境"), (rv.same_signal, "同訊號")]:
        if res is None or res.n < 12 or "持有20日" not in res.horizon_stats.index:
            continue
        h = res.horizon_stats.loc["持有20日"]
        s = 50 + (h["勝率"] - 0.5) * 60 + h["平均報酬"] * 150
        if res.best_rule:
            s += res.best_rule["平均報酬"] * 100
        vals.append(float(np.clip(s, 0, 100)))
    if not vals:
        return 50.0, "歷史樣本不足，回顧分數以 50 計"
    return float(np.mean(vals)), ""


@dataclass
class Pick:
    stock_id: str
    name: str
    signals: str
    total: float
    tech: float
    fund: float
    hist: float
    close: float
    buy_low: float
    buy_high: float
    stop: float
    target: float | None
    hold_days: int | None
    exit_rule: str
    peak_day: int | None = None
    risk_flags: list[str] = field(default_factory=list)
    fundamental: FundamentalReport | None = None
    review: Review | None = None
    reasons: list[str] = field(default_factory=list)


def evaluate(sid: str, cand: pd.Series, fr: FundamentalReport, rv: Review, flags: list[str]) -> Pick:
    tech = float(cand["技術分數"])
    fund = fr.score if fr else 50.0
    hist, hnote = hist_score(rv)
    penalty = 0
    for f in flags:
        for k, p in RISK_PENALTY.items():
            if k in f:
                penalty += p
    total = W_TECH * tech + W_FUND * fund + W_HIST * hist - penalty

    close = float(cand["收盤"])
    ft = rv.features_today if rv.features_today is not None else pd.Series(dtype=float)
    atr = float(ft.get("_atr", close * 0.03)) if pd.notna(ft.get("_atr", np.nan)) else close * 0.03
    ma10 = ft.get("_ma10", np.nan)
    best = None
    for res in (rv.same_signal, rv.knn):
        if res is not None and res.best_rule and res.n >= 12:
            best = res.best_rule
            break
    stop_pct = float(best["停損"]) if best else 0.07
    take = float(best["停利"]) if best and pd.notna(best.get("停利")) else None
    hold = int(best["最長持有"]) if best else 20
    low_ref = max(float(ma10) if pd.notna(ma10) else close - atr, close - atr)
    buy_low, buy_high = round_tick(min(low_ref, close), "down"), round_tick(close * 1.02, "down")
    stop = round_tick(close * (1 - stop_pct), "down")
    target = round_tick(close * (1 + take), "up") if take else round_tick(close + 2 * (close - stop), "up")
    rule = best["說明"] if best else "預設：停損 7%、目標 2 倍風險、最長 20 日（歷史樣本不足）"

    reasons = [f"訊號：{cand['訊號']}"]
    if fr and fr.good:
        reasons.append("財報：" + "、".join(fr.good[:3]))
    if rv.knn is not None:
        from .similarity import summarize_text
        reasons.append(summarize_text(rv.knn))
    if hnote:
        reasons.append(hnote)
    return Pick(sid, str(cand.get("名稱", "")), str(cand["訊號"]), round(total, 1), tech, fund, round(hist, 1),
                close, buy_low, buy_high, stop, target, hold, rule,
                rv.knn.best_hold_days if rv.knn else None, flags, fr, rv, reasons)


def choose(picks: list[Pick], regime: Regime) -> tuple[list[Pick], list[Pick]]:
    """依大盤狀態挑觀察股；回傳(入選, 其餘依分數排序)。"""
    ranked = sorted(picks, key=lambda p: p.total, reverse=True)
    chosen = [p for p in ranked if p.total >= regime.min_score][:regime.max_picks]
    rest = [p for p in ranked if p not in chosen]
    return chosen, rest
