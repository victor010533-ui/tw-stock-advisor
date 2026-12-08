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


def hist_score(rv: Review, horizon: int = 20) -> tuple[float, str]:
    key = f"持有{horizon}日"
    vals = []
    for res, name in [(rv.knn, "相似情境"), (rv.same_signal, "同訊號")]:
        if res is None or res.n < 12 or key not in res.horizon_stats.index:
            continue
        h = res.horizon_stats.loc[key]
        s = 50 + (h["勝率"] - 0.5) * 60 + h["平均報酬"] * (150 * 20 / horizon)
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
    kind: str = "trend"
    extra: dict = field(default_factory=dict)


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


def _best_rule(rv: Review):
    for res in (rv.same_signal, rv.knn):
        if res is not None and res.best_rule and res.n >= 12:
            return res.best_rule
    return None


def evaluate_rebound(sid: str, cand: pd.Series, fr: FundamentalReport, rv: Review, flags: list[str]) -> Pick:
    """錯殺反彈：財報權重較高、歷史看 10 日；停損放在近 10 日低點下方，目標先看回到月線。"""
    tech = float(cand["技術分數"])
    fund = fr.score if fr else 50.0
    hist, hnote = hist_score(rv, horizon=10)
    penalty = sum(p for f in flags for k, p in RISK_PENALTY.items() if k in f)
    total = 0.25 * tech + 0.35 * fund + 0.40 * hist - penalty
    if fund < 55:
        total = min(total, 55.0)   # 財報不好就不算「錯殺」
    close = float(cand["收盤"])
    ft = rv.features_today if rv.features_today is not None else pd.Series(dtype=float)
    atr = float(ft.get("_atr")) if pd.notna(ft.get("_atr", np.nan)) else close * 0.03
    low10 = float(cand.get("近10日低點", close * 0.95))
    ma20 = float(cand.get("月線", close * 1.08))
    best = _best_rule(rv)
    stop_pct = float(best["停損"]) if best else 0.07
    take = float(best["停利"]) if best and pd.notna(best.get("停利")) else None
    hold = int(best["最長持有"]) if best else 10
    stop = round_tick(max(low10 * 0.98, close * (1 - stop_pct)), "down")
    if stop >= close:
        stop = round_tick(close * 0.95, "down")
    tgt = ma20 if ma20 > close * 1.03 else close * (1 + (take or 0.08))
    if take:
        tgt = min(tgt, close * (1 + take))
    buy_low = round_tick(max(low10 * 1.01, close - 0.5 * atr), "down")
    buy_high = round_tick(close * 1.015, "down")
    rule = best["說明"] if best else "預設：停損 7%、目標回到月線、最長 10 日（歷史樣本不足）"
    reasons = [f"狀態：{cand.get('狀態', '')}，20 日 {cand.get('20日漲幅', float('nan')):+.0%}、RSI {cand.get('RSI', float('nan')):.0f}"]
    if fr and fr.good:
        reasons.append("財報：" + "、".join(fr.good[:3]))
    if hnote:
        reasons.append(hnote)
    return Pick(sid, str(cand.get("名稱", "")), str(cand["訊號"]), round(total, 1), tech, fund, round(hist, 1),
                close, min(buy_low, close), buy_high, stop, round_tick(tgt, "up"), hold, rule,
                rv.knn.best_hold_days if rv.knn else None, flags, fr, rv, reasons, kind="rebound",
                extra={"ret20": float(cand.get("20日漲幅", np.nan)), "rsi": float(cand.get("RSI", np.nan)),
                       "bias20": float(cand.get("月線乖離", np.nan)), "status": str(cand.get("狀態", ""))})


REBOUND_MIN_SCORE, REBOUND_MAX = 60.0, 3


def mis_kill_score(p: Pick, news_sum: dict | None, market_ret20: float | None) -> tuple[float, str, dict]:
    """錯殺可能性（0~100）：基本面好、跌得深、而且是跟著大盤跌（不是自己出事）、新聞不偏空、開始止跌。
    財報 35% + 跌幅 15% + 大盤連動 15% + 新聞 15% + 止跌訊號 20%。"""
    r20 = p.extra.get("ret20", np.nan)
    crash = float(np.clip(-r20 * 300, 0, 100)) if pd.notna(r20) else 50.0
    if market_ret20 is None or pd.isna(market_ret20):
        mkt = 50.0
    else:
        mkt = 100.0 if market_ret20 <= -0.05 else (70.0 if market_ret20 < 0 else 30.0)
    if news_sum and (news_sum.get("pos", 0) + news_sum.get("neg", 0) + news_sum.get("neu", 0)):
        news_pt = float(np.clip(80 + 10 * (news_sum["pos"] - news_sum["neg"]) - 15 * max(0, news_sum["neg"] - news_sum["pos"]), 0, 100))
    else:
        news_pt = 70.0
    rev = (50.0 if "止跌" in p.signals else 0.0) + (50.0 if "回補" in p.signals else 0.0)
    parts = {"財報": p.fund, "跌幅": crash, "大盤連動": mkt, "新聞": news_pt, "止跌訊號": rev}
    score = 0.35 * p.fund + 0.15 * crash + 0.15 * mkt + 0.15 * news_pt + 0.20 * rev
    if p.fund < 50:  # 財報本身不好，比較像公司自己出問題，不算錯殺
        score = min(score, 50.0)
    label = "高" if score >= 75 else ("中" if score >= 60 else "低")
    return round(float(score), 1), label, parts


def choose_rebound(picks: list[Pick]) -> tuple[list[Pick], list[Pick]]:
    ranked = sorted(picks, key=lambda p: p.total, reverse=True)
    chosen = [p for p in ranked if p.total >= REBOUND_MIN_SCORE and "止跌" in p.signals or
              p.total >= REBOUND_MIN_SCORE and "回補" in p.signals][:REBOUND_MAX]
    return chosen, [p for p in ranked if p not in chosen]


def choose(picks: list[Pick], regime: Regime) -> tuple[list[Pick], list[Pick]]:
    """依大盤狀態挑觀察股；回傳(入選, 其餘依分數排序)。"""
    ranked = sorted(picks, key=lambda p: p.total, reverse=True)
    chosen = [p for p in ranked if p.total >= regime.min_score][:regime.max_picks]
    rest = [p for p in ranked if p not in chosen]
    return chosen, rest
