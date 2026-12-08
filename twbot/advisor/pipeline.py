"""一天的選股流程（大盤濾網 → 掃盤 → 財報 → 回顧 → 分析師 → 錯殺反彈）。
每日機器人和歷史重播回測共用同一份邏輯，確保回測測的就是實際在跑的系統。"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import analyst, fundamentals, reviewer, risk
from .regime import Regime, judge
from .scanner import breadth, scan, scan_rebound


@dataclass
class DayResult:
    asof: object
    regime: Regime
    cands: pd.DataFrame
    chosen: list
    rest: list
    rb: pd.DataFrame
    rb_chosen: list
    rb_rest: list
    funds: dict = field(default_factory=dict)


def run_day(client, panel: dict, asof, mkt: pd.Series, revenue: pd.DataFrame, disposal: set, notices: set,
            exdiv: pd.DataFrame, scan_top: int = 30, deep: int = 12, rebound_deep: int = 6,
            min_value: float = 5e7, log=print) -> DayResult:
    mk = mkt[mkt.index <= pd.Timestamp(asof)] if len(mkt) else mkt
    regime = judge(mk, breadth(panel))
    log("大盤：" + regime.line())

    cands = scan(panel, revenue, excluded=disposal, min_avg_value=min_value, top_n=scan_top,
                 market_close=mk if len(mk) else None)
    if not cands.empty:
        log(cands[["名稱", "收盤", "訊號", "技術分數"]].to_string())

    funds = {}
    quota = {"out": False}   # FinMind 額度用完：之後的股票就不再深入分析，用已經算好的結果出報告

    def out_of_quota(e) -> bool:
        if "402" in str(e):
            if not quota["out"]:
                log("  FinMind 額度用完，剩下的股票略過深入分析")
            quota["out"] = True
            return True
        return False

    def fund(sid):
        if sid not in funds and not quota["out"]:
            try:
                funds[sid] = fundamentals.analyze(client, sid, str(asof))
            except RuntimeError as e:
                if not out_of_quota(e):
                    log(f"  {sid} 財報失敗：{e}")
        return funds.get(sid)

    for sid in cands.index:
        fund(sid)
    prelim = sorted(cands.index, key=lambda s: 0.6 * cands.loc[s, "技術分數"] + 0.4 * (funds[s].score if s in funds else 50),
                    reverse=True)[:deep]
    picks = []
    for sid in prelim:
        if quota["out"]:
            break
        row, fr = cands.loc[sid], funds.get(sid)
        try:
            rv = reviewer.review(client, sid, str(asof), today_signals=str(row["訊號"]).split("、"),
                                 revenue_yoy=fr.revenue_yoy_series if fr else None)
        except RuntimeError as e:
            if not out_of_quota(e):
                log(f"  {sid} 回顧失敗：{e}")
            continue
        p = analyst.evaluate(sid, row, fr, rv, risk.flags_for(sid, row, notices, exdiv, asof))
        log(f"  {sid} {p.name} 總分 {p.total:.0f}（技術 {p.tech:.0f} 財報 {p.fund:.0f} 歷史 {p.hist:.0f}）")
        picks.append(p)
    chosen, rest = analyst.choose(picks, regime)

    rb = scan_rebound(panel, revenue, excluded=disposal, min_avg_value=min_value, market_close=mk if len(mk) else None)
    rb_picks = []
    if not rb.empty:
        log(rb[["名稱", "收盤", "20日漲幅", "RSI", "訊號", "技術分數"]].to_string())
        for sid in rb.index:
            fund(sid)
        order = sorted(rb.index, key=lambda s: 0.4 * rb.loc[s, "技術分數"] + 0.6 * (funds[s].score if s in funds else 50),
                       reverse=True)
        for sid in order[:rebound_deep]:
            if quota["out"]:
                break
            row, fr = rb.loc[sid], funds.get(sid)
            try:
                rv = reviewer.review(client, sid, str(asof), revenue_yoy=fr.revenue_yoy_series if fr else None, kind="rebound")
            except RuntimeError as e:
                if not out_of_quota(e):
                    log(f"  {sid} 回顧失敗：{e}")
                continue
            p = analyst.evaluate_rebound(sid, row, fr, rv, risk.flags_for(sid, row, notices, exdiv, asof))
            log(f"  {sid} {p.name} 反彈分 {p.total:.0f}（技術 {p.tech:.0f} 財報 {p.fund:.0f} 歷史 {p.hist:.0f}）{p.signals}")
            rb_picks.append(p)
    rb_chosen, rb_rest = analyst.choose_rebound(rb_picks)
    return DayResult(asof, regime, cands, chosen, rest, rb, rb_chosen, rb_rest, funds)
