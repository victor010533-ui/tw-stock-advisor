"""風險標記：處置股、注意股、成交量太小、即將除權息、乖離過大、漲停鎖死。"""
from __future__ import annotations

from datetime import date

import pandas as pd

from ..market.exchange import roc_to_date


def _codes(df: pd.DataFrame) -> set[str]:
    if df is None or df.empty:
        return set()
    for col in ["Code", "SecuritiesCompanyCode", "證券代號", "代號"]:
        if col in df.columns:
            return {str(x).strip() for x in df[col] if str(x).strip()}
    return set()


def disposal_set(lists: dict[str, pd.DataFrame], today: date | None = None) -> set[str]:
    """目前處置中的股票（處置期間包含今天或之後）。"""
    today = pd.Timestamp(today or date.today())
    out = set()
    for key in ("處置", "處置_櫃"):
        df = lists.get(key)
        if df is None or df.empty:
            continue
        code_col = next((c for c in ["Code", "SecuritiesCompanyCode"] if c in df.columns), None)
        period_col = next((c for c in df.columns if "Period" in c or "期間" in c), None)
        for _, r in df.iterrows():
            code = str(r.get(code_col, "")).strip() if code_col else ""
            if not code:
                continue
            if period_col and isinstance(r[period_col], str) and "～" in r[period_col]:
                end = roc_to_date(r[period_col].split("～")[-1])
                if pd.notna(end) and end < today.normalize():
                    continue
            out.add(code)
    return out


def notice_set(lists: dict[str, pd.DataFrame]) -> set[str]:
    return _codes(lists.get("注意")) | _codes(lists.get("注意_櫃"))


def flags_for(sid: str, row: pd.Series, notices: set[str], exdiv: pd.DataFrame,
              today: date | None = None, low_value: float = 1.0) -> list[str]:
    """row 來自掃盤員候選表。回傳風險文字列表。"""
    today = pd.Timestamp(today or date.today())
    flags = []
    if sid in notices:
        flags.append("⚠️ 注意股（交易異常，易被處置）")
    v = row.get("20日均成交值(億)")
    if pd.notna(v) and v < low_value:
        flags.append(f"⚠️ 成交值偏低（20日均 {v:.2f} 億）")
    if exdiv is not None and len(exdiv):
        e = exdiv[(exdiv["stock_id"] == sid) & (exdiv["date"] >= today) &
                  (exdiv["date"] <= today + pd.Timedelta(days=14))]
        if len(e):
            d = e["date"].min()
            flags.append(f"📅 {d:%m/%d} 除權息（{e['type'].iloc[0]}），價格會跳空、技術線型需還原看")
    b = row.get("月線乖離")
    if pd.notna(b) and b > 0.15:
        flags.append(f"⚠️ 月線乖離 {b:.0%}，追高風險")
    d = row.get("漲跌%")
    if pd.notna(d) and d >= 0.095:
        flags.append("⚠️ 今日漲停，明日可能買不到或開高")
    return flags
