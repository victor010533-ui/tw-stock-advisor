"""財報員：用 FinMind 免費資料拆解月營收、EPS、毛利率、負債比、營業現金流，給 0~100 分與文字說明。

FinMind 欄位為 long format（date, type, value）；不同公司的科目名稱偶有差異，所以每個指標都列出多個候選 type。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.finmind import FinMindClient

REV_DS = "TaiwanStockMonthRevenue"
IS_DS = "TaiwanStockFinancialStatements"
BS_DS = "TaiwanStockBalanceSheet"
CF_DS = "TaiwanStockCashFlowsStatement"

T_REVENUE = ["Revenue", "OperatingRevenue", "TotalOperatingRevenue"]
T_GROSS = ["GrossProfit", "GrossProfitLossFromOperations"]
T_OPINC = ["OperatingIncome", "NetOperatingIncomeLoss"]
T_NETINC = ["IncomeAfterTaxes", "EquityAttributableToOwnersOfParent", "TotalConsolidatedProfitForThePeriod"]
T_EPS = ["EPS"]
T_ASSETS = ["TotalAssets"]
T_LIAB = ["Liabilities", "TotalLiabilities"]
T_CUR_A = ["CurrentAssets", "TotalCurrentAssets"]
T_CUR_L = ["CurrentLiabilities", "TotalCurrentLiabilities"]
T_OCF = ["CashFlowsFromOperatingActivities", "NetCashInflowFromOperatingActivities",
         "CashProvidedByOperatingActivities"]
T_CAPEX = ["PropertyAndPlantAndEquipment", "AcquisitionOfPropertyPlantAndEquipment"]


@dataclass
class FundamentalReport:
    stock_id: str
    score: float = 50.0
    good: list[str] = field(default_factory=list)
    bad: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    revenue_yoy_series: pd.Series | None = None   # 給相似情境回測用（index=可得知日）

    def text(self) -> str:
        g = "、".join(self.good) or "無"
        b = "、".join(self.bad) or "無"
        return f"財報分數 {self.score:.0f}｜優點：{g}｜疑慮：{b}"


def published_by(quarter_end: pd.Timestamp) -> pd.Timestamp:
    """季報最晚公布日（法定期限）：Q1→5/15、Q2→8/14、Q3→11/14、Q4（年報）→隔年 3/31。"""
    q = pd.Timestamp(quarter_end)
    if q.month == 3:
        return pd.Timestamp(q.year, 5, 15)
    if q.month == 6:
        return pd.Timestamp(q.year, 8, 14)
    if q.month == 9:
        return pd.Timestamp(q.year, 11, 14)
    return pd.Timestamp(q.year + 1, 3, 31)


def _known(p: pd.DataFrame, asof) -> pd.DataFrame:
    """只留下在 asof 當天已經公布的季報（避免回測偷看到還沒公布的財報）。"""
    if p.empty:
        return p
    ok = [published_by(d) <= pd.Timestamp(asof) for d in p.index]
    return p[ok]


def _pivot(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty or "type" not in raw:
        return pd.DataFrame()
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.pivot_table(index="date", columns="type", values="value", aggfunc="last").sort_index()


def _col(p: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for n in names:
        if n in p.columns and p[n].notna().any():
            return p[n].dropna()
    return None


def revenue_table(raw: pd.DataFrame) -> pd.DataFrame:
    """月營收 → index=營收月份（月初），欄位 revenue、yoy、known_date（約次月 10 日公布）。"""
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    if {"revenue_year", "revenue_month"} <= set(df.columns):
        df["month"] = pd.to_datetime(dict(year=df["revenue_year"].astype(int), month=df["revenue_month"].astype(int), day=1))
    else:
        df["month"] = pd.to_datetime(df["date"]) - pd.offsets.MonthBegin(1)
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
    if "create_time" in df.columns:
        df["known"] = pd.to_datetime(df["create_time"], errors="coerce")
    else:
        df["known"] = pd.NaT
    t = df.groupby("month").agg(revenue=("revenue", "last"), known=("known", "last")).sort_index()
    # 用日期對齊算年增（月份不連續時 shift(12) 會錯位）
    prev = t["revenue"].copy()
    prev.index = prev.index + pd.DateOffset(years=1)
    t["yoy"] = t["revenue"] / prev.reindex(t.index) - 1
    t["known_date"] = t["known"].fillna(pd.Series(t.index + pd.DateOffset(months=1, days=9), index=t.index))
    return t.drop(columns="known")


def analyze(client: FinMindClient, stock_id: str, asof: str, years: int = 3) -> FundamentalReport:
    start = (pd.Timestamp(asof) - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
    rep = FundamentalReport(stock_id)
    pts = 50.0

    # ---- 月營收 ----
    try:
        rev = revenue_table(client.fetch(REV_DS, stock_id, (pd.Timestamp(asof) - pd.DateOffset(years=years + 1)).strftime("%Y-%m-%d"), asof, max_age_days=3))
    except RuntimeError as e:
        if "402" in str(e):
            raise
        rev = pd.DataFrame()
    if not rev.empty:
        rev = rev[rev["known_date"] <= pd.Timestamp(asof) + pd.Timedelta(hours=23)]
    if not rev.empty and rev["yoy"].notna().any():
        last = rev.dropna(subset=["yoy"]).iloc[-1]
        m = rev.index[-1]
        yoy = float(last["yoy"])
        r3 = rev["revenue"].iloc[-3:].sum()
        prev3 = rev["revenue"].reindex(rev.index[-3:] - pd.DateOffset(years=1)).sum()
        yoy3 = r3 / prev3 - 1 if prev3 > 0 else np.nan
        high12 = rev["revenue"].iloc[-1] >= rev["revenue"].iloc[-12:].max()
        rep.metrics.update({"營收月份": m.strftime("%Y-%m"), "月營收年增": yoy, "近3月營收年增": yoy3, "營收創12月新高": bool(high12)})
        if yoy >= 0.2:
            pts += 10; rep.good.append(f"{m.month}月營收年增 {yoy:.0%}")
        elif yoy >= 0:
            pts += 4
        else:
            pts -= 8; rep.bad.append(f"{m.month}月營收年減 {yoy:.0%}")
        if pd.notna(yoy3):
            pts += 6 if yoy3 >= 0.1 else (-5 if yoy3 < 0 else 0)
        if high12:
            pts += 6; rep.good.append("營收創 12 個月新高")
        s = rev.dropna(subset=["yoy"]).set_index("known_date")["yoy"]
        rep.revenue_yoy_series = s

    # ---- 損益表（季）----
    try:
        inc = _known(_pivot(client.fetch(IS_DS, stock_id, start, asof, max_age_days=7)), asof)
    except RuntimeError as e:
        if "402" in str(e):
            raise
        inc = pd.DataFrame()
    eps = _col(inc, T_EPS)
    if eps is not None and len(eps) >= 4:
        ttm = eps.iloc[-4:].sum()
        rep.metrics["近四季EPS"] = float(ttm)
        if len(eps) >= 8:
            prev_ttm = eps.iloc[-8:-4].sum()
            rep.metrics["前四季EPS"] = float(prev_ttm)
            if ttm > prev_ttm and ttm > 0:
                pts += 8; rep.good.append(f"近四季 EPS {ttm:.2f}（前期 {prev_ttm:.2f}）")
            elif ttm < prev_ttm:
                pts -= 5; rep.bad.append(f"近四季 EPS 衰退（{prev_ttm:.2f}→{ttm:.2f}）")
        if ttm <= 0:
            pts -= 12; rep.bad.append(f"近四季虧損（EPS {ttm:.2f}）")
        q_yoy = eps.iloc[-1] - eps.iloc[-5] if len(eps) >= 5 else np.nan
        if pd.notna(q_yoy):
            rep.metrics["單季EPS年增"] = float(q_yoy)
    rv, gp, op = _col(inc, T_REVENUE), _col(inc, T_GROSS), _col(inc, T_OPINC)
    if rv is not None and gp is not None:
        gm = (gp / rv).dropna()
        if len(gm):
            rep.metrics["毛利率"] = float(gm.iloc[-1])
            if len(gm) >= 5:
                chg = gm.iloc[-1] - gm.iloc[-5]
                rep.metrics["毛利率年變化"] = float(chg)
                if chg > 0.01:
                    pts += 6; rep.good.append(f"毛利率 {gm.iloc[-1]:.1%}（年增 {chg*100:+.1f} 個百分點）")
                elif chg < -0.02:
                    pts -= 6; rep.bad.append(f"毛利率下滑 {chg*100:+.1f} 個百分點")
    if rv is not None and op is not None:
        om = (op / rv).dropna()
        if len(om):
            rep.metrics["營益率"] = float(om.iloc[-1])
            if om.iloc[-1] < 0:
                pts -= 6; rep.bad.append("本業虧損")

    # ---- 資產負債表 ----
    try:
        bs = _known(_pivot(client.fetch(BS_DS, stock_id, start, asof, max_age_days=7)), asof)
    except RuntimeError as e:
        if "402" in str(e):
            raise
        bs = pd.DataFrame()
    ta, tl = _col(bs, T_ASSETS), _col(bs, T_LIAB)
    if ta is not None and tl is not None:
        dr = (tl / ta).dropna()
        if len(dr):
            d = float(dr.iloc[-1])
            rep.metrics["負債比"] = d
            if d > 0.7:
                pts -= 8; rep.bad.append(f"負債比偏高 {d:.0%}")
            elif d < 0.4:
                pts += 4
    ca, cl = _col(bs, T_CUR_A), _col(bs, T_CUR_L)
    if ca is not None and cl is not None:
        cr = (ca / cl).dropna()
        if len(cr):
            rep.metrics["流動比"] = float(cr.iloc[-1])
            if cr.iloc[-1] < 1:
                pts -= 5; rep.bad.append(f"流動比 {cr.iloc[-1]:.0%} 偏低")

    # ---- 現金流量表（台灣為年初至今累計）----
    try:
        cf = _known(_pivot(client.fetch(CF_DS, stock_id, start, asof, max_age_days=7)), asof)
    except RuntimeError as e:
        if "402" in str(e):
            raise
        cf = pd.DataFrame()
    ocf = _col(cf, T_OCF)
    if ocf is not None and len(ocf):
        last_d = ocf.index[-1]
        v = float(ocf.iloc[-1])
        rep.metrics["營業現金流(年初至今)"] = v
        capex = _col(cf, T_CAPEX)
        if capex is not None and last_d in capex.index:
            fcf = v - abs(float(capex.loc[last_d]))
            rep.metrics["自由現金流(年初至今)"] = fcf
        if v > 0:
            pts += 5
        else:
            pts -= 8; rep.bad.append("營業現金流為負")

    rep.score = float(np.clip(pts, 0, 100))
    return rep
