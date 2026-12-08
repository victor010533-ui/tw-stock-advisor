"""大盤濾網：判斷加權指數多空，決定今天推薦幾檔、門檻多高。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Regime:
    label: str            # 多頭 / 盤整 / 空頭
    max_picks: int
    min_score: float
    note: str
    index_close: float | None = None
    breadth: float | None = None   # 站上月線的股票比例

    def line(self) -> str:
        b = f"，站上月線家數 {self.breadth:.0%}" if self.breadth is not None else ""
        c = f"加權指數 {self.index_close:,.0f}，" if self.index_close else ""
        return f"{self.label}（{c}{self.note}{b}）"


REGIMES = {
    "多頭": dict(max_picks=5, min_score=55),
    "盤整": dict(max_picks=3, min_score=62),
    "空頭": dict(max_picks=1, min_score=72),
}


def judge(index_close: pd.Series, breadth: float | None = None) -> Regime:
    c = index_close.dropna()
    if len(c) < 60:
        return Regime("盤整", **REGIMES["盤整"], note="大盤資料不足，預設盤整", breadth=breadth)
    ma20, ma60 = c.rolling(20).mean(), c.rolling(60).mean()
    last, m20, m60 = c.iloc[-1], ma20.iloc[-1], ma60.iloc[-1]
    slope60 = ma60.iloc[-1] / ma60.iloc[-6] - 1
    bull = last > m60 and m20 > m60 and slope60 >= 0
    bear = last < m60 and m20 < m60
    if bull and (breadth is None or breadth >= 0.4):
        label, note = "多頭", "指數在季線上、月線在季線上"
    elif bear or (breadth is not None and breadth < 0.25):
        label, note = "空頭", "指數跌破季線且月線下彎" if bear else "多數個股跌破月線"
    else:
        label, note = "盤整", "多空訊號不一致"
    if label != "空頭" and last < m20 * 0.97:
        note += "；短線急跌，留意"
    return Regime(label, **REGIMES[label], note=note, index_close=float(last), breadth=breadth)
