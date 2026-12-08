"""復盤：照前一日（或更早）推薦的進場區間、停損、目標，模擬實際會怎麼成交、目前賺賠多少。

規則（盡量貼近真的照表操作）：
- 推薦日的「下一個交易日」起，用進場區間上緣掛限價買：當天最低價 ≤ 上緣就成交，
  成交價 = min(開盤, 上緣)。最多等 ENTRY_WINDOW 個交易日，沒成交就算「沒進場」。
- 開盤就跳空跌破停損 → 不進場。
- 進場後（含進場當天）：最低價 ≤ 停損 → 停損出場，價格 min(開盤, 停損)；
  最高價 ≥ 目標 → 停利出場，價格 max(開盤, 目標)；同一天兩個都碰到，保守算停損。
- 持有滿 hold_days 個交易日 → 收盤價出場。
- 報酬已扣來回交易成本（手續費、證交稅、滑價，約 0.785%）。
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .similarity import ROUND_TRIP_COST

ENTRY_WINDOW = 3


@dataclass
class Trade:
    date: str          # 推薦日
    stock_id: str
    name: str
    kind: str
    status: str        # 等待進場／沒進場／持有中／停損出場／停利出場／到期出場／不進場（跳空破停損）
    entry_date: str = ""
    entry: float = float("nan")
    exit_date: str = ""
    exit: float = float("nan")
    last: float = float("nan")      # 最新收盤
    ret: float = float("nan")       # 已扣成本報酬（持有中為未實現）
    day_ret: float = float("nan")   # 今天這一天的漲跌（持有中才有）
    days: int = 0                   # 已持有交易日
    note: str = ""

    @property
    def closed(self) -> bool:
        return self.status.endswith("出場")

    @property
    def active(self) -> bool:
        return self.status in ("持有中", "等待進場")


def simulate(pick: pd.Series, bars: pd.DataFrame) -> Trade:
    """pick：picks_log 的一列；bars：該股 index=日期 的 open/high/low/close（含推薦日之後的資料）。"""
    t = Trade(str(pick["date"]), str(pick["stock_id"]), str(pick.get("name", "")), str(pick.get("kind", "trend")), "等待進場")
    buy_high, stop, target = float(pick["buy_high"]), float(pick["stop"]), float(pick["target"])
    hold = int(pick.get("hold_days", 10) or 10)
    after = bars[bars.index > pd.Timestamp(pick["date"])].dropna(subset=["close"])
    if after.empty:
        return t
    t.last = float(after["close"].iat[-1])
    entry_i = None
    for i in range(min(ENTRY_WINDOW, len(after))):
        b = after.iloc[i]
        if b["open"] <= stop:
            t.status, t.note = "不進場", f"{after.index[i]:%m/%d} 開盤 {b['open']:g} 跳空跌破停損"
            return t
        if b["low"] <= buy_high:
            entry_i = i
            t.entry = float(min(b["open"], buy_high))
            t.entry_date = f"{after.index[i]:%Y-%m-%d}"
            break
    if entry_i is None:
        if len(after) >= ENTRY_WINDOW:
            t.status, t.note = "沒進場", f"{ENTRY_WINDOW} 天內都沒跌回 {buy_high:g} 以下"
        else:
            t.note = f"還沒跌回 {buy_high:g} 以下，最新 {round(t.last, 2):g}"
        return t
    held = after.iloc[entry_i:]
    for j in range(len(held)):
        b = held.iloc[j]
        d = f"{held.index[j]:%Y-%m-%d}"
        t.days = j + 1
        if b["low"] <= stop:
            t.status, t.exit, t.exit_date = "停損出場", float(min(b["open"], stop)) if j else float(min(stop, t.entry)), d
            break
        if b["high"] >= target:
            t.status, t.exit, t.exit_date = "停利出場", float(max(b["open"], target)) if j else float(target), d
            break
        if j + 1 >= hold:
            t.status, t.exit, t.exit_date = "到期出場", float(b["close"]), d
            break
    else:
        t.status = "持有中"
        if len(held) >= 2:
            t.day_ret = float(held["close"].iat[-1] / held["close"].iat[-2] - 1)
        else:
            t.day_ret = float(held["close"].iat[-1] / t.entry - 1)
    px = t.exit if t.closed else t.last
    t.ret = float(px / t.entry - 1 - ROUND_TRIP_COST)
    return t


def stats(trades: list[Trade]) -> dict:
    closed = [t for t in trades if t.closed]
    if not closed:
        return {"n": 0}
    r = pd.Series([t.ret for t in closed])
    return {"n": len(closed), "win": float((r > 0).mean()), "avg": float(r.mean()), "sum": float(r.sum()),
            "best": float(r.max()), "worst": float(r.min())}
