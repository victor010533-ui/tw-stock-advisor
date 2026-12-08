"""投資組合層級的日線回測引擎（只做多、不融資、不當沖）。

時序假設（避免偷看未來）：
  - 第 t 日收盤後用 t 日（含）以前資料產生訊號
  - 第 t+1 日「開盤價」成交，再加上滑價與手續費、證交稅
  - 開盤即漲停（≥ 前收 +9.5%）視為買不到；開盤即跌停視為賣不掉、順延
  - 停牌（當天無資料）時順延賣出、取消買進
資金配置：最多同時持有 max_positions 檔，每檔投入「前一日總資產 / max_positions」。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import CostModel
from ..strategies.base import Strategy

LIMIT_PCT = 0.095


@dataclass
class Position:
    stock_id: str
    shares: int
    entry_date: pd.Timestamp
    entry_price: float      # 含滑價的成交價
    entry_cost: float       # 含手續費的總成本
    signal_close: float     # 訊號日收盤（停損基準用成交價）
    hold_days: int = 0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    params: dict = field(default_factory=dict)


def run_backtest(data: dict[str, pd.DataFrame], strategy: Strategy, start: str, end: str,
                 initial_capital: float = 1_000_000, max_positions: int = 5,
                 lot_size: int = 1, cost: CostModel = CostModel()) -> BacktestResult:
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

    # 1) 先在完整歷史上算訊號（讓均線有暖身期），再只在回測區間交易
    signals, bars = {}, {}
    for sid, df in data.items():
        sig = strategy.generate(df)
        signals[sid] = sig
        bars[sid] = df
    calendar = sorted({d for df in data.values() for d in df.index if start_ts <= d <= end_ts})
    if not calendar:
        raise ValueError("回測區間內沒有任何交易日資料")

    cash = float(initial_capital)
    positions: dict[str, Position] = {}
    pending_buys: list[tuple[float, str]] = []
    pending_sells: dict[str, str] = {}
    trades, equity_curve = [], []
    last_close: dict[str, float] = {}
    prev_equity = cash

    for day in calendar:
        # 2) 開盤：先賣後買
        for sid, reason in list(pending_sells.items()):
            bar = _bar(bars[sid], day)
            pos = positions[sid]
            if bar is None:
                continue  # 停牌，順延
            prev_close = last_close.get(sid, bar["open"])
            if bar["open"] <= prev_close * (1 - LIMIT_PCT):
                continue  # 跌停鎖死，順延
            price = bar["open"] * (1 - cost.slippage)
            notional = price * pos.shares
            proceeds = notional - cost.sell_cost(notional)
            cash += proceeds
            trades.append(_trade_record(pos, day, price, proceeds, reason))
            del positions[sid]
            del pending_sells[sid]

        free_slots = max_positions - len(positions)
        if pending_buys and free_slots > 0:
            budget_per = prev_equity / max_positions
            for _, sid in sorted(pending_buys, reverse=True):
                if free_slots <= 0:
                    break
                if sid in positions:
                    continue
                bar = _bar(bars[sid], day)
                if bar is None:
                    continue
                prev_close = last_close.get(sid, bar["open"])
                if bar["open"] >= prev_close * (1 + LIMIT_PCT):
                    continue  # 漲停買不到
                price = bar["open"] * (1 + cost.slippage)
                alloc = min(budget_per, cash)
                shares = int(alloc / (price * (1 + cost.fee_rate * cost.fee_discount)) // lot_size * lot_size)
                if shares <= 0:
                    continue
                notional = price * shares
                total = notional + cost.buy_cost(notional)
                if total > cash:
                    shares -= lot_size
                    if shares <= 0:
                        continue
                    notional = price * shares
                    total = notional + cost.buy_cost(notional)
                cash -= total
                positions[sid] = Position(sid, shares, day, price, total, prev_close)
                free_slots -= 1
        pending_buys = []

        # 3) 收盤：更新市值
        for sid, df in bars.items():
            bar = _bar(df, day)
            if bar is not None:
                last_close[sid] = bar["close"]
        mkt_value = sum(p.shares * last_close[p.stock_id] for p in positions.values())
        equity = cash + mkt_value
        equity_curve.append((day, equity, cash, len(positions)))
        prev_equity = equity

        # 4) 收盤後：產生明日委託
        for sid, pos in positions.items():
            if _bar(bars[sid], day) is None or sid in pending_sells:
                continue
            pos.hold_days += 1
            close = last_close[sid]
            sig = signals[sid].loc[day]
            reason = None
            if close <= pos.entry_price * (1 - strategy.stop_loss):
                reason = "停損"
            elif strategy.take_profit and close >= pos.entry_price * (1 + strategy.take_profit):
                reason = "停利"
            elif bool(sig["exit"]):
                reason = "出場訊號"
            elif pos.hold_days >= strategy.max_hold_days:
                reason = "持有到期"
            if reason:
                pending_sells[sid] = reason

        if day < calendar[-1]:
            for sid, sig_df in signals.items():
                if sid in positions or day not in sig_df.index:
                    continue
                row = sig_df.loc[day]
                if bool(row["entry"]):
                    pending_buys.append((float(row["score"]), sid))

    # 5) 期末未平倉以最後收盤價結算（計入賣出成本）
    last_day = calendar[-1]
    for sid, pos in list(positions.items()):
        price = last_close[sid]
        notional = price * pos.shares
        proceeds = notional - cost.sell_cost(notional)
        trades.append(_trade_record(pos, last_day, price, proceeds, "期末結算"))
    eq = pd.DataFrame(equity_curve, columns=["date", "equity", "cash", "n_pos"]).set_index("date")
    trades_df = pd.DataFrame(trades)
    params = {"strategy": strategy.describe(), "start": start, "end": end,
              "initial_capital": initial_capital, "max_positions": max_positions,
              "lot_size": lot_size, "cost": cost.__dict__}
    return BacktestResult(eq, trades_df, params)


def _bar(df: pd.DataFrame, day: pd.Timestamp):
    if day in df.index:
        return df.loc[day]
    return None


def _trade_record(pos: Position, day, price, proceeds, reason) -> dict:
    pnl = proceeds - pos.entry_cost
    return {
        "stock_id": pos.stock_id, "entry_date": pos.entry_date.date(), "exit_date": pd.Timestamp(day).date(),
        "shares": pos.shares, "entry_price": round(pos.entry_price, 2), "exit_price": round(price, 2),
        "hold_days": pos.hold_days, "pnl": round(pnl, 0), "return": pnl / pos.entry_cost,
        "exit_reason": reason,
    }
