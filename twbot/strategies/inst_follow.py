"""策略一：法人連續買超（波段跟單）。

進場（全部成立）：
  - 外資＋投信合計買超連續 N 日（預設 3 日）
  - N 日累計買超 ≥ 20 日均量的 X%（預設 10%），避免小額買超
  - 收盤 > MA20 且 MA20 向上（站上月線、月線上揚）
  - 融資餘額 5 日增幅 < 上限（預設 8%），避免散戶追價過熱
  - 流動性：20 日均成交金額 ≥ 門檻
出場（任一成立）：
  - 收盤跌破 MA10
  - 外資＋投信合計連續 2 日賣超
  - 停損 / 最長持有天數（由引擎處理）
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Strategy


def consecutive_true(s: pd.Series) -> pd.Series:
    """計算布林序列連續為 True 的天數。"""
    s = s.fillna(False).astype(bool)
    groups = (~s).cumsum()
    return s.astype(int).groupby(groups).cumsum()


@dataclass
class InstitutionalFollow(Strategy):
    name: str = "inst_follow"
    buy_days: int = 3
    min_buy_ratio: float = 0.10
    sell_days: int = 2
    max_margin_growth: float = 0.08
    exit_ma: int = 10
    stop_loss: float = 0.08
    max_hold_days: int = 20

    # 樣本內最佳化時掃描的參數（刻意保持很小，降低過度擬合）
    PARAM_GRID = {"buy_days": [2, 3, 5], "exit_ma": [10, 20]}

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        ma20 = close.rolling(20).mean()
        ma_exit = close.rolling(self.exit_ma).mean()
        vol20 = df["volume"].rolling(20).mean()

        smart = df["foreign_net"] + df["trust_net"]  # 股數
        buy_streak = consecutive_true(smart > 0)
        sell_streak = consecutive_true(smart < 0)
        cum_buy = smart.rolling(self.buy_days).sum()
        buy_ratio = cum_buy / (vol20 * self.buy_days)

        if "margin_balance" in df and df["margin_balance"].notna().any():
            margin_growth = df["margin_balance"].pct_change(5, fill_method=None)
            margin_ok = margin_growth.fillna(0) < self.max_margin_growth
        else:
            margin_ok = pd.Series(True, index=df.index)

        entry = (
            (buy_streak >= self.buy_days)
            & (buy_ratio >= self.min_buy_ratio)
            & (close > ma20) & (ma20 > ma20.shift(5))
            & margin_ok
            & self.liquidity_ok(df, self.min_avg_value)
        )
        exit_ = (close < ma_exit) | (sell_streak >= self.sell_days)
        score = buy_ratio.replace([np.inf, -np.inf], np.nan).fillna(0)
        return pd.DataFrame({"entry": entry.fillna(False), "exit": exit_.fillna(False),
                             "score": score}, index=df.index)
