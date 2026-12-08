"""策略二：均線多頭 + 量能突破（價量波段）。

進場（全部成立）：
  - 收盤創 N 日新高（不含當日，預設 20 日）
  - 當日成交量 ≥ 20 日均量 × K（預設 1.5 倍）
  - 多頭排列：MA20 > MA60，且收盤 > MA60
  - 當日漲幅 < 9%（避免追漲停，隔日常買不到）
  - 流動性：20 日均成交金額 ≥ 門檻
出場（任一成立）：
  - 收盤跌破 MA20
  - 停損 / 最長持有天數（由引擎處理）
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .base import Strategy


@dataclass
class VolumeBreakout(Strategy):
    name: str = "breakout"
    lookback: int = 20
    vol_mult: float = 1.5
    exit_ma: int = 20
    max_day_gain: float = 0.09
    stop_loss: float = 0.07
    max_hold_days: int = 30

    # 樣本內最佳化時掃描的參數（刻意保持很小，降低過度擬合）
    PARAM_GRID = {"lookback": [20, 55], "vol_mult": [1.5, 2.0]}

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        ma_exit = close.rolling(self.exit_ma).mean()
        vol20 = df["volume"].rolling(20).mean().shift(1)
        prior_high = close.rolling(self.lookback).max().shift(1)
        day_gain = close.pct_change(fill_method=None)
        vol_ratio = df["volume"] / vol20

        entry = (
            (close > prior_high)
            & (vol_ratio >= self.vol_mult)
            & (ma20 > ma60) & (close > ma60)
            & (day_gain < self.max_day_gain)
            & self.liquidity_ok(df, self.min_avg_value)
        )
        exit_ = close < ma_exit
        return pd.DataFrame({"entry": entry.fillna(False), "exit": exit_.fillna(False),
                             "score": vol_ratio.fillna(0)}, index=df.index)
