"""策略介面。

策略只負責「看收盤資料產生訊號」，不碰資金與成交；
回測引擎與未來的每日選股、下單模組都共用同一個 generate()。

generate(df) 回傳與 df 同 index 的 DataFrame，欄位：
  entry : bool   當日收盤後判斷「明天開盤買進」
  exit  : bool   當日收盤後判斷「明天開盤賣出」（持有中才有意義）
  score : float  同日多檔同時觸發時的排序分數（越大越優先）
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import pandas as pd


@dataclass
class Strategy:
    name: str = "base"
    stop_loss: float = 0.08        # 收盤跌破進場價 x(1-stop_loss) → 隔日開盤出場
    take_profit: float | None = None
    max_hold_days: int = 20        # 最長持有交易日
    min_avg_value: float = 5e7     # 20 日均成交金額門檻（元），過濾流動性差的股票
    params: dict = field(default_factory=dict)

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> dict:
        return asdict(self)

    @staticmethod
    def liquidity_ok(df: pd.DataFrame, min_avg_value: float) -> pd.Series:
        value = df["value"] if "value" in df else df["close"] * df["volume"]
        return value.rolling(20).mean() >= min_avg_value
