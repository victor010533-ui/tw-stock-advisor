"""全域設定：交易成本與預設參數。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    fee_rate: float = 0.001425      # 券商手續費（買賣各一次）
    fee_discount: float = 1.0       # 手續費折扣，例如 0.6 代表六折
    min_fee: float = 20.0           # 每筆最低手續費（元）
    tax_rate: float = 0.003         # 證交稅（僅賣出），現股當沖為 0.15% 但本框架不做當沖
    slippage: float = 0.001         # 單邊滑價（0.1%），買在較高價、賣在較低價

    def buy_cost(self, notional: float) -> float:
        return max(notional * self.fee_rate * self.fee_discount, self.min_fee)

    def sell_cost(self, notional: float) -> float:
        fee = max(notional * self.fee_rate * self.fee_discount, self.min_fee)
        return fee + notional * self.tax_rate


# 預設股票池：流動性較好的權值/中型股（注意：使用「現在」的名單回測有倖存者偏差）
DEFAULT_UNIVERSE = [
    "2330", "2317", "2454", "2308", "2382", "2303", "2412", "2881", "2882", "2891",
    "2886", "2884", "1301", "1303", "2002", "3711", "2357", "3034", "2379", "3008",
    "2345", "6669", "3231", "2376", "2603", "2609", "1216", "2207", "5871", "4938",
]
BENCHMARK = "0050"
