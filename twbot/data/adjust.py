"""自行還原股價（FinMind 免費版拿不到 TaiwanStockPriceAdj 時使用）。

做法：取得除權息、股票分割、面額變更、減資等事件的「前一日收盤價 / 參考價」，
算出調整因子 factor = 參考價 / 前收，把事件日「之前」的價格乘上 factor（向後還原）。
另外用台股 ±10% 漲跌幅限制做安全網：收盤相對前收超過 ±10.5% 且沒有事件解釋的跳空，
視為未記錄的公司行動，用「開盤 / 前收」當調整因子，並印出提醒。
"""
from __future__ import annotations

import pandas as pd

from .finmind import FinMindClient

# (dataset, 前價欄位候選, 後價欄位候選, 是否為股數變動事件)
EVENT_DATASETS = [
    ("TaiwanStockDividendResult", ["before_price"], ["after_price", "reference_price"], False),
    ("TaiwanStockSplitPrice", ["before_price"], ["after_price", "reference_price"], True),
    ("TaiwanStockParValueChange", ["before_close", "before_price"], ["after_ref_price", "after_price"], True),
    ("TaiwanStockCapitalReductionReferencePrice",
     ["ClosingPriceonTheLastTradingDay", "before_price"], ["PostReductionReferencePrice", "after_price"], True),
]
LIMIT_GAP = 0.105


def _pick(df: pd.DataFrame, names: list[str]) -> str | None:
    return next((n for n in names if n in df.columns), None)


def fetch_events(client: FinMindClient, stock_id: str, start: str, end: str) -> pd.DataFrame:
    """回傳 index=事件日，欄位 factor、share_event（是否股數變動）。"""
    rows = []
    for ds, before_cols, after_cols, share_event in EVENT_DATASETS:
        try:
            raw = client.fetch(ds, stock_id, start, end, sparse=True)
        except RuntimeError as e:
            if "402" in str(e):
                raise
            print(f"  {stock_id} {ds} 取得失敗（略過）：{str(e)[:80]}")
            continue
        if raw.empty:
            continue
        b, a = _pick(raw, before_cols), _pick(raw, after_cols)
        if not b or not a:
            print(f"  {stock_id} {ds} 欄位不符（略過），欄位：{list(raw.columns)}")
            continue
        for _, r in raw.iterrows():
            before, after = float(r[b] or 0), float(r[a] or 0)
            if before > 0 and after > 0 and abs(after / before - 1) > 1e-4:
                rows.append({"date": pd.Timestamp(r["date"]), "factor": after / before,
                             "share_event": share_event})
    if not rows:
        return pd.DataFrame(columns=["factor", "share_event"])
    ev = pd.DataFrame(rows).groupby("date").agg(factor=("factor", "prod"), share_event=("share_event", "max"))
    return ev


def apply_adjustment(price: pd.DataFrame, events: pd.DataFrame, stock_id: str = "",
                     verbose: bool = True) -> pd.DataFrame:
    """price：tidy_price 的輸出（index=日期）。回傳還原後的新表，多一欄 adj_factor。"""
    df = price.copy()
    idx = df.index
    factor_on = pd.Series(1.0, index=idx)      # 當天開始生效的因子（套用在之前的價格）
    share_on = pd.Series(1.0, index=idx)       # 股數變動的因子（調整成交量）

    for d, r in events.iterrows():
        pos = idx.searchsorted(d)               # 事件日當天或之後第一個交易日
        if pos >= len(idx) or pos == 0:
            continue
        factor_on.iloc[pos] *= r["factor"]
        if r["share_event"]:
            share_on.iloc[pos] *= r["factor"]

    # 安全網：超過漲跌幅限制、又沒被事件解釋的跳空
    ret = df["close"] / (df["close"].shift(1) * factor_on) - 1
    for i in range(1, len(idx)):
        if abs(ret.iloc[i]) > LIMIT_GAP:
            gap = df["open"].iloc[i] / df["close"].iloc[i - 1] / factor_on.iloc[i]
            factor_on.iloc[i] *= gap
            share_on.iloc[i] *= gap
            if verbose:
                print(f"  {stock_id} {idx[i].date()} 異常跳空 {ret.iloc[i]:+.1%}，無事件紀錄，以開盤跳空 {gap:.3f} 調整")

    # 向後還原：某日的累積因子 = 之後所有事件因子的乘積
    cum = factor_on[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    cum_share = share_on[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c] * cum
    df["volume"] = df["volume"] / cum_share
    df["adj_factor"] = cum
    return df
