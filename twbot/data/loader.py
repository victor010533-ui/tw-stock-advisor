"""把 FinMind 原始資料整理成回測用的寬表（每檔股票一張 DataFrame，index 為日期）。"""
from __future__ import annotations

import pandas as pd

from .adjust import apply_adjustment, fetch_events
from .finmind import FinMindClient

PRICE_DATASET = "TaiwanStockPrice"
PRICE_ADJ_DATASET = "TaiwanStockPriceAdj"  # 還原權值股價（避免除權息造成假跌破）
INST_DATASET = "TaiwanStockInstitutionalInvestorsBuySell"
MARGIN_DATASET = "TaiwanStockMarginPurchaseShortSale"

FOREIGN_NAMES = {"Foreign_Investor", "Foreign_Dealer_Self"}
TRUST_NAMES = {"Investment_Trust"}
DEALER_NAMES = {"Dealer_self", "Dealer_Hedging", "Dealer"}


def tidy_price(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns={"max": "high", "min": "low", "Trading_Volume": "volume",
                             "Trading_money": "value"})
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "open", "high", "low", "close", "volume", "value"]].set_index("date").sort_index()
    df = df[(df["volume"] > 0) & (df["close"] > 0) & (df["open"] > 0)]  # 剔除停牌/異常日（價格為 0）
    return df.astype(float)


def tidy_inst(raw: pd.DataFrame) -> pd.DataFrame:
    """三大法人買賣超（股數）：foreign_net, trust_net, dealer_net, inst_net。"""
    if raw.empty:
        return pd.DataFrame(columns=["foreign_net", "trust_net", "dealer_net", "inst_net"])
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["net"] = df["buy"].astype(float) - df["sell"].astype(float)
    grp = {"foreign_net": FOREIGN_NAMES, "trust_net": TRUST_NAMES, "dealer_net": DEALER_NAMES}
    out = {}
    for col, names in grp.items():
        out[col] = df[df["name"].isin(names)].groupby("date")["net"].sum()
    out = pd.DataFrame(out).fillna(0.0).sort_index()
    out["inst_net"] = out.sum(axis=1)
    return out


def tidy_margin(raw: pd.DataFrame) -> pd.DataFrame:
    """融資融券餘額（張）。"""
    if raw.empty:
        return pd.DataFrame(columns=["margin_balance", "short_balance"])
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return pd.DataFrame({
        "margin_balance": df["MarginPurchaseTodayBalance"].astype(float),
        "short_balance": df["ShortSaleTodayBalance"].astype(float),
    })


_ADJ_AVAILABLE = True  # 免費版會被拒，失敗一次後就不再嘗試


def load_price(client: FinMindClient, stock_id: str, start: str, end: str,
               adjusted: bool = True) -> pd.DataFrame:
    """adjusted=True：優先用 FinMind 還原股價；拿不到就用原始股價＋事件資料自行還原。"""
    global _ADJ_AVAILABLE
    if adjusted and _ADJ_AVAILABLE:
        try:
            raw = client.fetch(PRICE_ADJ_DATASET, stock_id, start, end)
            if not raw.empty:
                return tidy_price(raw)
        except RuntimeError as e:
            if "402" in str(e):
                raise
            _ADJ_AVAILABLE = False
            print(f"  無法取得 FinMind 還原股價，改用除權息/分割資料自行還原：{str(e)[:80]}")
    price = tidy_price(client.fetch(PRICE_DATASET, stock_id, start, end))
    if not adjusted or price.empty:
        return price
    events = fetch_events(client, stock_id, start, end)
    return apply_adjustment(price, events, stock_id)


def load_stock(client: FinMindClient, stock_id: str, start: str, end: str,
               with_chips: bool = True, adjusted: bool = True) -> pd.DataFrame:
    price = load_price(client, stock_id, start, end, adjusted)
    if not with_chips:
        return price
    inst = tidy_inst(client.fetch(INST_DATASET, stock_id, start, end))
    margin = tidy_margin(client.fetch(MARGIN_DATASET, stock_id, start, end))
    df = price.join(inst, how="left").join(margin, how="left")
    df[["foreign_net", "trust_net", "dealer_net", "inst_net"]] = (
        df[["foreign_net", "trust_net", "dealer_net", "inst_net"]].fillna(0.0))
    df[["margin_balance", "short_balance"]] = df[["margin_balance", "short_balance"]].ffill()
    return df


def load_universe(client: FinMindClient, stock_ids: list[str], start: str, end: str,
                  with_chips: bool = True, adjusted: bool = True,
                  verbose: bool = True) -> dict[str, pd.DataFrame]:
    data = {}
    for i, sid in enumerate(stock_ids, 1):
        try:
            df = load_stock(client, sid, start, end, with_chips, adjusted)
            if len(df) > 0:
                data[sid] = df
            if verbose:
                print(f"[{i}/{len(stock_ids)}] {sid}: {len(df)} 筆")
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(stock_ids)}] {sid} 失敗：{e}")
            if "402" in str(e):
                raise
    return data
