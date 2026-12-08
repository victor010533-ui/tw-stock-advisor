"""產生模擬資料，用於離線測試（不需網路）。"""
import numpy as np
import pandas as pd


def make_stock(seed: int, n: int = 900, start: str = "2020-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    drift = rng.normal(0.0003, 0.0002)
    ret = rng.normal(drift, 0.018, n)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.005, n)))
    vol = rng.lognormal(15, 0.4, n)
    foreign = rng.normal(0, 0.05, n) * vol + ret * vol * 3
    trust = rng.normal(0, 0.02, n) * vol
    margin = 10000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close, "volume": vol, "value": vol * close,
        "foreign_net": foreign, "trust_net": trust, "dealer_net": 0.0, "inst_net": foreign + trust,
        "margin_balance": margin, "short_balance": 500.0,
    }, index=dates)
