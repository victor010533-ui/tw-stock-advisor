"""績效指標。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 245  # 台股一年約 240~250 個交易日


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def summarize(equity: pd.Series, trades: pd.DataFrame, initial_capital: float) -> dict:
    eq = equity.astype(float)
    total_ret = eq.iloc[-1] / initial_capital - 1
    years = max(len(eq) / TRADING_DAYS, 1e-9)
    cagr = (eq.iloc[-1] / initial_capital) ** (1 / years) - 1
    daily = eq.pct_change().dropna()
    sharpe = float(daily.mean() / daily.std() * np.sqrt(TRADING_DAYS)) if daily.std() > 0 else 0.0
    out = {
        "總報酬": total_ret, "年化報酬": cagr, "最大回撤": max_drawdown(eq), "夏普值": sharpe,
        "交易次數": int(len(trades)),
    }
    if len(trades):
        wins = trades[trades["pnl"] > 0]
        losses = trades[trades["pnl"] <= 0]
        out.update({
            "勝率": len(wins) / len(trades),
            "平均每筆報酬": float(trades["return"].mean()),
            "平均獲利": float(wins["return"].mean()) if len(wins) else 0.0,
            "平均虧損": float(losses["return"].mean()) if len(losses) else 0.0,
            "獲利因子": float(wins["pnl"].sum() / -losses["pnl"].sum()) if losses["pnl"].sum() < 0 else float("inf"),
            "平均持有天數": float(trades["hold_days"].mean()),
        })
    else:
        out.update({"勝率": 0.0, "平均每筆報酬": 0.0, "平均獲利": 0.0, "平均虧損": 0.0,
                    "獲利因子": 0.0, "平均持有天數": 0.0})
    return out


def buy_and_hold(df: pd.DataFrame, start: str, end: str, initial_capital: float) -> pd.Series:
    px = df.loc[start:end, "close"]
    return px / px.iloc[0] * initial_capital


PCT_KEYS = {"總報酬", "年化報酬", "最大回撤", "勝率", "平均每筆報酬", "平均獲利", "平均虧損"}


def format_summary(s: dict) -> dict:
    fmt = {}
    for k, v in s.items():
        if k in PCT_KEYS:
            fmt[k] = f"{v:.1%}"
        elif k == "交易次數":
            fmt[k] = f"{v:d}"
        else:
            fmt[k] = f"{v:.2f}"
    return fmt
