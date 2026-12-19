"""策略實驗室的交易模擬：把每個訊號變成「進場後 H 天的價格路徑」，再向量化套用各種出場規則。

成本：手續費 0.1425%×2 + 證交稅 0.3% + 雙邊滑價各 0.1% ≈ 0.785%；
當天進當天出（現股當沖）證交稅減半 0.15%。
同一天同時碰到停損與停利，保守假設先停損；跳空開在停損價以下，以開盤價出場。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COST = 0.001425 * 2 + 0.003 + 0.002
COST_DAYTRADE = 0.001425 * 2 + 0.0015 + 0.002
H = 21


@dataclass(frozen=True)
class Rule:
    stop: float
    take: float | None
    hold: int
    ma5_exit: bool = False       # 收盤站上 5 日線 → 隔天開盤出場（均值回歸用）

    @property
    def label(self) -> str:
        parts = [f"停損{self.stop:.0%}"]
        parts.append(f"停利{self.take:.0%}" if self.take else "不設停利")
        if self.ma5_exit:
            parts.append("站上5日線出")
        parts.append(f"最多{self.hold}天")
        return "、".join(parts)


def rule_grid() -> list[Rule]:
    rules = [Rule(s, t, h) for s in (0.05, 0.08, 0.12) for t in (0.03, 0.05, 0.08, 0.12, None)
             for h in (1, 3, 5, 10, 20)]
    rules += [Rule(s, None, h, True) for s in (0.05, 0.08, 0.12) for h in (5, 10)]
    rules += [Rule(s, t, h, True) for s in (0.08, 0.12) for t in (0.03, 0.05) for h in (5, 10)]
    return rules


def build_paths(d: pd.DataFrame, entry_pos: np.ndarray) -> dict[str, np.ndarray]:
    """entry_pos：進場日在 d 中的位置。回傳 O/H/L/C（相對進場開盤價 −1）與 X（收盤站上 5 日線），形狀 (N, H)，超出資料為 NaN。"""
    n = len(d)
    idx = entry_pos[:, None] + np.arange(H)[None, :]
    valid = idx < n
    idx_c = np.minimum(idx, n - 1)
    out = {}
    o = d["open"].to_numpy(float)
    entry = o[entry_pos]
    for k, col in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close")):
        a = d[col].to_numpy(float)[idx_c] / entry[:, None] - 1
        a[~valid] = np.nan
        out[k] = a.astype(np.float32)
    x = d["above_ma5"].to_numpy(bool)[idx_c] & valid
    out["X"] = x
    return out


def apply_rule(P: dict[str, np.ndarray], r: Rule) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (淨報酬, 持有天數)；資料不夠判定結果的交易為 NaN。"""
    O, Hh, L, C = P["O"], P["H"], P["L"], P["C"]
    N = O.shape[0]
    hold = r.hold
    days = np.arange(H)[None, :]
    inwin = days < hold
    big = H + 5
    stop_hit = (L <= -r.stop) & inwin
    i_stop = np.where(stop_hit.any(1), stop_hit.argmax(1), big)
    if r.take:
        take_hit = (Hh >= r.take) & inwin
        i_take = np.where(take_hit.any(1), take_hit.argmax(1), big)
    else:
        i_take = np.full(N, big)
    if r.ma5_exit:
        # 第 i 天收盤站上 5 日線 → 第 i+1 天開盤出（第 0 天收盤也算）
        xh = P["X"] & (days < hold - 1)
        i_x = np.where(xh.any(1), xh.argmax(1) + 1, big)
    else:
        i_x = np.full(N, big)
    rows = np.arange(N)
    ret = np.full(N, np.nan)
    held = np.full(N, np.nan)
    # 到期：第 hold-1 天收盤
    i_end = np.full(N, hold - 1)
    first = np.minimum.reduce([i_stop, i_take, i_x, i_end])
    first_c = np.minimum(first, H - 1)
    o_at = O[rows, first_c]
    # 同一天：開盤出場（站上5日線隔天開盤）最先，其次停損，再來停利，最後到期收盤
    px = np.where(first == i_x, o_at,
         np.where(first == i_stop, np.minimum(o_at, -r.stop),
         np.where(first == i_take, np.maximum(o_at, r.take if r.take else 0), C[rows, first_c])))
    ok = ~np.isnan(px)
    cost = np.where(first == 0, COST_DAYTRADE, COST)
    ret[ok] = px[ok] - cost[ok]
    held[ok] = first[ok] + 1
    return ret, held


def stats(r: np.ndarray, held: np.ndarray | None = None) -> dict:
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return {"交易數": 0}
    w, l = r[r > 0], r[r <= 0]
    out = {
        "交易數": int(len(r)), "勝率": float((r > 0).mean()), "平均淨報酬": float(r.mean()),
        "中位數": float(np.median(r)), "平均賺": float(w.mean()) if len(w) else 0.0,
        "平均賠": float(l.mean()) if len(l) else 0.0,
        "賺賠比": float(w.mean() / -l.mean()) if len(w) and len(l) and l.mean() < 0 else np.nan,
        "獲利因子": float(w.sum() / -l.sum()) if len(l) and l.sum() < 0 else np.nan,
        "最差一筆": float(r.min()),
    }
    if held is not None:
        h = held[~np.isnan(held)]
        out["平均持有天數"] = float(h.mean()) if len(h) else np.nan
    return out


def portfolio(trades: pd.DataFrame, dates: pd.DatetimeIndex, closes: np.ndarray,
              max_pos: int = 10) -> pd.Series:
    """簡單組合：每筆用當時權益的 1/max_pos，最多同時 max_pos 檔，同一天訊號依流動性排序先進。
    trades 欄位：entry_date, sid, ret, held, path_id。closes[path_id] = 該筆每日收盤相對進場價（含 NaN）。
    逐日盯市計算權益（已扣成本：出場當天扣）。回傳每日權益曲線（起始 1.0）。"""
    trades = trades.sort_values(["entry_date", "value20"], ascending=[True, False])
    by_day = {d: g for d, g in trades.groupby("entry_date")}
    cash, eq = 1.0, []
    open_pos = []          # [alloc, path_id, day_k, held, ret, sid]
    for t in dates:
        # 進場（以前一日權益計）
        if t in by_day:
            equity_prev = eq[-1] if eq else 1.0
            held_sids = {p[5] for p in open_pos}
            for _, tr in by_day[t].iterrows():
                if len(open_pos) >= max_pos or tr["sid"] in held_sids:
                    continue
                alloc = min(equity_prev / max_pos, cash)
                if alloc <= 1e-9:
                    break
                cash -= alloc
                open_pos.append([alloc, tr["path_id"], 0, int(tr["held"]), float(tr["ret"]), tr["sid"]])
                held_sids.add(tr["sid"])
        val = 0.0
        still = []
        for p in open_pos:
            alloc, pid, k, held, ret, sid = p
            if k + 1 >= held:                     # 今天出場
                cash += alloc * (1 + ret)
            else:
                c = closes[pid][k]
                val += alloc * (1 + (0.0 if np.isnan(c) else c))
                p[2] = k + 1
                still.append(p)
        open_pos = still
        eq.append(cash + val)
    return pd.Series(eq, index=dates)


def curve_stats(eq: pd.Series) -> dict:
    if len(eq) < 2:
        return {}
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 and eq.iloc[-1] > 0 else np.nan
    mdd = float((eq / eq.cummax() - 1).min())
    return {"年化報酬": float(cagr), "最大回撤": mdd, "總報酬": float(eq.iloc[-1] - 1)}
