"""策略實驗室的策略訊號。全部只用「訊號日收盤（或進場日開盤）以前」的資料。

每個策略回傳 (訊號 Series[bool], 進場方式)：
- "next_open"：訊號日收盤後決定，隔天開盤進場（大部分策略）
- "open"：當天開盤就知道條件（例如開盤跳空），當天開盤進場
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_VALUE20 = 3e7      # 近 20 日平均成交值至少 3000 萬（當時的流動性）
MIN_PRICE = 10.0


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, h, l, v = d["close"], d["high"], d["low"], d["volume"]
    for n in (5, 10, 20, 60, 200):
        d[f"ma{n}"] = c.rolling(n, min_periods=n).mean()
    d["vol20"] = v.shift(1).rolling(20, min_periods=15).mean()          # 不含今天
    d["vratio"] = v / d["vol20"]
    d["value20"] = (c * v).rolling(20, min_periods=15).mean()           # 還原價×還原量≈成交值
    d["prev_close"] = c.shift(1)
    d["prev_high"] = h.shift(1)
    d["ret1"] = c / d["prev_close"] - 1
    d["ret5"] = c / c.shift(5) - 1
    d["ret10"] = c / c.shift(10) - 1
    d["hh20"] = h.shift(1).rolling(20, min_periods=20).max()
    hh60 = h.rolling(60, min_periods=60).max()
    # 距離 60 日新高幾天
    is_high = (h >= hh60)
    grp = is_high.cumsum()
    d["days_since_h60"] = is_high.groupby(grp).cumcount().where(grp > 0)
    # RSI(2)
    diff = c.diff()
    up = diff.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    d["rsi2"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    d.loc[dn == 0, "rsi2"] = 100.0
    # 布林
    sd = c.rolling(20, min_periods=20).std()
    d["bb_up"] = d["ma20"] + 2 * sd
    d["bb_w"] = 4 * sd / d["ma20"]
    d["bb_w_q20"] = d["bb_w"].shift(1).rolling(120, min_periods=60).quantile(0.2)
    # 均線糾結程度
    mas = d[["ma5", "ma10", "ma20"]]
    d["tangle"] = (mas.max(axis=1) - mas.min(axis=1)) / c
    d["limit_up"] = (d["ret1"] >= 0.095) & (c >= h * 0.999)
    d["liquid"] = (d["value20"] >= MIN_VALUE20) & ((d["raw_close"] if "raw_close" in d else c) >= MIN_PRICE)
    # 下個交易日開盤是否一價鎖漲停（買不到）
    nxt_open, nxt_high, nxt_low = d["open"].shift(-1), d["high"].shift(-1), d["low"].shift(-1)
    d["next_locked"] = (nxt_open >= c * 1.095) & (nxt_high <= nxt_low * 1.0001)
    d["today_locked"] = (d["open"] >= d["prev_close"] * 1.095) & (h <= l * 1.0001)
    # 出場用：收盤站上 5 日線（均值回歸出場）
    d["above_ma5"] = c > d["ma5"]
    return d


# ---------------- 個股策略 ----------------

def s_breakout(d, ctx):
    return (d["close"] > d["hh20"]) & (d["vratio"] >= 1.5) & (d["close"] > d["ma60"]), "next_open"


def s_vol_spike(d, ctx):
    """爆量突破（日線版）：量 ≥ 2 倍、站上昨高與月線、收紅。"""
    return ((d["vratio"] >= 2.0) & (d["close"] > d["prev_high"]) & (d["close"] > d["ma20"])
            & (d["close"] > d["open"])), "next_open"


def s_ma_tangle(d, ctx):
    tight = (d["tangle"].shift(1) < 0.015) & (d["tangle"].shift(1).rolling(5).mean() < 0.02)
    up = d["close"] > d[["ma5", "ma10", "ma20"]].max(axis=1)
    return tight & up & (d["ret1"] > 0.02) & (d["vratio"] >= 1.5), "next_open"


def s_bb_squeeze(d, ctx):
    squeeze = d["bb_w"].shift(1) <= d["bb_w_q20"]
    return squeeze & (d["close"] > d["bb_up"]) & (d["vratio"] >= 1.5), "next_open"


def s_pullback(d, ctx):
    rising = d["ma20"] > d["ma20"].shift(5)
    near = (d["low"] <= d["ma10"] * 1.01) & (d["close"] >= d["ma20"])
    recent_high = d["days_since_h60"].between(3, 15)
    return (recent_high & rising & near & (d["vratio"] < 0.8) & (d["close"] > d["open"])), "next_open"


def s_rsi2_dip(d, ctx):
    """超跌反彈：長期多頭（站上 200 日線）中，RSI(2) < 10。"""
    return (d["close"] > d["ma200"]) & (d["rsi2"] < 10), "next_open"


def s_down3(d, ctx):
    """多頭中連跌 3 天、累積跌幅 ≥ 5%。"""
    r = d["ret1"]
    return ((r < 0) & (r.shift(1) < 0) & (r.shift(2) < 0) & (d["close"] / d["close"].shift(3) - 1 <= -0.05)
            & (d["close"] > d["ma200"])), "next_open"


def s_gap_hold(d, ctx):
    """跳空不補：開高 ≥2%、整天沒回補昨高、收紅且量增。"""
    return ((d["open"] >= d["prev_close"] * 1.02) & (d["low"] > d["prev_high"]) & (d["close"] >= d["open"])
            & (d["vratio"] >= 1.5) & ~d["limit_up"]), "next_open"


def s_gap_down_buy(d, ctx):
    """開低回補：多頭股（昨收在 60 日線上）開盤跳空下跌 ≥3%，開盤直接買。"""
    prev_up = d["prev_close"] > d["ma60"].shift(1)
    return prev_up & (d["open"] <= d["prev_close"] * 0.97), "open"


def s_limitup_next(d, ctx):
    """第一根漲停（前一天不是漲停）、帶量，隔天開盤買。"""
    return d["limit_up"] & ~d["limit_up"].shift(1, fill_value=False) & (d["vratio"] >= 1.5), "next_open"


def s_inst_follow(d, ctx):
    both = (d["foreign_net"] > 0) & (d["trust_net"] > 0)
    run3 = both & both.shift(1, fill_value=False) & both.shift(2, fill_value=False)
    return run3 & (d["close"] > d["ma20"]), "next_open"


def s_trust_window(d, ctx):
    """投信季底作帳：季底月 1~20 日，投信近 5 日買超 ≥ 成交量 5%、5 天中至少 3 天買，中小型。"""
    m, day = d.index.month, d.index.day
    in_win = pd.Series(np.isin(m, [3, 6, 9, 12]) & (day <= 20), index=d.index)
    t5 = d["trust_net"].rolling(5).sum()
    days = (d["trust_net"] > 0).rolling(5).sum()
    small = d["value20"] < 1e9
    return in_win & (t5 >= 0.05 * d["vol20"] * 5) & (days >= 3) & small & (d["close"] > d["ma20"]), "next_open"


def s_margin_clean(d, ctx):
    """融資減、股價漲：10 日融資減 ≥8%、股價漲 ≥5%、站上月線。"""
    mb = d["margin_balance"]
    chg = mb / mb.shift(10) - 1
    return (chg <= -0.08) & (mb.shift(10) >= 1000) & (d["ret10"] >= 0.05) & (d["close"] > d["ma20"]), "next_open"


# ---------------- 需要全市場資訊的策略 ----------------

def s_rotation(d, ctx):
    """族群輪動：所屬產業 5 日漲幅排前 15%，且 5 天前 20 日漲幅還在後半段（剛轉強）；個股站上月線、今天收漲、5 日漲幅落後族群平均。"""
    ind = ctx.get("industry")
    if ind is None or ctx.get("ind_ret5_rank") is None or ind not in ctx["ind_ret5_rank"]:
        return pd.Series(False, index=d.index), "next_open"
    r5 = ctx["ind_ret5_rank"][ind].reindex(d.index)
    r20_prev = ctx["ind_ret20_rank"][ind].shift(5).reindex(d.index)
    ind_ret5 = ctx["ind_ret5"][ind].reindex(d.index)
    return ((r5 >= 0.85) & (r20_prev <= 0.5) & (d["close"] > d["ma20"]) & (d["ret1"] > 0)
            & (d["ret5"] < ind_ret5)), "next_open"


def s_leader_follow(d, ctx):
    """權值股帶動：同產業成交值最大的龍頭今天漲 ≥3%，本檔漲幅 < 1.5%（還沒跟上）、站上月線。"""
    ind = ctx.get("industry")
    lead_ret = ctx.get("leader_ret1")
    if ind is None or lead_ret is None or ind not in lead_ret:
        return pd.Series(False, index=d.index), "next_open"
    is_leader = ctx["leader_id"][ind].reindex(d.index) == ctx.get("sid")
    lr = lead_ret[ind].reindex(d.index)
    return ((lr >= 0.03) & ~is_leader & d["ret1"].between(-0.01, 0.015) & (d["close"] > d["ma20"])), "next_open"


# ---------------- 組合條件（單一訊號＋籌碼/趨勢確認） ----------------

def _inst_buy(d):
    return (d["foreign_net"] > 0) & (d["trust_net"] > 0)


def s_breakout_inst(d, ctx):
    sig, m = s_breakout(d, ctx)
    return sig & _inst_buy(d), m


def s_gap_hold_inst(d, ctx):
    sig, m = s_gap_hold(d, ctx)
    return sig & ((d["foreign_net"] + d["trust_net"]) > 0), m


def s_limitup_inst(d, ctx):
    sig, m = s_limitup_next(d, ctx)
    return sig & ((d["foreign_net"] + d["trust_net"]) > 0), m


def s_gap_down_trend(d, ctx):
    """開低回補＋長多：昨收在 200 日線上、近 20 日漲幅為正。"""
    sig, m = s_gap_down_buy(d, ctx)
    prev_ok = (d["close"].shift(1) > d["ma200"].shift(1)) & (d["close"].shift(1) / d["close"].shift(21) > 1)
    return sig & prev_ok, m


def s_pullback_trust(d, ctx):
    sig, m = s_pullback(d, ctx)
    return sig & (d["trust_net"].rolling(5).sum() > 0), m


STRATEGIES = {
    "breakout": ("創高帶量突破", s_breakout),
    "vol_spike": ("爆量突破（日線版）", s_vol_spike),
    "ma_tangle": ("均線糾結突破", s_ma_tangle),
    "bb_squeeze": ("布林收縮突破", s_bb_squeeze),
    "pullback": ("強勢股拉回量縮", s_pullback),
    "rsi2_dip": ("多頭超跌反彈 RSI2", s_rsi2_dip),
    "down3": ("多頭連跌三天", s_down3),
    "gap_hold": ("跳空不補續攻", s_gap_hold),
    "gap_down_buy": ("開低回補（開盤買）", s_gap_down_buy),
    "limitup_next": ("首根漲停隔日", s_limitup_next),
    "inst_follow": ("外資投信連買", s_inst_follow),
    "trust_window": ("投信季底作帳", s_trust_window),
    "margin_clean": ("融資減價漲", s_margin_clean),
    "rotation": ("族群輪動", s_rotation),
    "leader_follow": ("權值股帶動補漲", s_leader_follow),
    "breakout_inst": ("創高帶量＋外資投信同買", s_breakout_inst),
    "gap_hold_inst": ("跳空不補＋法人買", s_gap_hold_inst),
    "limitup_inst": ("首根漲停＋法人買", s_limitup_inst),
    "gap_down_trend": ("開低回補＋長線多頭", s_gap_down_trend),
    "pullback_trust": ("強勢拉回＋投信買", s_pullback_trust),
}


def market_context(closes: pd.DataFrame, values: pd.DataFrame, industry: pd.Series) -> dict:
    """closes/values：日期 × 股票的還原收盤與 20 日均成交值。industry：股票 → 產業。"""
    ind = industry.reindex(closes.columns)
    ret1 = closes / closes.shift(1) - 1
    ret5 = closes / closes.shift(5) - 1
    ret20 = closes / closes.shift(20) - 1
    groups = {g: cols.tolist() for g, cols in ind.groupby(ind).groups.items()}
    groups = {g: c for g, c in groups.items() if len(c) >= 3}
    ind_ret5 = pd.DataFrame({g: ret5[c].mean(axis=1) for g, c in groups.items()})
    ind_ret20 = pd.DataFrame({g: ret20[c].mean(axis=1) for g, c in groups.items()})
    leader_id, leader_ret1 = {}, {}
    for g, c in groups.items():
        v = values[c].to_numpy(float)
        has = ~np.isnan(v).all(axis=1)
        j = np.nanargmax(np.where(np.isnan(v), -1.0, v), axis=1)
        ids = np.array(c, dtype=object)[j]
        leader_id[g] = pd.Series(np.where(has, ids, None), index=values.index)
        r = ret1[c].to_numpy(float)[np.arange(len(j)), j]
        leader_ret1[g] = pd.Series(np.where(has, r, np.nan), index=values.index)
    return {"ind_ret5": ind_ret5, "ind_ret5_rank": ind_ret5.rank(axis=1, pct=True),
            "ind_ret20_rank": ind_ret20.rank(axis=1, pct=True),
            "leader_id": pd.DataFrame(leader_id), "leader_ret1": pd.DataFrame(leader_ret1)}
