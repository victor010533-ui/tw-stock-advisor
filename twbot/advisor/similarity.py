"""相似情境回測：找出歷史上和「今天」技術、籌碼、財報條件最像的時點，統計之後的走勢。

做法
1. 用 features.compute_features 算出每天的特徵（只用當天以前資料）。
2. 以該股自己的歷史做穩健標準化（中位數 / IQR），計算今天與每個歷史日的加權距離。
3. 取最近的 k 個時點，並「去群聚」：選中一天後，前後 cluster_gap 個交易日不再選，避免同一段行情重複計算。
   也可以改成「同訊號」模式：只在歷史上出現同一個掃盤訊號的日子裡挑。
4. 每個相似時點都假設「隔天開盤進場」，計算之後 1~60 日的報酬路徑（扣交易成本）、最大有利/不利波動。
5. 出場規則格點（停損 × 停利 × 最長持有）逐一模擬，挑期望報酬最高、且樣本數足夠的規則當作「建議出場」。

注意：樣本少、或規則格點多時容易過度擬合；報告會一併列出樣本數，數字是歷史統計，不是保證。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import DEFAULT_WEIGHTS

ROUND_TRIP_COST = 0.001425 * 2 + 0.003 + 0.002   # 手續費×2 + 證交稅 + 雙邊滑價（約 0.785%）
HORIZONS = (5, 10, 20, 40, 60)
STOP_GRID = (0.05, 0.07, 0.10)
TAKE_GRID = (0.08, 0.12, 0.20, None)
HOLD_GRID = (5, 10, 20, 40, 60)


@dataclass
class ExitRule:
    stop: float
    take: float | None
    max_hold: int

    def label(self) -> str:
        t = f"停利 {self.take:.0%}" if self.take else "不設停利"
        return f"停損 {self.stop:.0%}、{t}、最長 {self.max_hold} 日"


@dataclass
class SimilarityResult:
    stock_id: str
    asof: pd.Timestamp
    mode: str
    analogs: pd.DataFrame                    # 每個相似時點：日期、距離、各期報酬、MFE/MAE、規則出場結果
    horizon_stats: pd.DataFrame              # 各持有天數的勝率、平均、中位數、P10/P90
    best_rule: dict | None                   # 最佳出場規則與其統計
    rule_table: pd.DataFrame                 # 所有規則格點的統計
    best_hold_days: int | None               # 平均報酬曲線（平滑後）最高點
    features_used: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.analogs)


def _robust_scale(x: pd.DataFrame) -> pd.DataFrame:
    med = x.median()
    iqr = (x.quantile(0.75) - x.quantile(0.25)).replace(0, np.nan)
    return (x - med) / iqr.fillna(x.std()).replace(0, 1.0)


def find_analogs(features: pd.DataFrame, asof: pd.Timestamp, k: int = 40, cluster_gap: int = 10,
                 min_forward: int = 20, weights: dict | None = None,
                 candidate_mask: pd.Series | None = None) -> pd.DataFrame:
    """回傳 DataFrame(index=歷史日期, distance)。只挑「之後至少還有 min_forward 天資料、且不與 asof 重疊」的日子。"""
    weights = weights or DEFAULT_WEIGHTS
    cols = [c for c in weights if c in features.columns and features[c].notna().sum() > 100]
    if asof not in features.index:
        raise ValueError(f"{asof.date()} 不在資料中")
    X = features[cols]
    cols = [c for c in cols if pd.notna(X.loc[asof, c])]
    if not cols:
        return pd.DataFrame(columns=["distance"])
    Z = _robust_scale(X[cols]).clip(-4, 4)
    w = np.array([weights[c] for c in cols])
    today = Z.loc[asof].to_numpy()
    pos_asof = features.index.get_loc(asof)
    last_ok = pos_asof - min_forward              # 未來報酬窗不能和今天重疊
    hist = Z.iloc[:max(last_ok, 0)].dropna()
    if candidate_mask is not None:
        hist = hist[candidate_mask.reindex(hist.index).fillna(False).astype(bool)]
    if hist.empty:
        return pd.DataFrame(columns=["distance"])
    d = np.sqrt((((hist.to_numpy() - today) ** 2) * w).sum(axis=1) / w.sum())
    order = np.argsort(d)
    pos = features.index.get_indexer(hist.index)
    picked, taken = [], np.zeros(len(features), dtype=bool)
    for i in order:
        p = pos[i]
        if taken[max(p - cluster_gap, 0):p + cluster_gap + 1].any():
            continue
        picked.append((hist.index[i], float(d[i])))
        taken[p] = True
        if len(picked) >= k:
            break
    out = pd.DataFrame(picked, columns=["date", "distance"]).set_index("date")
    out.attrs["features"] = cols
    return out


def forward_paths(df: pd.DataFrame, dates: pd.Index, max_h: int = 60) -> dict[pd.Timestamp, pd.DataFrame]:
    """每個訊號日 → 隔日開盤進場後 max_h 天的 open/high/low/close（相對進場價）。"""
    out = {}
    idx = df.index
    for d in dates:
        p = idx.get_loc(d)
        seg = df.iloc[p + 1:p + 1 + max_h]
        if len(seg) == 0:
            continue
        entry = seg["open"].iloc[0]
        out[d] = (seg[["open", "high", "low", "close"]] / entry - 1).reset_index(drop=True)
    return out


def simulate_rule(path: pd.DataFrame, rule: ExitRule) -> tuple[float, int, str]:
    """單一路徑套用出場規則（收盤前觸價即出場；同日同時碰停損停利時保守假設先停損）。回傳(淨報酬, 持有天數, 原因)。"""
    n = min(rule.max_hold, len(path))
    for i in range(n):
        o, h, l = path["open"].iat[i], path["high"].iat[i], path["low"].iat[i]
        if l <= -rule.stop:
            px = min(o, -rule.stop) if i > 0 else -rule.stop
            return px - ROUND_TRIP_COST, i + 1, "停損"
        if rule.take and h >= rule.take:
            px = max(o, rule.take) if i > 0 else rule.take
            return px - ROUND_TRIP_COST, i + 1, "停利"
    return path["close"].iat[n - 1] - ROUND_TRIP_COST, n, "到期"


def _stats(r: pd.Series) -> dict:
    r = r.dropna()
    if r.empty:
        return {"樣本": 0}
    wins, losses = r[r > 0], r[r <= 0]
    return {
        "樣本": int(len(r)), "勝率": float((r > 0).mean()), "平均報酬": float(r.mean()),
        "中位數": float(r.median()), "P10": float(r.quantile(0.1)), "P90": float(r.quantile(0.9)),
        "平均獲利": float(wins.mean()) if len(wins) else 0.0,
        "平均虧損": float(losses.mean()) if len(losses) else 0.0,
        "賺賠比": float(wins.mean() / -losses.mean()) if len(wins) and len(losses) and losses.mean() < 0 else np.nan,
    }


def analyze(df: pd.DataFrame, features: pd.DataFrame, asof: pd.Timestamp | None = None,
            stock_id: str = "", k: int = 40, mode: str = "knn", signal_mask: pd.Series | None = None,
            min_samples: int = 12, cluster_gap: int = 10, hold_grid: tuple = HOLD_GRID) -> SimilarityResult:
    """mode='knn'：最相似的 k 個時點；mode='signal'：歷史上同訊號的時點（依相似度排序取前 k）。"""
    asof = asof or features.index[-1]
    mask = signal_mask if mode == "signal" else None
    an = find_analogs(features, asof, k=k, cluster_gap=cluster_gap, candidate_mask=mask)
    paths = forward_paths(df, an.index)
    rows = []
    for d, p in paths.items():
        row = {"date": d, "distance": an.loc[d, "distance"]}
        for h in HORIZONS:
            row[f"r{h}"] = p["close"].iat[h - 1] - ROUND_TRIP_COST if len(p) >= h else np.nan
        w20 = p.iloc[:20]
        row["MFE20"], row["MAE20"] = float(w20["high"].max()), float(w20["low"].min())
        rows.append(row)
    analogs = pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame(
        columns=["distance", *[f"r{h}" for h in HORIZONS], "MFE20", "MAE20"])

    hstats = pd.DataFrame({f"持有{h}日": _stats(analogs[f"r{h}"]) for h in HORIZONS}).T if len(analogs) else pd.DataFrame()

    # 平均報酬曲線 → 最佳持有天數（3 日平滑）
    best_hold = None
    if len(paths) >= min_samples:
        curve = pd.DataFrame({d: p["close"] for d, p in paths.items()}).mean(axis=1).iloc[:max(hold_grid)]
        curve = curve.rolling(3, min_periods=1, center=True).mean()
        best_hold = int(curve.idxmax()) + 1

    # 出場規則格點
    rule_rows = []
    if len(paths) >= min_samples:
        for s in STOP_GRID:
            for t in TAKE_GRID:
                for hmax in hold_grid:
                    rule = ExitRule(s, t, hmax)
                    res = [simulate_rule(p, rule) for p in paths.values()]
                    r = pd.Series([x[0] for x in res])
                    st = _stats(r)
                    st.update({"停損": s, "停利": t, "最長持有": hmax, "平均持有天數": float(np.mean([x[1] for x in res])),
                               "停損比例": float(np.mean([x[2] == "停損" for x in res])),
                               "停利比例": float(np.mean([x[2] == "停利" for x in res]))})
                    rule_rows.append(st)
    rule_table = pd.DataFrame(rule_rows)
    best = None
    if not rule_table.empty:
        # 以「期望報酬 − 0.25×下檔 P10 風險」挑選，避免只追求高報酬而忽略大虧
        rt = rule_table.assign(_obj=rule_table["平均報酬"] + 0.25 * rule_table["P10"].clip(upper=0))
        best_row = rt.loc[rt["_obj"].idxmax()].drop("_obj")
        best = best_row.to_dict()
        best["說明"] = ExitRule(best["停損"], best["停利"] if pd.notna(best["停利"]) else None,
                              int(best["最長持有"])).label()
    return SimilarityResult(stock_id, asof, mode, analogs, hstats, best, rule_table, best_hold,
                            an.attrs.get("features", []))


def summarize_text(res: SimilarityResult, horizon: int = 20) -> str:
    if res.n == 0:
        return "歷史上找不到足夠的相似情境"
    hs = res.horizon_stats.loc[f"持有{horizon}日"] if f"持有{horizon}日" in res.horizon_stats.index else None
    parts = [f"相似情境 {res.n} 次"]
    if hs is not None and hs.get("樣本", 0):
        parts.append(f"持有 {horizon} 日勝率 {hs['勝率']:.0%}、平均 {hs['平均報酬']:+.1%}（P10 {hs['P10']:+.1%}／P90 {hs['P90']:+.1%}）")
    if res.best_rule:
        b = res.best_rule
        parts.append(f"最佳出場：{b['說明']} → 勝率 {b['勝率']:.0%}、平均 {b['平均報酬']:+.1%}、平均持有 {b['平均持有天數']:.0f} 日")
    if res.best_hold_days:
        parts.append(f"平均報酬高點約在第 {res.best_hold_days} 日")
    return "；".join(parts)
