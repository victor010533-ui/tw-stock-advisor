"""觀望名單：差一點達標的股票留在名單上追蹤（最多 15 個交易日），每天更新分數、價格與「還差什麼」。

檔案：history/watchlist.csv（跟推薦紀錄一樣 commit 回 repo，跨天保存）。
進名單：順勢候選總分 ≥ 門檻 − 10，或錯殺反彈候選 ≥ 50 但還沒止跌。
出名單：升級為觀察股、超過 15 個交易日、收盤跌破加入時的停損價、或當天沒再被選為候選且已滿 5 天。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .analyst import Pick
from .regime import REGIMES, Regime

COLS = ["stock_id", "name", "kind", "added", "added_close", "stop", "last_date", "last_close",
        "last_score", "best_score", "days", "missing"]
MAX_DAYS, MIN_STAY = 15, 5


def load(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, dtype={"stock_id": str})
        for c in COLS:
            if c not in df:
                df[c] = None
        return df[COLS]
    return pd.DataFrame(columns=COLS)


def missing_reason(p: Pick, regime: Regime) -> str:
    if p.kind == "rebound":
        if "止跌" not in p.signals and "回補" not in p.signals:
            return "超跌但還沒出現止跌紅K或法人回補"
        return "已達標但當天名額已滿（最多 3 檔）" if p.total >= 60 else f"反彈分數 {p.total:.1f}，未達 60"
    need = []
    normal = REGIMES["盤整"]["min_score"]
    if regime.label == "空頭" and p.total >= normal:
        need.append("分數已達盤整門檻，大盤空頭才沒入選")
    elif regime.label != "多頭" and p.total >= REGIMES["多頭"]["min_score"]:
        need.append("分數已達多頭門檻，等大盤轉強")
    if p.fund < 50:
        need.append("財報偏弱")
    if p.hist < 50:
        need.append("歷史相似情境勝率不佳")
    if p.tech < 40:
        need.append("技術訊號不夠強")
    for f in p.risk_flags:
        if "乖離" in f:
            need.append("乖離過大，等拉回")
    if p.total >= regime.min_score:
        need.insert(0, f"已達標但當天名額已滿（最多 {regime.max_picks} 檔）")
    return "；".join(need) or f"總分 {p.total:.0f}，差門檻 {regime.min_score - p.total:.0f} 分"


def update(wl: pd.DataFrame, asof, regime: Regime, chosen: list[Pick], rest: list[Pick],
           rebound_chosen: list[Pick], rebound_rest: list[Pick]) -> tuple[pd.DataFrame, list[dict]]:
    """回傳(新名單, 今日變動紀錄)。"""
    day = str(asof)
    events = []
    promoted = {p.stock_id for p in chosen + rebound_chosen}
    today = {p.stock_id: p for p in rest + rebound_rest}
    keep, removed = [], set()
    for _, r in wl.iterrows():
        sid = r["stock_id"]
        days = int(r["days"] or 0) + (1 if r["last_date"] != day else 0)
        if sid in promoted:
            events.append({"stock_id": sid, "name": r["name"], "event": "升級為觀察股"})
            continue
        p = today.get(sid)
        if p is not None:
            r["last_close"], r["last_score"] = p.close, p.total
            r["best_score"] = max(float(r["best_score"] or 0), p.total)
            r["missing"] = missing_reason(p, regime)
        if pd.notna(r["stop"]) and pd.notna(r["last_close"]) and float(r["last_close"]) < float(r["stop"]):
            events.append({"stock_id": sid, "name": r["name"], "event": "跌破停損價，移出"})
            removed.add(sid)
            continue
        if days > MAX_DAYS or (p is None and days >= MIN_STAY):
            events.append({"stock_id": sid, "name": r["name"], "event": f"追蹤 {days} 天未達標，移出"})
            continue
        r["days"], r["last_date"] = days, day
        keep.append(r.to_dict())
    have = {k["stock_id"] for k in keep}
    for p in rest + rebound_rest:
        if p.stock_id in have or p.stock_id in promoted or p.stock_id in removed:
            continue
        ok = (p.kind == "trend" and p.total >= regime.min_score - 10) or (p.kind == "rebound" and p.total >= 50)
        if not ok:
            continue
        keep.append({"stock_id": p.stock_id, "name": p.name, "kind": p.kind, "added": day, "added_close": p.close,
                     "stop": p.stop, "last_date": day, "last_close": p.close, "last_score": p.total,
                     "best_score": p.total, "days": 1, "missing": missing_reason(p, regime)})
        events.append({"stock_id": p.stock_id, "name": p.name, "event": "加入觀望名單"})
    out = pd.DataFrame(keep, columns=COLS)
    out = out.sort_values("last_score", ascending=False).head(20).reset_index(drop=True)
    return out, events


def save(wl: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    wl.to_csv(path, index=False, encoding="utf-8-sig")


def markdown(wl: pd.DataFrame, events: list[dict]) -> list[str]:
    L = ["## 👀 觀望名單（差一點達標，持續追蹤）", ""]
    if wl.empty:
        L += ["目前沒有。", ""]
    else:
        L += ["| 代號 | 名稱 | 類型 | 加入日 | 加入價 | 現價 | 漲跌 | 最新分數 | 天數 | 還差什麼 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in wl.iterrows():
            chg = float(r["last_close"]) / float(r["added_close"]) - 1 if r["added_close"] else 0
            kind = "反彈" if r["kind"] == "rebound" else "順勢"
            L.append(f"| {r['stock_id']} | {r['name']} | {kind} | {r['added']} | {float(r['added_close']):.2f} | "
                     f"{float(r['last_close']):.2f} | {chg:+.1%} | {float(r['last_score']):.0f} | {int(r['days'])} | {r['missing']} |")
        L.append("")
    if events:
        L.append("今日變動：" + "；".join(f"{e['stock_id']} {e['name']} {e['event']}" for e in events))
        L.append("")
    return L
