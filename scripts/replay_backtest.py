"""歷史重播回測：假設今年每天收盤後都有這套系統，照它當天給的名單、進場區間、停損、目標下單，
一年下來的勝率與盈虧。

不偷看未來的做法：
- 每一天只用「那天收盤以前」的全市場行情、個股歷史、加權指數。
- 季報用法定公布期限（Q1→5/15、Q2→8/14、Q3→11/14、年報→隔年 3/31）之後才算知道；月營收用公布日。
- 相似情境只拿「未來報酬窗在那天之前就結束」的歷史時點。
- 處置股、注意股、除權息預告、全市場月營收這些只有「今天版本」的資料，回測時不用（會在報告註明）。
- 進出場照復盤規則模擬（隔天起 3 天內跌到進場上緣才買、碰停損／目標出場、持有到期收盤出），已扣交易成本。

FinMind 每小時 600 次的限制：用完會自動等，跑不完會存進度，下次執行接著跑（--time-budget 控制單次時間）。

用法：
    python scripts/replay_backtest.py --start 2026-01-02
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twbot.advisor import pipeline, replay, reviewer  # noqa: E402
from twbot.data.finmind import FinMindClient  # noqa: E402
from twbot.market.exchange import Exchange  # noqa: E402
from twbot.market.store import MarketStore  # noqa: E402

TPE = ZoneInfo("Asia/Taipei")
HOURLY_CAP = 420   # FinMind 每小時 600 次，回測最多用 420，留給每日機器人
FUND_DS = {"TaiwanStockMonthRevenue", "TaiwanStockFinancialStatements", "TaiwanStockBalanceSheet",
           "TaiwanStockCashFlowsStatement"}
TREND_W, REBOUND_W, MAX_POS = 0.10, 0.05, 10   # 每筆資金比例（錯殺部位減半）、最多同時持有檔數


class PITClient(FinMindClient):
    """每個資料集每檔只抓一次「到回測最後一天」的完整資料，之後依每次呼叫的日期切片回傳（不會給到未來）。
    額度用完（402）就等 10 分鐘再試；自己限速，留額度給每天的機器人。"""

    def __init__(self, *a, final: str, **k):
        super().__init__(*a, **k)
        self.final = final
        self._mem: dict[tuple[str, str], pd.DataFrame] = {}
        self._stamps: list[float] = []
        self.wait_on_402 = 12

    def fetch(self, dataset, stock_id, start, end, use_cache=True, sparse=False, max_age_days=None):
        key = (dataset, stock_id)
        if key not in self._mem:
            df = super().fetch(dataset, stock_id, "2012-01-01", self.final, use_cache, sparse,
                               max_age_days=None if sparse else 45)
            if dataset in FUND_DS and df is not None and not df.empty and str(df["date"].min()) > "2022-12-31":
                df = self._request(dataset, stock_id, "2021-01-01", self.final)   # 每日機器人只抓近 3 年，回測要更早
                path = self._cache_path(dataset, stock_id)
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(path, index=False)
            self._mem[key] = df
        df = self._mem[key]
        if df is None or df.empty or "date" not in df.columns:
            return df if df is not None else pd.DataFrame()
        d = df["date"].astype(str)
        return df[(d >= start) & (d <= end)].reset_index(drop=True)

    def _request(self, dataset, stock_id, start, end):
        """讓出額度給每天的機器人：每小時最多 HOURLY_CAP 次，台灣時間 20:50～22:40 暫停（晚上 21:30 那支要用）。"""
        while True:
            now = datetime.now(TPE)
            hm = now.hour * 60 + now.minute
            if 20 * 60 + 50 <= hm < 22 * 60 + 40:
                print(f"  {now:%H:%M} 讓每日機器人先跑，回測暫停到 22:40", flush=True)
                time.sleep((22 * 60 + 40 - hm) * 60)
                continue
            cut = time.time() - 3600
            self._stamps = [t for t in self._stamps if t > cut]
            if len(self._stamps) >= HOURLY_CAP:
                time.sleep(max(5.0, self._stamps[0] - cut + 1))
                continue
            break
        self._stamps.append(time.time())
        return super()._request(dataset, stock_id, start, end)


def parse_args():
    p = argparse.ArgumentParser(description="歷史重播回測")
    p.add_argument("--start", default="2026-01-02")
    p.add_argument("--end", default=None, help="預設資料最新一天")
    p.add_argument("--history-from", default="2025-08-01", help="全市場資料最早要補到哪天（掃盤要看前 90 天）")
    p.add_argument("--deep", type=int, default=12)
    p.add_argument("--rebound-deep", type=int, default=6)
    p.add_argument("--time-budget", type=float, default=320, help="單次最多跑幾分鐘，超過就存進度")
    p.add_argument("--store-dir", default=str(ROOT / "data_store"))
    p.add_argument("--cache-dir", default=str(ROOT / "data_cache"))
    p.add_argument("--out", default=str(ROOT / "reports" / "backtest"))
    p.add_argument("--skip-update", action="store_true")
    p.add_argument("--report-only", action="store_true", help="不重播，只用目前已完成的名單出中途報告（寫到 interim/）")
    return p.parse_args()


def fill_store(store: MarketStore, ex: Exchange, start: date, end: date):
    hol = store._holidays()
    have = set(store.dates())
    todo = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    todo = [d for d in todo if d.weekday() < 5 and d not in have and d not in hol]
    print(f"全市場資料要補 {len(todo)} 天", flush=True)
    for i, d in enumerate(todo, 1):
        df = store.fetch_day(ex, d)
        if i % 10 == 0 or i == len(todo):
            print(f"  [{i}/{len(todo)}] {d} {'休市' if df is None else len(df)}", flush=True)


def slice_panel(full: dict, asof: pd.Timestamp, n: int = 90) -> dict:
    out = {k: v.loc[:asof].iloc[-n:] for k, v in full.items() if k != "_meta"}
    out["_meta"] = full["_meta"]
    return out


def pick_rows(day, regime_label: str) -> list[dict]:
    rows = []
    for p in day.chosen + day.rb_chosen:
        rows.append({"date": f"{pd.Timestamp(day.asof):%Y-%m-%d}", "stock_id": p.stock_id, "name": p.name, "total": p.total,
                     "close": p.close, "buy_low": p.buy_low, "buy_high": p.buy_high, "stop": p.stop, "target": p.target,
                     "hold_days": p.hold_days, "signals": p.signals, "regime": regime_label, "kind": p.kind,
                     "tech": p.tech, "fund": p.fund, "hist": p.hist})
    return rows


def portfolio(trades: pd.DataFrame, close: pd.DataFrame, start: pd.Timestamp) -> tuple[pd.Series, int]:
    """資金曲線：每筆用當時淨值的 10%（錯殺 5%）買進，最多同時 10 檔，滿了就跳過。"""
    t = trades[(trades["entry_date"] != "") & (trades["status"] != "已持有，不重複買")].copy()
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    t["exit_date"] = pd.to_datetime(t["exit_date"].replace("", np.nan))
    t = t.sort_values(["entry_date", "total"], ascending=[True, False])
    days = close.index[close.index >= start]
    cash, eq, pos, skipped = 1.0, {}, [], 0
    by_entry = {d: g for d, g in t.groupby("entry_date")}
    cost_half = replay.ROUND_TRIP_COST / 2
    prev_eq = 1.0
    for d in days:
        # 出場
        keep = []
        for ps in pos:
            if pd.notna(ps["exit_date"]) and ps["exit_date"] <= d:
                cash += ps["shares"] * ps["exit"] * (1 - cost_half)
            else:
                keep.append(ps)
        pos = keep
        # 進場
        for _, r in by_entry.get(d, pd.DataFrame()).iterrows():
            if len(pos) >= MAX_POS:
                skipped += 1
                continue
            amt = min(cash, prev_eq * (REBOUND_W if r["kind"] == "rebound" else TREND_W))
            if amt <= 0:
                skipped += 1
                continue
            cash -= amt
            pos.append({"sid": r["stock_id"], "shares": amt * (1 - cost_half) / r["entry"],
                        "exit_date": r["exit_date"], "exit": r["exit"]})
        val = cash
        for ps in pos:
            px = close.at[d, ps["sid"]] if ps["sid"] in close.columns and pd.notna(close.at[d, ps["sid"]]) else np.nan
            val += ps["shares"] * (px if pd.notna(px) else 0)
        eq[d] = val
        prev_eq = val
    return pd.Series(eq), skipped


def stats_block(t: pd.DataFrame) -> dict:
    c = t[t["status"].str.endswith("出場")]
    if c.empty:
        return {"筆數": 0}
    r = c["ret"]
    w, l = r[r > 0], r[r <= 0]
    return {"筆數": len(c), "勝率": (r > 0).mean(), "平均": r.mean(), "中位數": r.median(), "最好": r.max(), "最差": r.min(),
            "賺賠比": (w.mean() / -l.mean()) if len(w) and len(l) and l.mean() < 0 else np.nan,
            "平均持有": c["days"].mean()}


def fmt(s: dict) -> str:
    if not s.get("筆數"):
        return "0 筆"
    return (f"{s['筆數']} 筆，勝率 {s['勝率']:.0%}，每筆平均 {s['平均']:+.2%}（中位數 {s['中位數']:+.2%}），"
            f"賺賠比 {s['賺賠比']:.2f}，平均持有 {s['平均持有']:.1f} 天，最好 {s['最好']:+.1%}、最差 {s['最差']:+.1%}")


def report(picks: pd.DataFrame, full: dict, store: MarketStore, start: pd.Timestamp, end: pd.Timestamp, out: Path,
           n_days: int) -> str:
    bars_all = {k: full[k] for k in ["open", "high", "low", "close"]}
    trades = []
    for _, p in picks.iterrows():
        sid = p["stock_id"]
        if sid not in bars_all["close"].columns:
            continue
        bars = pd.DataFrame({k: v[sid] for k, v in bars_all.items()}).loc[:end]
        t = replay.simulate(p, bars)
        d = t.__dict__.copy()
        d.update(total=p["total"], regime=p["regime"], buy_high=p["buy_high"], stop=p["stop"], target=p["target"])
        trades.append(d)
    T = pd.DataFrame(trades).sort_values(["date", "total"], ascending=[True, False]).reset_index(drop=True)
    # 同一檔還抱著的時候又被推薦：實際上不會再買一次，標成「已持有」不算交易
    held_until: dict[str, str] = {}
    for i, r in T.iterrows():
        if r["entry_date"] and r["stock_id"] in held_until and r["entry_date"] <= held_until[r["stock_id"]]:
            T.loc[i, ["status", "ret"]] = ["已持有，不重複買", np.nan]
            continue
        if r["entry_date"]:
            held_until[r["stock_id"]] = r["exit_date"] or "9999"
    T.to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")
    eq, skipped = portfolio(T, full["close"], start)
    eq.to_csv(out / "equity.csv", header=["equity"], encoding="utf-8-sig")
    dd = (eq / eq.cummax() - 1).min() if len(eq) else np.nan
    idx = store.index_series()
    idx = idx[(idx.index >= start) & (idx.index <= end)]
    bm = idx.iloc[-1] / idx.iloc[0] - 1 if len(idx) > 1 else np.nan
    e50 = full["close"]["0050"].loc[start:end].dropna() if "0050" in full["close"] else pd.Series(dtype=float)
    r50 = e50.iloc[-1] / e50.iloc[0] - 1 if len(e50) > 1 else np.nan

    allc = stats_block(T)
    L = [f"# 歷史重播回測 {start:%Y-%m-%d} ～ {end:%Y-%m-%d}", "",
         f"重播 {n_days} 個交易日；系統一共給出 {len(T)} 筆名單（順勢 {int((T['kind'] == 'trend').sum())}、錯殺 {int((T['kind'] == 'rebound').sum())}）。", "",
         "## 結論", "",
         f"- **組合報酬：{eq.iloc[-1] - 1:+.1%}**（每筆 10%、錯殺 5% 資金，最多同時 {MAX_POS} 檔；最大回撤 {dd:.1%}；因部位滿了跳過 {skipped} 筆）" if len(eq) else "- 組合：無資料",
         f"- 同期加權指數 {bm:+.1%}（不含股息）、0050 {r50:+.1%}（原始股價，不含配息）",
         f"- 已出場交易：{fmt(allc)}", "",
         "## 名單後來怎麼了", ""]
    for k, v in T["status"].value_counts().items():
        L.append(f"- {k}：{v} 筆")
    L += ["", "## 分類", ""]
    for kind, name in [("trend", "順勢觀察股"), ("rebound", "錯殺反彈")]:
        L.append(f"- {name}：{fmt(stats_block(T[T['kind'] == kind]))}")
    for reg in ["多頭", "盤整", "空頭"]:
        L.append(f"- 推薦當天大盤{reg}：{fmt(stats_block(T[T['regime'] == reg]))}")
    L += ["", "## 每月（依出場月份）", "", "| 月份 | 筆數 | 勝率 | 平均 | 合計 |", "|---|---|---|---|---|"]
    c = T[T["status"].str.endswith("出場")].copy()
    if len(c):
        c["m"] = c["exit_date"].str[:7]
        for m, g in c.groupby("m"):
            L.append(f"| {m} | {len(g)} | {(g['ret'] > 0).mean():.0%} | {g['ret'].mean():+.2%} | {g['ret'].sum():+.1%} |")
    if len(c):
        L += ["", "## 賺最多／賠最多", "", "| 推薦日 | 股票 | 類型 | 結果 | 進 | 出 | 報酬 |", "|---|---|---|---|---|---|---|"]
        top = c.nlargest(5, "ret")
        for _, r in pd.concat([top, c.drop(top.index).nsmallest(5, "ret")]).iterrows():
            L.append(f"| {r['date']} | {r['stock_id']} {r['name']} | {'錯殺' if r['kind'] == 'rebound' else '順勢'} | {r['status']} | "
                     f"{r['entry']:.2f} | {r['exit']:.2f} | {r['ret']:+.1%} |")
    L += ["", "## 限制", "",
          "- 處置股、注意股、除權息預告、全市場月營收只有最新版本，回測當天拿不到，所以沒用（實際系統會多排除一些處置股、多一個「營收成長」掃盤訊號）。",
          "- 新聞不影響選股，回測沒用。",
          "- 成交用日線推估：同一天碰到停損和目標一律算停損；除權息當天股價下跌可能被誤判為碰停損。",
          "- 季報用法定最晚公布日，實際上很多公司更早公布，所以回測拿到財報的時間偏保守。", ""]
    txt = "\n".join(L)
    (out / "README.md").write_text(txt, encoding="utf-8")
    return txt


def main():
    a = parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    picks_path = out / "picks.csv"
    store, ex = MarketStore(a.store_dir), Exchange()

    if not a.skip_update:
        fill_store(store, ex, pd.Timestamp(a.history_from).date(), pd.Timestamp(a.end).date() if a.end else date.today())
    ds = [d for d in store.dates() if d >= pd.Timestamp(a.history_from).date()]
    full = store.panel(len(store.dates()))
    full = {k: (v.loc[v.index >= pd.Timestamp(a.history_from)] if k != "_meta" else v) for k, v in full.items()}
    end = pd.Timestamp(a.end) if a.end else full["close"].index[-1]
    start = pd.Timestamp(a.start)
    days = [d for d in full["close"].index if start <= d <= end]
    print(f"全市場資料 {ds[0]}～{ds[-1]}，重播 {len(days)} 個交易日", flush=True)

    if a.report_only:
        picks = pd.read_csv(picks_path, dtype={"stock_id": str})
        st = json.loads(state_path.read_text())["done"]
        sub = out / "interim"
        sub.mkdir(parents=True, exist_ok=True)
        txt = report(picks, full, store, start, end, sub, len(st))
        txt = txt.replace("# 歷史重播回測", f"# 歷史重播回測【中途結果：名單只到 {max(st)}】", 1)
        (sub / "README.md").write_text(txt, encoding="utf-8")
        print(txt)
        return
    client = PITClient(a.cache_dir, final=f"{end:%Y-%m-%d}")
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": []}
    done = set(state["done"])
    picks = pd.read_csv(picks_path, dtype={"stock_id": str}) if picks_path.exists() else pd.DataFrame()
    idx = store.index_series()

    for d in days:
        key = f"{d:%Y-%m-%d}"
        if key in done:
            continue
        if (time.time() - t0) / 60 > a.time_budget:
            print(f"時間到，已完成 {len(done)}/{len(days)} 天，下次接著跑", flush=True)
            (out / "UNFINISHED").write_text(f"{len(done)}/{len(days)}\n")
            return
        panel = slice_panel(full, d)
        mkt = reviewer.market_close(client, key)
        if mkt.empty:
            mkt = idx
        reviewer._MARKET_CACHE.clear()
        day = pipeline.run_day(client, panel, d.date(), mkt, pd.DataFrame(), set(), set(), pd.DataFrame(),
                               deep=a.deep, rebound_deep=a.rebound_deep, log=lambda *_: None)
        rows = pick_rows(day, day.regime.label)
        if rows:
            picks = pd.concat([picks, pd.DataFrame(rows)], ignore_index=True)
        picks.to_csv(picks_path, index=False, encoding="utf-8-sig")
        done.add(key)
        state["done"] = sorted(done)
        state_path.write_text(json.dumps(state))
        names = "、".join(f"{r['name']}({'錯殺' if r['kind'] == 'rebound' else '順勢'})" for r in rows) or "無"
        print(f"{key} {day.regime.label}｜{names}｜FinMind {client.n_requests} 次｜{(time.time() - t0) / 60:.0f} 分", flush=True)

    (out / "UNFINISHED").unlink(missing_ok=True)
    if picks.empty:
        print("整段期間沒有任何推薦")
        return
    print(report(picks, full, store, start, end, out, len(days)))


if __name__ == "__main__":
    main()
