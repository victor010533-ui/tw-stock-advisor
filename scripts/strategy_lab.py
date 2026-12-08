"""策略實驗室：大量回測多種台股日線策略，以「勝率」為主、同時看期望值、賺賠比、最大回撤。

防止自欺的做法
- 無未來資料：訊號只用訊號日收盤（或進場日開盤）以前的資料；隔天開盤進場，開盤一價鎖漲停買不到就跳過。
- 樣本內 / 樣本外：出場規則（停損×停利×持有天數，共約 90 組）只在樣本內（預設 2022 年以前）挑，
  樣本外（2022 年起）只用挑好的那一組，報告以樣本外數字為準。
- 挑規則的標準：樣本內期望值 > +0.2%、獲利因子 ≥ 1.2 的規則中，勝率最高者（避免「高勝率但小賺大賠」）。
- 倖存者偏差：股票池是「現在」流動性前 N 名，會偏向後來變強的股票；
  所以同時算「同股票池、同出場規則、隨機日進場」的基準，策略要贏過基準才算有本事。
- 成本：手續費、證交稅、雙邊滑價都扣（約 0.785%／筆；當沖 0.635%）。

用法：
    python scripts/strategy_lab.py --universe 400 --time-budget 280
    python scripts/strategy_lab.py --offline     # 只用已下載的資料重算
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twbot.lab import sim  # noqa: E402
from twbot.lab.data import LabData, OutOfTime, load_taiex  # noqa: E402
from twbot.lab.strategies import STRATEGIES, indicators, market_context  # noqa: E402

COOLDOWN = 5
VARIANTS = {"all": "不看大盤", "mkt": "大盤在季線上才做"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="策略實驗室")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--oos", default="2022-01-01", help="樣本外起始日")
    p.add_argument("--universe", type=int, default=400)
    p.add_argument("--time-budget", type=float, default=280, help="抓資料最多幾分鐘")
    p.add_argument("--lab-dir", default=str(ROOT / "lab_cache"))
    p.add_argument("--store-dir", default=str(ROOT / "data_store"))
    p.add_argument("--out", default=str(ROOT / "reports" / "strategy_lab"))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--max-pos", type=int, default=10)
    return p.parse_args(argv)


# ---------------------------------------------------------------- 資料

def fetch_all(args, lab: LabData) -> tuple[pd.DataFrame, bool]:
    upath = Path(args.lab_dir) / "universe.csv"
    if upath.exists():
        uni = pd.read_csv(upath, dtype={"stock_id": str})
    else:
        from twbot.market.exchange import Exchange
        uni = LabData.select_universe(args.store_dir, args.universe, ex=None if args.offline else Exchange())
        uni.to_csv(upath, index=False)
    print(f"股票池 {len(uni)} 檔", flush=True)
    if args.offline:
        return uni, True
    done = True
    try:
        lab.industry_map()
        load_taiex(lab, args.start, args.end)
        for i, sid in enumerate(uni["stock_id"], 1):
            st = lab.update_stock(sid, args.start, args.end)
            if st != "skip" and (i % 20 == 0 or i == len(uni)):
                print(f"  [{i}/{len(uni)}] {sid} {st}（FinMind 已用 {lab.client.n_requests} 次）", flush=True)
    except OutOfTime:
        done = False
        print("超過時間預算，先用已抓到的資料跑，下次接著抓", flush=True)
    return uni, done


def load_all(lab: LabData, uni: pd.DataFrame) -> dict[str, pd.DataFrame]:
    data = {}
    for sid in uni["stock_id"]:
        df = lab.load(sid)
        if len(df) > 250:
            data[sid] = indicators(df)
    print(f"載入 {len(data)} 檔（偵測到除權息等調整事件 {lab.n_events} 次）", flush=True)
    return data


# ---------------------------------------------------------------- 訊號 → 路徑

def collect(data: dict, taiex: pd.Series, industry: pd.Series):
    closes = pd.DataFrame({s: d["close"] for s, d in data.items()}).sort_index()
    values = pd.DataFrame({s: d["value20"] for s, d in data.items()}).reindex(closes.index)
    ctx_all = market_context(closes, values, industry)
    tx = taiex.reindex(closes.index).ffill()
    mkt_ok = (tx > tx.rolling(60, min_periods=60).mean())

    per = {k: {"meta": [], "P": []} for k in STRATEGIES}
    base = {"meta": [], "P": []}
    for sid, d in data.items():
        ctx = dict(ctx_all, industry=industry.get(sid), sid=sid)
        mk = mkt_ok.reindex(d.index).fillna(False).to_numpy()
        n = len(d)
        liquid = d["liquid"].fillna(False).to_numpy()
        for key, (_, fn) in STRATEGIES.items():
            sig, mode = fn(d, ctx)
            sig = sig.fillna(False).to_numpy(bool)
            if mode == "open":
                ok_liq = np.r_[False, liquid[:-1]]
                locked = d["today_locked"].fillna(False).to_numpy()
                shift = 0
                mk_s = np.r_[False, mk[:-1]]
            else:
                ok_liq = liquid
                locked = d["next_locked"].fillna(False).to_numpy()
                shift = 1
                mk_s = mk
            pos = np.flatnonzero(sig & ok_liq & ~locked)
            pos = pos[pos + shift < n]
            # 冷卻：同一檔 COOLDOWN 天內只算第一個訊號
            keep, last = [], -10**9
            for p in pos:
                if p - last > COOLDOWN:
                    keep.append(p)
                    last = p
            if not keep:
                continue
            keep = np.array(keep)
            entry = keep + shift
            per[key]["P"].append(sim.build_paths(d, entry))
            per[key]["meta"].append(pd.DataFrame({
                "sid": sid, "signal_date": d.index[keep], "entry_date": d.index[entry],
                "value20": d["value20"].to_numpy()[keep], "mkt": mk_s[keep]}))
        # 基準：同股票池每 5 天隨機（固定間隔）進場一次
        bpos = np.flatnonzero(liquid & ~d["next_locked"].fillna(False).to_numpy())
        bpos = bpos[(bpos % 5 == 0) & (bpos + 1 < n) & d["ma60"].notna().to_numpy()[bpos]]
        if len(bpos):
            base["P"].append(sim.build_paths(d, bpos + 1))
            base["meta"].append(pd.DataFrame({"sid": sid, "entry_date": d.index[bpos + 1], "mkt": mk[bpos]}))

    def cat(x):
        if not x["P"]:
            return None
        P = {k: np.concatenate([p[k] for p in x["P"]]) for k in x["P"][0]}
        return P, pd.concat(x["meta"], ignore_index=True)
    return {k: cat(v) for k, v in per.items()}, cat(base), closes.index


# ---------------------------------------------------------------- 評估

def pick_rule(table: pd.DataFrame) -> tuple[int, str]:
    ok = table[(table["交易數"] >= 50) & (table["平均淨報酬"] > 0.002) & (table["獲利因子"] >= 1.2)]
    if not ok.empty:
        return int(ok.sort_values(["勝率", "平均淨報酬"], ascending=False).index[0]), "高勝率且期望值為正"
    ok = table[table["交易數"] >= 30]
    if ok.empty:
        return -1, "樣本太少"
    return int(ok["平均淨報酬"].idxmax()), "樣本內沒有夠好的規則（取期望值最高者）"


def evaluate(args, res, base, dates, taiex):
    rules = sim.rule_grid()
    oos = pd.Timestamp(args.oos)
    rows, rule_tables, best_trades, curves = [], [], [], {}
    hiwin = []
    bP, bmeta = base if base else (None, None)
    for key, (name, _) in STRATEGIES.items():
        if res.get(key) is None:
            continue
        P, meta = res[key]
        is_mask = (meta["entry_date"] < oos).to_numpy()
        results = [sim.apply_rule(P, r) for r in rules]
        for vkey, vname in VARIANTS.items():
            vm = np.ones(len(meta), bool) if vkey == "all" else meta["mkt"].to_numpy(bool)
            tab = pd.DataFrame([sim.stats(ret[vm & is_mask], held[vm & is_mask]) for ret, held in results])
            tab["規則"] = [r.label for r in rules]
            rule_tables.append(tab.assign(策略=name, 大盤濾網=vname, 期間="樣本內"))
            hw = tab[(tab["交易數"] >= 50) & (tab["勝率"] >= 0.6)]
            if not hw.empty:
                hi = int(hw["平均淨報酬"].idxmax())
                hret, hheld = results[hi]
                hb = {}
                if bP is not None:
                    hbret, _ = sim.apply_rule(bP, rules[hi])
                    hbm = (bmeta["entry_date"] >= oos).to_numpy()
                    if vkey == "mkt":
                        hbm = hbm & bmeta["mkt"].to_numpy(bool)
                    hb = sim.stats(hbret[hbm])
                ho = sim.stats(hret[vm & ~is_mask], hheld[vm & ~is_mask])
                hiwin.append({"策略": name, "大盤濾網": vname, "規則": rules[hi].label,
                              "內_勝率": tab.loc[hi, "勝率"], "內_期望值": tab.loc[hi, "平均淨報酬"],
                              "外_勝率": ho.get("勝率"), "外_期望值": ho.get("平均淨報酬"),
                              "外_賺賠比": ho.get("賺賠比"), "外_交易數": ho.get("交易數", 0),
                              "基準_期望值": hb.get("平均淨報酬")})
            bi, why = pick_rule(tab)
            if bi < 0:
                rows.append({"key": key, "策略": name, "大盤濾網": vname, "說明": why})
                continue
            r = rules[bi]
            ret, held = results[bi]
            s_is = sim.stats(ret[vm & is_mask], held[vm & is_mask])
            s_oos = sim.stats(ret[vm & ~is_mask], held[vm & ~is_mask])
            # 基準：同規則隨機進場
            bstat = {}
            if bP is not None:
                bret, _ = sim.apply_rule(bP, r)
                bm = (bmeta["entry_date"] >= oos).to_numpy()
                if vkey == "mkt":
                    bm = bm & bmeta["mkt"].to_numpy(bool)
                bstat = sim.stats(bret[bm])
            # 每年勝率
            yrs = meta["entry_date"].dt.year.to_numpy()
            yearly = {}
            for y in np.unique(yrs):
                m = vm & (yrs == y)
                st = sim.stats(ret[m])
                if st["交易數"]:
                    yearly[int(y)] = (round(st["勝率"], 3), round(st["平均淨報酬"], 4), st["交易數"])
            pos_years = np.mean([v[1] > 0 for v in yearly.values()]) if yearly else np.nan
            # 組合（樣本外）
            tm = meta.assign(ret=ret, held=held, path_id=np.arange(len(meta)))
            tm = tm[vm & ~is_mask & ~np.isnan(ret)]
            od = dates[dates >= oos]
            eq = sim.portfolio(tm, od, P["C"], max_pos=args.max_pos) if len(tm) else pd.Series(dtype=float)
            cs = sim.curve_stats(eq)
            curves[f"{key}|{vkey}"] = eq
            row = {"key": key, "策略": name, "大盤濾網": vname, "出場規則": r.label, "說明": why,
                   **{f"內_{k}": v for k, v in s_is.items()},
                   **{f"外_{k}": v for k, v in s_oos.items()},
                   "基準_勝率": bstat.get("勝率"), "基準_平均淨報酬": bstat.get("平均淨報酬"),
                   "外_超額期望值": (s_oos.get("平均淨報酬", np.nan) - bstat.get("平均淨報酬", np.nan))
                   if s_oos.get("交易數") else np.nan,
                   "正報酬年數比例": pos_years,
                   "組合_年化報酬": cs.get("年化報酬"), "組合_最大回撤": cs.get("最大回撤"),
                   "每年": json.dumps(yearly, ensure_ascii=False)}
            rows.append(row)
            bt = meta.assign(ret=ret, held=held)[vm & ~np.isnan(ret)]
            best_trades.append(bt.assign(策略=name, 大盤濾網=vname, 規則=r.label))
    summary = pd.DataFrame(rows)
    tx = taiex[taiex.index >= oos]
    bench = sim.curve_stats(tx / tx.iloc[0]) if len(tx) > 1 else {}
    summary.attrs["hiwin"] = pd.DataFrame(hiwin)
    return summary, pd.concat(rule_tables, ignore_index=True), best_trades, curves, bench


# ---------------------------------------------------------------- 報告

def pct(x, d=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}%}"


def num(x, d=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def write_report(args, summary, rule_tables, best_trades, curves, bench, meta_info) -> str:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    rule_tables.to_csv(out / "rule_table_in_sample.csv.gz", index=False, encoding="utf-8-sig")
    if best_trades:
        pd.concat(best_trades, ignore_index=True).to_csv(out / "trades.csv.gz", index=False, encoding="utf-8-sig")
    pd.DataFrame(curves).to_csv(out / "equity_oos.csv.gz", encoding="utf-8-sig")

    s = summary.dropna(subset=["外_交易數"]).copy() if "外_交易數" in summary else summary.iloc[0:0]
    s["合格"] = ((s["外_平均淨報酬"] > 0) & (s["外_交易數"] >= 30) & (s["外_超額期望值"] > 0)
               & (s["說明"] == "高勝率且期望值為正"))
    s = s.sort_values(["合格", "外_勝率"], ascending=False)
    L = [f"# 策略實驗室：台股日線策略大量回測（{date.today()}）", ""]
    L.append(f"- 股票池：現在流動性前 {meta_info['universe']} 檔普通股，實際載入 {meta_info['loaded']} 檔；"
             f"資料 {args.start} ~ {meta_info['last']}{'（⚠️ 資料還沒抓完，這是部分結果）' if not meta_info['done'] else ''}")
    L.append(f"- 樣本內 {args.start[:4]}~{int(args.oos[:4]) - 1} 年挑出場規則，樣本外 {args.oos[:4]} 年起驗證；以下數字都是**樣本外**，已扣手續費、證交稅、滑價")
    L.append(f"- 同期大盤（加權指數，不含股息）：年化 {pct(bench.get('年化報酬'))}、最大回撤 {pct(bench.get('最大回撤'))}")
    L.append("- 「基準」= 同股票池、同出場規則、固定間隔隨機進場；策略的期望值要高於基準才算真的有選股能力（扣掉倖存者偏差與大盤順風）")
    L.append("")
    L.append("## 總表（合格 = 樣本內外期望值都為正、樣本外贏過隨機基準、交易 ≥ 30 筆；依勝率排序）")
    L.append("")
    L.append("| | 策略 | 大盤濾網 | 出場規則 | 勝率 | 每筆期望值 | 賺賠比 | 交易數 | 基準勝率 | 超額期望值 | 組合年化 | 組合最大回撤 | 正報酬年數 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in s.iterrows():
        L.append(f"| {'✅' if r['合格'] else '❌'} | {r['策略']} | {r['大盤濾網']} | {r['出場規則']} | "
                 f"{pct(r['外_勝率'])} | {pct(r['外_平均淨報酬'], 2)} | {num(r.get('外_賺賠比'))} | {int(r['外_交易數'])} | "
                 f"{pct(r['基準_勝率'])} | {pct(r['外_超額期望值'], 2)} | {pct(r['組合_年化報酬'])} | "
                 f"{pct(r['組合_最大回撤'])} | {pct(r['正報酬年數比例'], 0)} |")
    L.append("")
    L.append("## 樣本內 vs 樣本外（看有沒有過度擬合：外面掉很多就是擬合過頭）")
    L.append("")
    L.append("| 策略 | 大盤濾網 | 內 勝率 | 外 勝率 | 內 期望值 | 外 期望值 | 內 交易數 | 平均持有天數 | 備註 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in s.iterrows():
        L.append(f"| {r['策略']} | {r['大盤濾網']} | {pct(r['內_勝率'])} | {pct(r['外_勝率'])} | "
                 f"{pct(r['內_平均淨報酬'], 2)} | {pct(r['外_平均淨報酬'], 2)} | {int(r['內_交易數'])} | "
                 f"{num(r.get('外_平均持有天數'), 1)} | {r['說明']} |")
    L.append("")
    hw = summary.attrs.get("hiwin")
    if hw is not None and not hw.empty:
        hw = hw.sort_values("外_期望值", ascending=False)
        hw.to_csv(out / "high_winrate_rules.csv", index=False, encoding="utf-8-sig")
        L.append("## 如果硬要勝率 6 成以上：每個策略在樣本內勝率 ≥ 60% 的規則中，期望值最高的那組")
        L.append("")
        L.append("| 策略 | 大盤濾網 | 出場規則 | 內 勝率 | 內 期望值 | 外 勝率 | 外 期望值 | 外 賺賠比 | 外 交易數 | 基準期望值 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in hw.iterrows():
            L.append(f"| {r['策略']} | {r['大盤濾網']} | {r['規則']} | {pct(r['內_勝率'])} | {pct(r['內_期望值'], 2)} | "
                     f"{pct(r['外_勝率'])} | {pct(r['外_期望值'], 2)} | {num(r['外_賺賠比'])} | {int(r['外_交易數'])} | "
                     f"{pct(r['基準_期望值'], 2)} |")
        L.append("")
    L.append("## 每年表現（勝率 / 每筆期望值 / 筆數；含樣本內）")
    L.append("")
    for _, r in s[s["合格"]].iterrows():
        y = json.loads(r["每年"])
        L.append(f"- **{r['策略']}（{r['大盤濾網']}）**：" + "、".join(
            f"{k} {v[0]:.0%}/{v[1]:+.2%}/{v[2]}" for k, v in y.items()))
    L.append("")
    L.append("## 注意")
    L.append("- 勝率高不代表賺錢；請同時看每筆期望值與賺賠比。每筆期望值 +0.5% 代表平均每筆扣完成本賺 0.5%。")
    L.append("- 組合模擬：最多同時 10 檔、每檔 1/10 資金、同一天訊號太多時優先成交值大的；沒有考慮漲跌停排隊買不到以外的流動性問題。")
    L.append("- 持有 1 天（當天開盤進、收盤出）屬於現股當沖，需要開通當沖資格。")
    L.append("- 盤中策略（開盤區間突破、VWAP、漲停打開再鎖等）需要分K資料，免費來源只有近期，還沒納入。")
    md = "\n".join(L)
    (out / "summary.md").write_text(md, encoding="utf-8")
    return md


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    from twbot.data.finmind import FinMindClient
    client = None if args.offline else FinMindClient(cache_dir=Path(args.lab_dir) / "_unused")
    lab = LabData(args.lab_dir, client, deadline=t0 + args.time_budget * 60)
    uni, done = fetch_all(args, lab)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    flag = out / "UNFINISHED"
    if done:
        flag.unlink(missing_ok=True)
    else:
        flag.write_text("資料還沒抓完，下一輪接著抓\n")

    info_p = Path(args.lab_dir) / "info.csv"
    industry = (pd.read_csv(info_p, dtype={"stock_id": str}).set_index("stock_id")["industry_category"]
                if info_p.exists() else pd.Series(dtype=str))
    taiex_p = Path(args.lab_dir) / "TAIEX.csv"
    taiex = pd.read_csv(taiex_p, parse_dates=["date"]).set_index("date")["close"] if taiex_p.exists() else pd.Series(dtype=float)
    data = load_all(lab, uni)
    if lab.event_log:
        evl = pd.concat(lab.event_log, ignore_index=True)
        evl.to_csv(out / "adjust_events.csv.gz", index=False)
        per = evl.groupby("sid").size()
        print("除權息調整診斷：每檔次數分位數", per.quantile([.1, .5, .9, 1]).to_dict(),
              "因子分位數", evl["factor"].quantile([.01, .1, .5, .9, .99]).round(4).to_dict(), flush=True)
        print(evl[evl["sid"] == "2330"].tail(6).to_string(), flush=True)
    if not data:
        print("沒有資料可回測")
        return 1
    if taiex.empty:   # 沒有加權指數時用股票池等權平均代替
        taiex = pd.DataFrame({s: d["close"] / d["close"].iloc[0] for s, d in data.items()}).pct_change().mean(axis=1).add(1).cumprod()
    res, base, dates = collect(data, taiex, industry)
    summary, rule_tables, best_trades, curves, bench = evaluate(args, res, base, dates, taiex)
    last = max(d.index.max() for d in data.values()).date()
    md = write_report(args, summary, rule_tables, best_trades, curves, bench,
                      {"universe": len(uni), "loaded": len(data), "last": last, "done": done})
    print(md)
    print(f"完成，用時 {(time.time() - t0) / 60:.1f} 分鐘")
    return 0


if __name__ == "__main__":
    sys.exit(main())
