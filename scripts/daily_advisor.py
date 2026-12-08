"""每日投資建議機器人（收盤後執行）：

  掃盤員（全市場）→ 風險標記 → 財報員 → 回顧員（相似情境回測＋策略回測）→ 分析師 → 大盤濾網 → 報告／Telegram

用法（在專案根目錄）：
    python scripts/daily_advisor.py                  # 正常每日執行
    python scripts/daily_advisor.py --no-telegram    # 只產生報告不推播
    python scripts/daily_advisor.py --skip-update    # 不抓新資料，用現有資料重算
環境變數：FINMIND_TOKEN（建議）、TELEGRAM_BOT_TOKEN、TELEGRAM_CHAT_ID
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twbot.advisor import analyst, fundamentals, html_report, news, report, reviewer, risk, watchlist  # noqa: E402
from twbot.advisor.regime import judge  # noqa: E402
from twbot.advisor.scanner import breadth, scan, scan_rebound  # noqa: E402
from twbot.data.finmind import FinMindClient  # noqa: E402
from twbot.market.exchange import Exchange  # noqa: E402
from twbot.market.store import MarketStore  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="台股每日觀察股機器人")
    p.add_argument("--date", default=None, help="分析日（預設為資料中最新交易日）")
    p.add_argument("--scan-top", type=int, default=30, help="掃盤員挑出的候選數")
    p.add_argument("--deep", type=int, default=12, help="深入做歷史回顧的檔數（越多越耗 FinMind 額度）")
    p.add_argument("--rebound-deep", type=int, default=6, help="錯殺反彈深入回顧檔數")
    p.add_argument("--min-value", type=float, default=5e7, help="20 日均成交值門檻（元）")
    p.add_argument("--backfill", type=int, default=90, help="全市場資料第一次回補天數")
    p.add_argument("--skip-update", action="store_true")
    p.add_argument("--no-telegram", action="store_true")
    p.add_argument("--store-dir", default=str(ROOT / "data_store"))
    p.add_argument("--cache-dir", default=str(ROOT / "data_cache"))
    p.add_argument("--out", default=str(ROOT / "reports" / "daily"))
    return p.parse_args()


def main():
    a = parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store = MarketStore(a.store_dir)
    ex = Exchange()
    client = FinMindClient(a.cache_dir)

    print("== 1. 更新全市場資料（證交所＋櫃買）==")
    if not a.skip_update:
        store.update(ex, end=pd.Timestamp(a.date).date() if a.date else date.today(), backfill_days=a.backfill)
    panel = store.panel(90)
    if not panel:
        sys.exit("沒有全市場資料，請確認網路")
    asof = panel["close"].index[-1].date()
    if a.date and pd.Timestamp(a.date).date() != asof:
        print(f"注意：{a.date} 沒有資料，改用最近交易日 {asof}")
    print(f"分析日 {asof}，面板 {len(panel['close'])} 天 × {panel['close'].shape[1]} 檔")

    print("== 2. 風險名單、除權息、月營收 ==")
    lists = ex.risk_lists() if not a.skip_update else {}
    disposal = risk.disposal_set(lists, asof)
    notices = risk.notice_set(lists)
    exdiv = ex.exdividend_schedule() if not a.skip_update else pd.DataFrame()
    revenue = ex.monthly_revenue() if not a.skip_update else pd.DataFrame()
    print(f"處置股 {len(disposal)} 檔、注意股 {len(notices)} 檔、除權息預告 {len(exdiv)} 筆、月營收 {len(revenue)} 筆")

    print("== 3. 大盤濾網 ==")
    mkt = reviewer.market_close(client, str(asof))
    if mkt.empty:
        mkt = store.index_series()
    regime = judge(mkt[mkt.index <= pd.Timestamp(asof)], breadth(panel))
    print("大盤：", regime.line())

    print("== 4. 掃盤員 ==")
    cands = scan(panel, revenue, excluded=disposal, min_avg_value=a.min_value, top_n=a.scan_top,
                 market_close=mkt if len(mkt) else None)
    if cands.empty:
        print("今天沒有符合條件的候選股")
    else:
        print(cands[["名稱", "收盤", "訊號", "技術分數"]].to_string())

    print("== 5. 財報員 ==")
    funds = {}
    for sid in cands.index:
        try:
            funds[sid] = fundamentals.analyze(client, sid, str(asof))
        except RuntimeError as e:
            print(f"  {sid} 財報失敗：{e}")
            if "402" in str(e):
                break
    prelim = sorted(cands.index, key=lambda s: 0.6 * cands.loc[s, "技術分數"] + 0.4 * (funds[s].score if s in funds else 50),
                    reverse=True)[:a.deep]

    print(f"== 6. 回顧員（{len(prelim)} 檔相似情境回測）==")
    picks = []
    for sid in prelim:
        row = cands.loc[sid]
        fr = funds.get(sid)
        try:
            rv = reviewer.review(client, sid, str(asof), today_signals=str(row["訊號"]).split("、"),
                                 revenue_yoy=fr.revenue_yoy_series if fr else None)
        except RuntimeError as e:
            print(f"  {sid} 回顧失敗：{e}")
            if "402" in str(e):
                break
            continue
        flags = risk.flags_for(sid, row, notices, exdiv, asof)
        p = analyst.evaluate(sid, row, fr, rv, flags)
        print(f"  {sid} {p.name} 總分 {p.total:.0f}（技術 {p.tech:.0f} 財報 {p.fund:.0f} 歷史 {p.hist:.0f}）")
        picks.append(p)

    print("== 7. 分析師挑選 ==")
    chosen, rest = analyst.choose(picks, regime)

    print("== 8. 錯殺反彈 ==")
    rb = scan_rebound(panel, revenue, excluded=disposal, min_avg_value=a.min_value,
                      market_close=mkt if len(mkt) else None)
    rb_picks = []
    if not rb.empty:
        print(rb[["名稱", "收盤", "20日漲幅", "RSI", "訊號", "技術分數"]].to_string())
        for sid in rb.index:
            if sid not in funds:
                try:
                    funds[sid] = fundamentals.analyze(client, sid, str(asof))
                except RuntimeError as e:
                    print(f"  {sid} 財報失敗：{e}")
                    if "402" in str(e):
                        break
        order = sorted(rb.index, key=lambda s: 0.4 * rb.loc[s, "技術分數"] + 0.6 * (funds[s].score if s in funds else 50),
                       reverse=True)
        for sid in order[:a.rebound_deep]:
            row, fr = rb.loc[sid], funds.get(sid)
            try:
                rv = reviewer.review(client, sid, str(asof), revenue_yoy=fr.revenue_yoy_series if fr else None,
                                     kind="rebound")
            except RuntimeError as e:
                print(f"  {sid} 回顧失敗：{e}")
                if "402" in str(e):
                    break
                continue
            p = analyst.evaluate_rebound(sid, row, fr, rv, risk.flags_for(sid, row, notices, exdiv, asof))
            print(f"  {sid} {p.name} 反彈分 {p.total:.0f}（技術 {p.tech:.0f} 財報 {p.fund:.0f} 歷史 {p.hist:.0f}）{p.signals}")
            rb_picks.append(p)
    rb_chosen, rb_rest = analyst.choose_rebound(rb_picks)

    print("== 9. 觀望名單 ==")
    wl_path = ROOT / "history" / "watchlist.csv"
    wl, wl_events = watchlist.update(watchlist.load(wl_path), asof, regime, chosen, rest, rb_chosen, rb_rest)
    watchlist.save(wl, wl_path)

    md = report.build_markdown(asof, regime, chosen, rest, cands,
                               excluded_note=f"（已排除處置股 {len(disposal)} 檔）" if disposal else "",
                               rebound_chosen=rb_chosen, rebound_rest=rb_rest, n_rebound_scan=len(rb),
                               watch_lines=watchlist.markdown(wl, wl_events))
    path = out / f"{asof:%Y-%m-%d}.md"
    path.write_text(md, encoding="utf-8")
    (out / "latest.md").write_text(md, encoding="utf-8")
    log_picks(ROOT / "history" / "picks_log.csv", asof, chosen + rb_chosen, regime.label)
    print(md)
    print(f"\n報告：{path}；FinMind 請求 {client.n_requests} 次；耗時 {time.time() - t0:.0f} 秒")

    print("== 10. 新聞與詳細網頁 ==")
    news_map, news_sum = {}, {}
    for p in chosen + rb_chosen + rb_rest:
        try:
            news_map[p.stock_id] = news.recent_news(client, p.stock_id, asof, name=p.name)
        except RuntimeError as e:
            print(f"  {p.stock_id} 新聞失敗：{e}")
            news_map[p.stock_id] = []
        news_sum[p.stock_id] = news.summarize(news_map[p.stock_id])
        print(f"  {p.stock_id} {news_sum[p.stock_id]['text']}")
    m = mkt[mkt.index <= pd.Timestamp(asof)]
    mkt_ret20 = float(m.iloc[-1] / m.iloc[-21] - 1) if len(m) > 21 else None
    for p in rb_chosen + rb_rest:
        sc, lab, parts = analyst.mis_kill_score(p, news_sum.get(p.stock_id), mkt_ret20)
        p.extra.update(mis_score=sc, mis_label=lab, mis_parts=parts)
        print(f"  {p.stock_id} {p.name} 錯殺可能性 {sc:.0f}（{lab}）")
    page = html_report.build_html(asof, regime, chosen, rest, rb_chosen, rb_rest, wl, news_map, len(cands), len(rb),
                                  news_sum=news_sum)
    page_path = html_report.write_site(ROOT / "site", asof, page)
    base = os.environ.get("PAGES_URL", "").strip().rstrip("/") if os.environ.get("PAGES_TOKEN") else ""
    page_url = f"{base}/{page_path.name}" if base else ""
    print(f"網頁：{page_path}  {page_url}")

    if not a.no_telegram:
        report.send_telegram(report.build_telegram(asof, regime, chosen, len(cands), rb_chosen, wl, page_url))


def log_picks(path: Path, day, chosen, regime_label: str):
    """記錄每天的推薦，之後做「績效檢討」用。"""
    rows = [{"date": f"{day}", "stock_id": p.stock_id, "name": p.name, "total": p.total, "close": p.close,
             "buy_low": p.buy_low, "buy_high": p.buy_high, "stop": p.stop, "target": p.target, "hold_days": p.hold_days,
             "signals": p.signals, "regime": regime_label, "kind": p.kind} for p in chosen]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype={"stock_id": str})
        old = old[old["date"] != f"{day}"]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
