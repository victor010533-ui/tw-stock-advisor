"""收盤復盤（每個交易日下午收盤後執行）：

把前幾天推薦的觀察股、錯殺股，照當時給的進場區間、停損、目標模擬一遍，
推播「有沒有進場、有沒有停損／停利、現在賺賠多少」。

用法：
    python scripts/daily_review.py                 # 正常執行（今天的收盤資料還沒出來會等一下）
    python scripts/daily_review.py --no-telegram
    python scripts/daily_review.py --date 2026-12-09
"""
from __future__ import annotations

import argparse
import html
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twbot.advisor import html_report, replay, report, review_page  # noqa: E402
import os  # noqa: E402
from twbot.market.exchange import Exchange  # noqa: E402
from twbot.market.store import MarketStore  # noqa: E402

DISCLAIMER = "模擬是照推薦當時的價位自動計算，實際成交可能不同；不是投資建議。"


def parse_args():
    p = argparse.ArgumentParser(description="收盤復盤")
    p.add_argument("--date", default=None, help="復盤日（預設今天）")
    p.add_argument("--days", type=int, default=45, help="追蹤幾天內的推薦（日曆天）")
    p.add_argument("--wait-minutes", type=int, default=40, help="今天收盤資料還沒出來時最多等幾分鐘")
    p.add_argument("--no-telegram", action="store_true")
    p.add_argument("--skip-if-done", action="store_true", help="今天已經有復盤報告就不再跑（備援排程用）")
    p.add_argument("--store-dir", default=str(ROOT / "data_store"))
    p.add_argument("--log", default=str(ROOT / "history" / "picks_log.csv"))
    p.add_argument("--out", default=str(ROOT / "reports" / "review"))
    return p.parse_args()


def quotes_for(day: date, store: MarketStore, ex: Exchange, cache: Path) -> pd.DataFrame | None:
    """某天全市場 OHLC。優先用晚上那支程式存好的資料；沒有就向證交所／櫃買抓（只存在 intraday 資料夾，
    不寫進正式資料倉庫，免得晚上的掃盤以為法人資料已經有了）。休市回傳 None。"""
    if store.has(day):
        return pd.read_csv(store.path(day), dtype={"stock_id": str})
    f = cache / f"{day:%Y-%m-%d}.csv"
    if f.exists() and day < date.today():
        return pd.read_csv(f, dtype={"stock_id": str})
    tw = ex.twse_quotes(day)
    if tw.empty:
        return None if tw.attrs.get("holiday") else pd.DataFrame()
    tp = ex.tpex_quotes(day)
    df = pd.concat([tw, tp], ignore_index=True)
    cache.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False, encoding="utf-8")
    return df


def fmt_px(x) -> str:
    return "-" if pd.isna(x) else f"{round(float(x), 2):g}"


def line(t: replay.Trade) -> str:
    icon = "⚪"
    if pd.notna(t.ret):
        icon = "🔴" if t.ret > 0 else "🟢"   # 台股習慣：紅漲綠跌
    head = f"{icon} {t.name} {t.stock_id}{'（反彈）' if t.kind == 'rebound' else ''}"
    if t.status in ("等待進場", "沒進場", "不進場"):
        return f"{head}｜{t.status}：{t.note}"
    s = f"{head}｜{t.status}｜進 {fmt_px(t.entry)}（{t.entry_date[5:].replace('-', '/')}）"
    if t.closed:
        s += f" → 出 {fmt_px(t.exit)}（{t.exit_date[5:].replace('-', '/')}）"
    else:
        s += f" → 現 {fmt_px(t.last)}，第 {t.days} 天"
        if pd.notna(t.day_ret):
            s += f"，今天 {t.day_ret:+.1%}"
    return s + f"｜<b>{t.ret:+.1%}</b>"


def main():
    a = parse_args()
    today = pd.Timestamp(a.date).date() if a.date else date.today()
    store, ex = MarketStore(a.store_dir), Exchange()
    cache = Path(a.store_dir) / "intraday"
    if a.skip_if_done and (Path(a.out) / f"{today:%Y-%m-%d}.md").exists():
        print("今天已經復盤過了（備援排程），略過")
        return
    log = Path(a.log)
    if not log.exists():
        sys.exit("還沒有推薦紀錄 history/picks_log.csv")
    picks = pd.read_csv(log, dtype={"stock_id": str})
    picks = picks[(pd.to_datetime(picks["date"]).dt.date < today) &
                  (pd.to_datetime(picks["date"]).dt.date >= today - timedelta(days=a.days))]
    if picks.empty:
        print("最近沒有推薦紀錄，不用復盤")
        return

    print("== 1. 今天收盤資料 ==")
    deadline = time.time() + a.wait_minutes * 60
    while True:
        q = quotes_for(today, store, ex, cache)
        if q is None:
            print(f"{today} 休市，不復盤")
            return
        if len(q):
            break
        if time.time() > deadline:
            sys.exit(f"{today} 收盤資料等了 {a.wait_minutes} 分鐘還沒出來")
        print("  收盤資料還沒公布，5 分鐘後再試")
        time.sleep(300)

    print("== 2. 推薦日之後的每日行情 ==")
    start = pd.Timestamp(picks["date"].min()).date()   # 含推薦當天，才算得出隔天漲跌
    frames = []
    for i in range((today - start).days + 1):
        d = start + timedelta(days=i)
        if d.weekday() >= 5:
            continue
        df = q if d == today else quotes_for(d, store, ex, cache)
        if df is None or df.empty:
            continue
        df = df[["stock_id", "open", "high", "low", "close"]].copy()
        df["date"] = pd.Timestamp(d)
        frames.append(df)
    big = pd.concat(frames, ignore_index=True)
    big = big[big["close"] > 0]
    trading_days = sorted(big["date"].unique())
    prev_day = max((pd.Timestamp(x) for x in picks["date"].unique()), default=None)

    print("== 3. 模擬 ==")
    trades = []
    for _, p in picks.iterrows():
        bars = big[big["stock_id"] == p["stock_id"]].set_index("date").sort_index()
        trades.append(replay.simulate(p, bars))
    for t in trades:
        print(f"  {t.date} {t.stock_id} {t.name} {t.status} {t.ret:+.2%}" if pd.notna(t.ret) else f"  {t.date} {t.stock_id} {t.name} {t.status}")

    latest = [t for t in trades if pd.Timestamp(t.date) == prev_day]
    tstr = f"{today:%Y-%m-%d}"
    exited_today = [t for t in trades if t not in latest and t.exit_date == tstr]
    holding = [t for t in trades if t not in latest and t.active]
    st = replay.stats(trades)

    msg = [f"<b>📋 收盤復盤 {today:%m/%d}</b>"]
    if latest:
        msg.append(f"\n<b>前一日名單（{prev_day:%m/%d} 推薦 {len(latest)} 檔）</b>")
        msg += [line(t) for t in latest]
    if exited_today:
        msg.append("\n<b>今天出場</b>")
        msg += [line(t) for t in exited_today]
    if holding:
        msg.append("\n<b>還在追蹤（更早推薦）</b>")
        msg += [line(t) for t in holding]
    if st["n"]:
        msg.append(f"\n<b>近 {a.days} 天已出場 {st['n']} 筆</b>：勝率 {st['win']:.0%}、平均 {st['avg']:+.1%}、"
                   f"最好 {st['best']:+.1%}、最差 {st['worst']:+.1%}")
    def bars_of(sid):
        return big[big["stock_id"] == sid].set_index("date").sort_index()
    page = review_page.build(today, latest, exited_today, holding, 0, st, picks.astype({"date": str}), bars_of, a.days)
    site = ROOT / "site"
    site.mkdir(parents=True, exist_ok=True)
    (site / f"review-{tstr}.html").write_text(page, encoding="utf-8")
    (site / "index.html").write_text(html_report.build_index(site), encoding="utf-8")
    (site / ".nojekyll").write_text("")
    base = os.environ.get("PAGES_URL", "").strip().rstrip("/") if os.environ.get("PAGES_TOKEN") else ""
    if base:
        msg.append(f'\n📄 <a href="{base}/review-{tstr}.html">每檔每天的開高低收、成交與停損細節</a>')
    msg.append("\n規則：隔天起 3 天內跌到進場區間上緣就買，碰停損／目標就出，持有滿天數收盤出；已扣交易成本。")
    msg.append(f"<i>{html.escape(DISCLAIMER)}</i>")
    text = "\n".join(msg)
    print(text)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tstr}.md").write_text(text.replace("<b>", "**").replace("</b>", "**").replace("<i>", "_").replace("</i>", "_"),
                                    encoding="utf-8")
    pd.DataFrame([t.__dict__ for t in trades]).to_csv(log.parent / "trades.csv", index=False, encoding="utf-8-sig")
    print(f"交易日 {len(trading_days)} 天；報告 {out / (tstr + '.md')}")

    if not a.no_telegram:
        report.send_telegram([text[:3900]])


if __name__ == "__main__":
    main()
