"""每日報告（Markdown 存檔 + Telegram 推播）。"""
from __future__ import annotations

import html
import os
from datetime import date

import pandas as pd
import time

import requests

from .analyst import Pick
from .regime import Regime

DISCLAIMER = "以上為程式依歷史資料產生的參考，不是投資建議；勝率是歷史統計，不保證未來。下單請自行判斷。"


def _pct(x, d=0):
    return "-" if x is None or pd.isna(x) else f"{x:+.{d}%}"


def pick_block(p: Pick, i: int) -> list[str]:
    tag = "🔄 " if p.kind == "rebound" else ""
    L = [f"### {tag}{i}. {p.stock_id} {p.name}　總分 {p.total:.0f}",
         f"技術 {p.tech:.0f}｜財報 {p.fund:.0f}｜歷史 {p.hist:.0f}　訊號：{p.signals}",
         f"- 收盤 {p.close:.2f}；建議進場區 **{p.buy_low:g} ~ {p.buy_high:g}**（開盤高於上緣不追）",
         f"- 停損 **{p.stop:g}**（{p.stop / p.close - 1:+.1%}）；目標 {p.target:g}（{p.target / p.close - 1:+.1%}）；最長持有 {p.hold_days} 個交易日" + (f"（歷史平均報酬高點約第 {p.peak_day} 日）" if p.peak_day else ""),
         f"- 出場規則（歷史最佳）：{p.exit_rule}"]
    rv = p.review
    if rv is not None and rv.knn is not None and rv.knn.n:
        hs = rv.knn.horizon_stats
        cells = []
        for h in ("持有5日", "持有10日", "持有20日", "持有40日"):
            if h in hs.index and hs.loc[h].get("樣本", 0):
                cells.append(f"{h[2:]} 勝率 {hs.loc[h, '勝率']:.0%}／均 {hs.loc[h, '平均報酬']:+.1%}")
        L.append(f"- 相似情境 {rv.knn.n} 次：" + "；".join(cells))
        a = rv.knn.analogs
        if len(a):
            L.append(f"- 20 日內最大回檔中位數 {a['MAE20'].median():+.1%}、最大漲幅中位數 {a['MFE20'].median():+.1%}")
    if rv is not None and rv.same_signal is not None and rv.same_signal.n and "持有20日" in rv.same_signal.horizon_stats.index:
        h = rv.same_signal.horizon_stats.loc["持有20日"]
        name = "歷史超跌" if p.kind == "rebound" else "歷史同訊號"
        h10 = rv.same_signal.horizon_stats.loc["持有10日"] if "持有10日" in rv.same_signal.horizon_stats.index else h
        L.append(f"- {name} {rv.same_signal.n} 次：10 日勝率 {h10['勝率']:.0%}、平均 {h10['平均報酬']:+.1%}；20 日勝率 {h['勝率']:.0%}、平均 {h['平均報酬']:+.1%}")
    if rv is not None and rv.strategy_stats:
        for name, st in rv.strategy_stats.items():
            if "勝率" in st:
                L.append(f"- 策略回測「{name}」{st['交易次數']} 筆：勝率 {st['勝率']:.0%}、每筆平均 {st['平均每筆報酬']:+.1%}、平均持有 {st['平均持有天數']:.0f} 日")
    if p.fundamental is not None:
        L.append(f"- {p.fundamental.text()}")
    for f in p.risk_flags:
        L.append(f"- {f}")
    if rv is not None and rv.note:
        L.append(f"- 備註：{rv.note}")
    return L


def build_markdown(day: date, regime: Regime, chosen: list[Pick], rest: list[Pick],
                   scan_df: pd.DataFrame, excluded_note: str = "", rebound_chosen: list[Pick] | None = None,
                   rebound_rest: list[Pick] | None = None, n_rebound_scan: int = 0,
                   watch_lines: list[str] | None = None) -> str:
    L = [f"# 台股每日觀察報告 {day:%Y-%m-%d}", "",
         f"**大盤：{regime.line()}** → 今天最多推薦 {regime.max_picks} 檔，總分門檻 {regime.min_score:.0f}", ""]
    if regime.label == "空頭":
        L += ["> 大盤偏空，建議降低持股、只看最強的個股或觀望。", ""]
    L.append(f"掃盤員從全市場篩出 {len(scan_df)} 檔候選，深入分析 {len(chosen) + len(rest)} 檔。{excluded_note}")
    L += ["", "## 今日觀察股", ""]
    if not chosen:
        L += ["今天沒有股票達到門檻，建議觀望。", ""]
    for i, p in enumerate(chosen, 1):
        L += pick_block(p, i) + [""]
    if rest:
        L += ["## 其他候選（未達門檻）", "", "| 代號 | 名稱 | 總分 | 技術 | 財報 | 歷史 | 訊號 |", "|---|---|---|---|---|---|---|"]
        for p in rest[:10]:
            L.append(f"| {p.stock_id} | {p.name} | {p.total:.0f} | {p.tech:.0f} | {p.fund:.0f} | {p.hist:.0f} | {p.signals} |")
        L.append("")
    rebound_chosen, rebound_rest = rebound_chosen or [], rebound_rest or []
    L += ["## 🔄 錯殺反彈（不受大盤限制，短線搶反彈）", "",
          f"全市場超跌股 {n_rebound_scan} 檔，條件：財報不差、近 3 日超跌、出現止跌紅K或法人回補、反彈總分 ≥ 60。"
          "搶反彈建議部位減半、嚴守停損。", ""]
    if not rebound_chosen:
        L += ["今天沒有符合條件的反彈股。", ""]
    for i, p in enumerate(rebound_chosen, 1):
        L += pick_block(p, i) + [""]
    if rebound_rest:
        L += ["| 代號 | 名稱 | 反彈分 | 財報 | 歷史 | 訊號 |", "|---|---|---|---|---|---|"]
        for p in rebound_rest[:8]:
            L.append(f"| {p.stock_id} | {p.name} | {p.total:.0f} | {p.fund:.0f} | {p.hist:.0f} | {p.signals} |")
        L.append("")
    L += watch_lines or []
    L += ["---", DISCLAIMER]
    return "\n".join(L)


def build_telegram(day: date, regime: Regime, chosen: list[Pick], n_scan: int,
                   rebound_chosen: list[Pick] | None = None, watch: pd.DataFrame | None = None,
                   page_url: str = "") -> list[str]:
    """Telegram HTML 訊息，每則 < 4000 字。"""
    head = [f"<b>📈 台股每日觀察 {day:%m/%d}</b>",
            f"大盤：{html.escape(regime.line())}",
            f"全市場候選 {n_scan} 檔 → 觀察股 {len(chosen)} 檔"]
    if not chosen:
        head.append("今天沒有股票達門檻，建議觀望。")
    if rebound_chosen:
        head.append(f"錯殺反彈 {len(rebound_chosen)} 檔（見下方）")
    if page_url:
        head.append(f'📄 <a href="{html.escape(page_url)}">詳細分析、相似情境與新聞</a>')
    msgs = ["\n".join(head)]
    for i, p in enumerate(chosen, 1):
        lines = pick_block(p, i)
        txt = "\n".join(html.escape(x.replace("**", "").replace("### ", "")) for x in lines)
        txt = txt.replace(html.escape(f"{i}. {p.stock_id} {p.name}"), f"<b>{i}. {p.stock_id} {html.escape(p.name)}</b>", 1)
        msgs.append(txt[:3900])
    for i, p in enumerate(rebound_chosen or [], 1):
        lines = pick_block(p, i)
        txt = "\n".join(html.escape(x.replace("**", "").replace("### ", "")) for x in lines)
        if "mis_score" in p.extra:
            txt = f"🎯 錯殺可能性 {p.extra['mis_score']:.0f}%（{html.escape(p.extra.get('mis_label', ''))}）\n" + txt
        msgs.append(("<b>錯殺反彈（部位減半）</b>\n" if i == 1 else "") + txt[:3800])
    if watch is not None and len(watch):
        w = ["<b>👀 觀望名單</b>"]
        for _, r in watch.head(10).iterrows():
            kind = "反彈" if r["kind"] == "rebound" else "順勢"
            w.append(html.escape(f"{r['stock_id']} {r['name']}（{kind}，{float(r['last_score']):.0f} 分，第 {int(r['days'])} 天）：{r['missing']}"))
        msgs.append("\n".join(w))
    msgs.append(f"<i>{html.escape(DISCLAIMER)}</i>")
    return msgs


def send_telegram(messages: list[str], token: str | None = None, chat_id: str | None = None) -> bool:
    from ..data.finmind import _clean_secret
    token = _clean_secret(token or os.environ.get("TELEGRAM_BOT_TOKEN", ""), "TELEGRAM_BOT_TOKEN")
    chat_id = _clean_secret(chat_id or os.environ.get("TELEGRAM_CHAT_ID", ""), "TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("未設定 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID，略過推播")
        return False
    ok = True
    for cid in [c.strip() for c in chat_id.split(",") if c.strip()]:   # 可用逗號分隔多個（個人、群組）
        for m in messages:
            err = ""
            for attempt in range(4):   # 網路偶爾斷線（connection reset），重試幾次，不要讓整支程式掛掉
                try:
                    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                                      data={"chat_id": cid, "text": m, "parse_mode": "HTML",
                                            "disable_web_page_preview": "true"}, timeout=30)
                    if r.status_code == 200:
                        err = ""
                        break
                    err = f"{r.status_code} {r.text[:200]}"
                    if r.status_code == 429:
                        time.sleep(int(r.json().get("parameters", {}).get("retry_after", 5)) + 1)
                        continue
                    if r.status_code < 500:
                        break
                except requests.RequestException as e:
                    err = str(e)[:200]
                time.sleep(5 * (attempt + 1))
            if err:
                ok = False
                print(f"Telegram 有一則傳送失敗：{err}")
    print(f"Telegram 推播{'完成' if ok else '有失敗'}")
    return ok
