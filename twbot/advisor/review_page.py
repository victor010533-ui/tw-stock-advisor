"""收盤復盤網頁：每檔推薦股從推薦隔天起的每日開高低收、有沒有成交、碰停損／目標，以及目前賺賠。"""
from __future__ import annotations

import html
from datetime import date

import pandas as pd

from .html_report import CSS, _ring
from .replay import ENTRY_WINDOW, Trade

DISCLAIMER = "模擬是照推薦當時的價位、用每日開高低收推算，實際成交可能不同；不是投資建議。"

EXTRA_CSS = """
.ok{color:var(--up);font-weight:600}.ng{color:var(--down);font-weight:600}
.ev{list-style:none;padding:0;margin:6px 0}.ev li{padding:4px 0 4px 18px;position:relative}
.ev li:before{content:"";position:absolute;left:4px;top:12px;width:7px;height:7px;border-radius:50%;background:var(--acc)}
td.hit{background:rgba(79,107,255,.10)}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _px(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{round(float(x), 2):g}"


def _chg(a, b) -> str:
    if pd.isna(a) or pd.isna(b) or not b:
        return "-"
    v = a / b - 1
    cls = "bull" if v > 0 else ("bear" if v < 0 else "")
    return f'<span class="{cls}">{v:+.2%}</span>'


def events(t: Trade, p: pd.Series, bars: pd.DataFrame) -> list[str]:
    """把每天發生的事寫成白話。"""
    out = []
    buy_high, stop, target = float(p["buy_high"]), float(p["stop"]), float(p["target"])
    after = bars[bars.index > pd.Timestamp(p["date"])].dropna(subset=["close"])
    entered = False
    for i, (d, b) in enumerate(after.iterrows()):
        dd = f"{d:%m/%d}"
        if not entered:
            if b["open"] <= stop:
                out.append(f"{dd} 開盤 {_px(b['open'])} 直接跳空跌破停損 {_px(stop)}，不進場")
                break
            if b["low"] <= buy_high:
                px = min(b["open"], buy_high)
                how = "開盤就在進場價以下，開盤價買進" if b["open"] <= buy_high else f"盤中跌到 {_px(b['low'])}，掛 {_px(buy_high)} 成交"
                out.append(f"{dd} {how}（成交 {_px(px)}）")
                entered = True
            elif i + 1 >= ENTRY_WINDOW:
                out.append(f"{dd} 最低 {_px(b['low'])} 仍高於進場價 {_px(buy_high)}，{ENTRY_WINDOW} 天沒回檔，放棄")
                break
            else:
                out.append(f"{dd} 最低 {_px(b['low'])}，沒跌到進場價 {_px(buy_high)}，繼續等")
                continue
        if entered:
            if b["low"] <= stop:
                out.append(f"{dd} 最低 {_px(b['low'])} 跌破停損 {_px(stop)}，停損出場")
                break
            if b["high"] >= target:
                out.append(f"{dd} 最高 {_px(b['high'])} 碰到目標 {_px(target)}，停利出場")
                break
            if t.exit_date == f"{d:%Y-%m-%d}" and t.status == "到期出場":
                out.append(f"{dd} 持有滿 {int(p['hold_days'])} 天，收盤 {_px(b['close'])} 出場")
                break
            if t.entry_date != f"{d:%Y-%m-%d}":
                out.append(f"{dd} 收 {_px(b['close'])}，離停損 {b['close'] / stop - 1:+.1%}、離目標 {b['close'] / target - 1:+.1%}，續抱")
    return out


def card(t: Trade, p: pd.Series, bars: pd.DataFrame, open_: bool) -> str:
    v = 0 if pd.isna(t.ret) else t.ret
    ring = _ring(min(100, abs(v) * 1000), "#e0352b" if v > 0 else ("#14a05a" if v < 0 else "#8a94a6")).replace(
        f"<b>{min(100, abs(v) * 1000):.0f}</b>", f"<b style='font-size:12px'>{'-' if pd.isna(t.ret) else f'{t.ret:+.1%}'}</b>")
    kind = "錯殺" if t.kind == "rebound" else "順勢"
    sub = f"{t.date[5:].replace('-', '/')} 推薦・{kind}・{t.status}"
    after = bars[bars.index > pd.Timestamp(p["date"])].dropna(subset=["close"])
    prev = bars[bars.index <= pd.Timestamp(p["date"])]["close"]
    rows, pc = [], (prev.iloc[-1] if len(prev) else float("nan"))
    for d, b in after.iterrows():
        hit, ds = [], f"{d:%Y-%m-%d}"
        held = bool(t.entry_date) and t.entry_date <= ds and (not t.exit_date or ds <= t.exit_date)
        if ds == t.entry_date:
            hit.append("成交")
        elif not t.entry_date and b["low"] <= float(p["buy_high"]):
            hit.append("到進場價")
        if held and b["low"] <= float(p["stop"]):
            hit.append("破停損")
        elif held and b["high"] >= float(p["target"]):
            hit.append("到目標")
        if ds == t.exit_date and t.status == "到期出場":
            hit.append("到期出場")
        rows.append(f"<tr><td>{d:%m/%d}</td><td>{_px(b['open'])}</td><td>{_px(b['high'])}</td><td>{_px(b['low'])}</td>"
                    f"<td>{_px(b['close'])}</td><td>{_chg(b['close'], pc)}</td><td class='{'hit' if hit else ''}'>{'、'.join(hit)}</td></tr>")
        pc = b["close"]
    ev = "".join(f"<li>{_e(x)}</li>" for x in events(t, p, bars)) or "<li>推薦後還沒有交易日</li>"
    pnl = "" if pd.isna(t.ret) else (f'<div class="plan"><div><span class="mute">進場</span><b>{_px(t.entry)}</b><span class="mute">{t.entry_date[5:]}</span></div>'
                                      f'<div><span class="mute">{"出場" if t.closed else "最新收盤"}</span><b>{_px(t.exit if t.closed else t.last)}</b></div>'
                                      f'<div><span class="mute">報酬（已扣成本）</span><b class="{"bull" if t.ret > 0 else "bear"}">{t.ret:+.2%}</b></div>'
                                      f'<div><span class="mute">持有</span><b>{t.days} 天</b></div></div>')
    return (f'<details class="stock"{" open" if open_ else ""}><summary>{ring}<div class="who"><span class="nm">{_e(t.name)}</span>'
            f'<span class="id">{_e(t.stock_id)}</span><div class="sub">{_e(sub)}</div></div><span class="chev">›</span></summary><div class="body">'
            f'<div class="mute">計畫：進場上緣 {_px(p["buy_high"])}・停損 {_px(p["stop"])}・目標 {_px(p["target"])}・最長 {int(p["hold_days"])} 天　'
            f'<a href="{t.date}.html#s{_e(t.stock_id)}">當天分析 →</a></div>{pnl}'
            f'<h4>📍 發生了什麼</h4><ul class="ev">{ev}</ul>'
            f'<h4>📅 每日開高低收</h4><div class="scroll"><table><tr><th>日期</th><th>開</th><th>高</th><th>低</th><th>收</th><th>漲跌</th><th>觸發</th></tr>'
            f'{"".join(rows)}</table></div></div></details>')


def build(day: date, latest, exited, holding, others_n: int, st: dict, picks: pd.DataFrame, bars_of, days: int) -> str:
    def cards(ts, open_):
        out = []
        for t in ts:
            p = picks[(picks["date"] == t.date) & (picks["stock_id"] == t.stock_id)].iloc[0]
            out.append(card(t, p, bars_of(t.stock_id), open_))
        return "".join(out)
    H = [f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
         f"<title>收盤復盤 {day:%Y-%m-%d}</title><style>{CSS}{EXTRA_CSS}</style></head><body><main>",
         f'<div class="hero"><a href="index.html">← 所有日期</a><h1>收盤復盤 {day:%m/%d}</h1>'
         f'<span class="pill">前一日名單 {len(latest)} 檔</span><span class="pill">今天出場 {len(exited)}</span><span class="pill">還在追蹤 {len(holding)}</span>']
    if st.get("n"):
        H.append(f'<div style="font-size:13px;opacity:.9;margin-top:6px">近 {days} 天已出場 {st["n"]} 筆：勝率 {st["win"]:.0%}、平均 {st["avg"]:+.1%}、最好 {st["best"]:+.1%}、最差 {st["worst"]:+.1%}</div>')
    H.append("</div>")
    if latest:
        H.append(f'<h2>🆕 前一日名單（{latest[0].date[5:].replace("-", "/")} 推薦）</h2>' + cards(latest, True))
    if exited:
        H.append("<h2>🏁 今天出場</h2>" + cards(exited, False))
    if holding:
        H.append("<h2>⏳ 還在追蹤（更早推薦）</h2>" + cards(holding, False))
    H.append('<details class="more"><summary>📘 模擬規則<span class="chev" style="margin-left:auto">›</span></summary><div class="body mute"><ul>'
             f"<li>推薦隔天起 {ENTRY_WINDOW} 個交易日內，最低價跌到進場區間上緣就算成交（開盤就更低則用開盤價）；開盤直接跌破停損不進場。</li>"
             "<li>進場後碰到停損就停損出場、碰到目標就停利出場；同一天兩個都碰到保守算停損；持有滿天數用收盤價出場。</li>"
             "<li>報酬已扣手續費、證交稅與滑價（來回約 0.785%）。盤中走勢以每日開高低收呈現，不是逐筆成交。</li></ul></div></details>")
    H.append(f'<p class="mute">{_e(DISCLAIMER)}</p></main></body></html>')
    return "\n".join(H)
