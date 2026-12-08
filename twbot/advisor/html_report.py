"""每日詳細分析網頁（單一 HTML 檔，不需外部資源，手機可讀）＋ 歷史報告目錄頁。"""
from __future__ import annotations

import html
from datetime import date
from pathlib import Path

import pandas as pd

from .analyst import Pick
from .news import tone_summary
from .regime import Regime
from .report import DISCLAIMER

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2433;--mute:#6b7385;--line:#e4e7ec;--up:#d93025;--down:#188038;--acc:#2f5bea}
@media (prefers-color-scheme:dark){:root{--bg:#12151b;--card:#1b2029;--ink:#e6e9ef;--mute:#9aa3b5;--line:#2a313d;--up:#ff6b5e;--down:#4cc27a;--acc:#7c9bff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:8px 0}h2{font-size:18px;margin:28px 0 10px;border-left:4px solid var(--acc);padding-left:8px}
h3{font-size:17px;margin:0 0 6px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:12px 0}
.mute{color:var(--mute);font-size:13px}.tag{display:inline-block;padding:1px 8px;border-radius:999px;background:var(--bg);border:1px solid var(--line);font-size:12px;margin:2px 4px 2px 0}
.bull{color:var(--up)}.bear{color:var(--down)}table{border-collapse:collapse;width:100%;font-size:14px;margin:6px 0}
th,td{border-bottom:1px solid var(--line);padding:6px 6px;text-align:left;white-space:nowrap}th{color:var(--mute);font-weight:500}
.scroll{overflow-x:auto}.plan{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:10px 0}
.plan div{background:var(--bg);border-radius:8px;padding:8px}.plan b{display:block;font-size:18px}
.bar{height:8px;border-radius:4px;background:var(--line);overflow:hidden}.bar i{display:block;height:100%;background:var(--acc)}
.scores{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:8px 0}
ul{padding-left:20px;margin:6px 0}a{color:var(--acc)}.warn{color:#b26a00}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _pct(x, d=1) -> str:
    return "-" if x is None or pd.isna(x) else f"{x:+.{d}%}"


def _bar(label, v) -> str:
    return f'<div><span class="mute">{label} {v:.0f}</span><div class="bar"><i style="width:{max(0, min(v, 100)):.0f}%"></i></div></div>'


def _rule_row(r) -> str:
    take = "-" if pd.isna(r["停利"]) else f"{r['停利']:.0%}"
    return (f"<tr><td>{r['停損']:.0%}</td><td>{take}</td><td>{int(r['最長持有'])} 日</td><td>{r['勝率']:.0%}</td>"
            f"<td>{_pct(r['平均報酬'])}</td><td>{_pct(r['P10'])}</td><td>{r['平均持有天數']:.0f} 日</td></tr>")


def explain(p: Pick) -> list[str]:
    """把分數翻成白話理由。"""
    out = []
    if p.kind == "rebound":
        out.append(f"這檔近期跟著大盤急跌，出現「{p.signals}」，屬於短線搶反彈，不是長抱的波段單。")
    else:
        out.append(f"技術面出現「{p.signals}」，屬於順勢波段。")
    rv = p.review
    if rv is not None and rv.knn is not None and rv.knn.n and "持有20日" in rv.knn.horizon_stats.index:
        h = rv.knn.horizon_stats.loc["持有20日"]
        key = "持有10日" if p.kind == "rebound" else "持有20日"
        hh = rv.knn.horizon_stats.loc[key]
        out.append(f"回顧這檔股票自己的歷史，和今天技術、籌碼、營收狀態最像的 {rv.knn.n} 次，之後{key[2:]}上漲機率 {hh['勝率']:.0%}，"
                   f"平均 {hh['平均報酬']:+.1%}；最好的一成 {hh['P90']:+.1%}、最差的一成 {hh['P10']:+.1%}。")
        if h["勝率"] < 0.5:
            out.append("⚠️ 歷史相似情境的勝率不到五成，分數主要來自技術或財報，要更嚴格停損。")
    if p.fundamental is not None:
        f = p.fundamental
        if f.good:
            out.append("財報亮點：" + "、".join(f.good) + "。")
        if f.bad:
            out.append("財報疑慮：" + "、".join(f.bad) + "。")
    if p.exit_rule:
        out.append(f"出場：歷史上表現最好的規則是「{p.exit_rule}」，所以停損設在 {p.stop:g}、目標 {p.target:g}。")
    return out


def pick_card(p: Pick, i: int, news: list[dict] | None) -> str:
    kind = "🔄 錯殺反彈" if p.kind == "rebound" else "📈 順勢波段"
    H = [f'<div class="card" id="s{p.stock_id}"><h3>{i}. {_e(p.stock_id)} {_e(p.name)} <span class="tag">{kind}</span> '
         f'<span class="tag">總分 {p.total:.0f}</span></h3>',
         f'<div class="mute">訊號：{_e(p.signals)}</div>',
         '<div class="scores">' + _bar("技術", p.tech) + _bar("財報", p.fund) + _bar("歷史", p.hist) + "</div>",
         '<div class="plan">'
         f'<div><span class="mute">收盤</span><b>{p.close:.2f}</b></div>'
         f'<div><span class="mute">進場區間</span><b>{p.buy_low:g}~{p.buy_high:g}</b></div>'
         f'<div><span class="mute">停損</span><b class="bear">{p.stop:g}</b><span class="mute">{p.stop / p.close - 1:+.1%}</span></div>'
         f'<div><span class="mute">目標</span><b class="bull">{p.target:g}</b><span class="mute">{p.target / p.close - 1:+.1%}</span></div>'
         f'<div><span class="mute">最長持有</span><b>{p.hold_days} 日</b></div></div>',
         "<h4>為什麼入選</h4><ul>" + "".join(f"<li>{_e(x)}</li>" for x in explain(p)) + "</ul>"]
    if p.risk_flags:
        H.append("<h4>風險提醒</h4><ul>" + "".join(f'<li class="warn">{_e(f)}</li>' for f in p.risk_flags) + "</ul>")
    rv = p.review
    if rv is not None and rv.knn is not None and len(rv.knn.horizon_stats):
        hs = rv.knn.horizon_stats
        rows = "".join(f"<tr><td>{_e(k)}</td><td>{int(r['樣本'])}</td><td>{r['勝率']:.0%}</td><td>{_pct(r['平均報酬'])}</td>"
                       f"<td>{_pct(r['中位數'])}</td><td>{_pct(r['P10'])}</td><td>{_pct(r['P90'])}</td></tr>"
                       for k, r in hs.iterrows() if r.get("樣本", 0))
        H.append(f'<h4>相似情境回測（最像的 {rv.knn.n} 次，已扣交易成本）</h4><div class="scroll"><table>'
                 f"<tr><th>持有</th><th>樣本</th><th>勝率</th><th>平均</th><th>中位數</th><th>最差一成</th><th>最好一成</th></tr>{rows}</table></div>")
        a = rv.knn.analogs
        if len(a):
            H.append(f'<div class="mute">20 日內最大回檔中位數 {_pct(a["MAE20"].median())}、最大漲幅中位數 {_pct(a["MFE20"].median())}</div>')
            top = a.head(8)
            H.append('<div class="scroll"><table><tr><th>最像的歷史時點</th><th>5 日</th><th>10 日</th><th>20 日</th><th>20 日內最大回檔</th></tr>' +
                     "".join(f"<tr><td>{pd.Timestamp(d):%Y-%m-%d}</td><td>{_pct(r['r5'])}</td><td>{_pct(r['r10'])}</td><td>{_pct(r['r20'])}</td>"
                             f"<td>{_pct(r['MAE20'])}</td></tr>" for d, r in top.iterrows()) + "</table></div>")
        rt = rv.knn.rule_table
        if len(rt):
            rt = rt.sort_values("平均報酬", ascending=False).head(5)
            H.append('<h4>出場規則比較（前 5 名）</h4><div class="scroll"><table><tr><th>停損</th><th>停利</th><th>最長</th><th>勝率</th><th>平均</th><th>最差一成</th><th>平均持有</th></tr>' +
                     "".join(_rule_row(r) for _, r in rt.iterrows()) + "</table></div>")
    if rv is not None and rv.same_signal is not None and rv.same_signal.n:
        name = "歷史上同樣超跌" if p.kind == "rebound" else "歷史上同樣訊號"
        from .similarity import summarize_text
        H.append(f"<h4>{name}</h4><p>{_e(summarize_text(rv.same_signal))}</p>")
    if rv is not None and rv.strategy_stats:
        H.append("<h4>策略回測（這檔股票的歷史交易）</h4><ul>" + "".join(
            f"<li>{_e(n)}：{st['交易次數']} 筆，勝率 {st['勝率']:.0%}，每筆平均 {_pct(st['平均每筆報酬'])}，平均持有 {st['平均持有天數']:.0f} 日</li>"
            for n, st in rv.strategy_stats.items() if "勝率" in st) + "</ul>")
    if p.fundamental is not None and p.fundamental.metrics:
        m = p.fundamental.metrics
        fmt = {k: (f"{v:.1%}" if isinstance(v, float) and ("率" in k or "年增" in k or "負債比" in k or "變化" in k) and abs(v) < 20
                   else (f"{v / 1e8:,.1f} 億" if isinstance(v, float) and abs(v) >= 1e6 else (f"{v:.2f}" if isinstance(v, float) else v)))
               for k, v in m.items()}
        H.append('<h4>財報拆解</h4><div class="scroll"><table>' +
                 "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in fmt.items()) + "</table></div>")
    H.append(f"<h4>相關新聞</h4><div class='mute'>{_e(tone_summary(news or []))}</div>")
    if news:
        H.append("<ul>" + "".join(
            f'<li><span class="tag {"bull" if n["tone"] == "利多" else ("bear" if n["tone"] == "利空" else "")}">{_e(n["tone"])}</span>'
            f'<a href="{_e(n["link"])}" target="_blank" rel="noopener">{_e(n["title"])}</a> '
            f'<span class="mute">{_e(n["source"])} {_e(n["date"])}</span></li>' for n in news) + "</ul>")
    H.append(f'<div class="mute">K 線：<a href="https://tw.stock.yahoo.com/quote/{_e(p.stock_id)}/technical-analysis" target="_blank" rel="noopener">Yahoo 股市</a></div>')
    H.append("</div>")
    return "\n".join(H)


def build_html(day: date, regime: Regime, chosen: list[Pick], rest: list[Pick], rb_chosen: list[Pick],
               rb_rest: list[Pick], watch: pd.DataFrame, news: dict[str, list[dict]], n_scan: int, n_rb: int) -> str:
    cls = "bull" if regime.label == "多頭" else ("bear" if regime.label == "空頭" else "")
    H = [f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
         f"<title>台股每日觀察 {day:%Y-%m-%d}</title><style>{CSS}</style></head><body><main>",
         f'<div class="mute"><a href="index.html">← 所有日期</a></div><h1>台股每日觀察 {day:%Y-%m-%d}</h1>',
         f'<div class="card"><b>大盤：<span class="{cls}">{_e(regime.label)}</span></b>　{_e(regime.line())}<br>'
         f'<span class="mute">今天順勢最多推薦 {regime.max_picks} 檔、門檻 {regime.min_score:.0f} 分；全市場候選 {n_scan} 檔、超跌股 {n_rb} 檔。</span></div>']
    H.append("<h2>📈 今日觀察股</h2>")
    H.append("".join(pick_card(p, i, news.get(p.stock_id)) for i, p in enumerate(chosen, 1)) or
             '<div class="card">今天沒有股票達到門檻，建議觀望。</div>')
    H.append("<h2>🔄 錯殺反彈（部位減半、嚴守停損）</h2>")
    H.append("".join(pick_card(p, i, news.get(p.stock_id)) for i, p in enumerate(rb_chosen, 1)) or
             '<div class="card">今天沒有符合條件的反彈股。</div>')
    if watch is not None and len(watch):
        H.append('<h2>👀 觀望名單</h2><div class="card scroll"><table><tr><th>代號</th><th>名稱</th><th>類型</th><th>加入日</th><th>加入價</th><th>現價</th><th>分數</th><th>天數</th><th>還差什麼</th></tr>' +
                 "".join(f"<tr><td>{_e(r['stock_id'])}</td><td>{_e(r['name'])}</td><td>{'反彈' if r['kind'] == 'rebound' else '順勢'}</td>"
                         f"<td>{_e(r['added'])}</td><td>{float(r['added_close']):.2f}</td><td>{float(r['last_close']):.2f}</td>"
                         f"<td>{float(r['last_score']):.0f}</td><td>{int(r['days'])}</td><td style='white-space:normal'>{_e(r['missing'])}</td></tr>"
                         for _, r in watch.iterrows()) + "</table></div>")
    others = rest + rb_rest
    if others:
        H.append('<h2>其他深入分析過的候選</h2><div class="card scroll"><table><tr><th>代號</th><th>名稱</th><th>類型</th><th>總分</th><th>技術</th><th>財報</th><th>歷史</th><th>訊號</th></tr>' +
                 "".join(f"<tr><td>{_e(p.stock_id)}</td><td>{_e(p.name)}</td><td>{'反彈' if p.kind == 'rebound' else '順勢'}</td><td>{p.total:.0f}</td>"
                         f"<td>{p.tech:.0f}</td><td>{p.fund:.0f}</td><td>{p.hist:.0f}</td><td>{_e(p.signals)}</td></tr>"
                         for p in sorted(others, key=lambda x: -x.total)) + "</table></div>")
    H.append('<h2>方法說明</h2><div class="card mute"><ul>'
             "<li>掃盤：全市場上市櫃普通股，量增突破、法人連買、投信認養、多頭排列、回測月線、營收年增 ≥20%。</li>"
             "<li>相似情境回測：用 16 個技術、籌碼、營收特徵，在該股 2012 年以來的歷史找最像今天的時點（同一波行情只算一次），假設隔天開盤買進，統計之後的報酬；已扣手續費、證交稅與滑價。</li>"
             "<li>總分 = 技術 35% + 財報 25% + 歷史 40% − 風險扣分；錯殺反彈 = 技術 25% + 財報 35% + 歷史 40%（看 10 日）。</li>"
             "<li>新聞利多／利空只用標題關鍵字粗略判斷，請點進原文確認。</li></ul></div>")
    H.append(f'<p class="mute">{_e(DISCLAIMER)}</p></main></body></html>')
    return "\n".join(H)


def build_index(site_dir: Path) -> str:
    pages = sorted((p.stem for p in site_dir.glob("20??-??-??.html")), reverse=True)
    items = "".join(f'<li><a href="{d}.html">{d}</a></li>' for d in pages)
    return (f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>台股每日觀察</title><style>{CSS}</style></head><body><main><h1>台股每日觀察</h1>"
            f'<div class="card"><a href="{pages[0] if pages else ""}.html">最新一期 →</a></div>'
            f'<div class="card"><ul>{items}</ul></div><p class="mute">{_e(DISCLAIMER)}</p></main></body></html>')


def write_site(site_dir: Path, day: date, page: str) -> Path:
    site_dir.mkdir(parents=True, exist_ok=True)
    path = site_dir / f"{day:%Y-%m-%d}.html"
    path.write_text(page, encoding="utf-8")
    (site_dir / "index.html").write_text(build_index(site_dir), encoding="utf-8")
    (site_dir / ".nojekyll").write_text("")
    return path
