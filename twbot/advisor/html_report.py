"""每日詳細分析網頁（單一 HTML 檔，不需外部資源，手機可讀）＋ 歷史報告目錄頁。"""
from __future__ import annotations

import html
from datetime import date
from pathlib import Path

import pandas as pd

from .analyst import Pick
from .news import summarize
from .regime import Regime
from .report import DISCLAIMER

CSS = """
:root{--bg:#f3f5fa;--card:#fff;--ink:#1d2433;--mute:#6b7385;--line:#e4e7ec;--up:#e0352b;--down:#14a05a;--acc:#4f6bff;--acc2:#a35bff;--soft:#eef1ff}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--card:#181d26;--ink:#e6e9ef;--mute:#9aa3b5;--line:#283040;--up:#ff6b5e;--down:#4cc27a;--acc:#7c9bff;--acc2:#c38bff;--soft:#1f2636}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 -apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif}
main{max-width:860px;margin:0 auto;padding:0 14px 40px}
.hero{background:linear-gradient(135deg,var(--acc),var(--acc2));color:#fff;border-radius:0 0 22px 22px;padding:18px 18px 22px;margin:0 -14px 14px;box-shadow:0 8px 24px rgba(79,107,255,.25)}
.hero a{color:#fff;opacity:.85;font-size:13px;text-decoration:none}.hero h1{margin:6px 0 4px;font-size:22px}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;background:rgba(255,255,255,.22);font-size:13px;margin:4px 6px 0 0}
.pill.bear{background:#14a05a;color:#fff}.pill.bull{background:#e0352b;color:#fff}
h2{font-size:18px;margin:26px 0 10px;display:flex;align-items:center;gap:8px}h2 .count{font-size:12px;color:var(--mute);font-weight:400}
h4{margin:16px 0 6px;font-size:15px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px;margin:10px 0}
.mute{color:var(--mute);font-size:13px}.tag{display:inline-block;padding:1px 8px;border-radius:999px;background:var(--soft);font-size:12px;margin:2px 4px 2px 0}
.bull{color:var(--up)}.bear{color:var(--down)}.warn{color:#c27600}
details.stock{background:var(--card);border:1px solid var(--line);border-radius:16px;margin:10px 0;overflow:hidden;transition:box-shadow .2s,transform .2s;animation:rise .45s both}
details.stock:hover{box-shadow:0 6px 20px rgba(0,0,0,.08);transform:translateY(-1px)}
details.stock[open]{box-shadow:0 8px 26px rgba(79,107,255,.18)}
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:12px;padding:12px 14px}
summary::-webkit-details-marker{display:none}
.ring{--v:50;--c:var(--acc);flex:0 0 54px;height:54px;border-radius:50%;display:grid;place-items:center;
 background:conic-gradient(var(--c) calc(var(--v)*1%),var(--line) 0)}
.ring b{width:42px;height:42px;border-radius:50%;background:var(--card);display:grid;place-items:center;font-size:15px}
.who{flex:1;min-width:0}.who .nm{font-size:17px;font-weight:600}.who .id{color:var(--mute);font-size:13px;margin-left:6px}
.who .sub{color:var(--mute);font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.lvl{font-size:12px;padding:2px 9px;border-radius:999px;color:#fff;background:var(--mute)}.lvl.高{background:#e0352b}.lvl.中{background:#f08c00}.lvl.低{background:#8a94a6}
.chev{color:var(--mute);transition:transform .2s}details[open] .chev{transform:rotate(90deg)}
.body{padding:0 14px 14px;border-top:1px dashed var(--line)}
table{border-collapse:collapse;width:100%;font-size:14px;margin:6px 0}
th,td{border-bottom:1px solid var(--line);padding:6px;text-align:left;white-space:nowrap}th{color:var(--mute);font-weight:500}
.scroll{overflow-x:auto}.plan{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin:12px 0}
.plan div{background:var(--soft);border-radius:10px;padding:8px 10px}.plan b{display:block;font-size:18px}
.bars{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px 14px;margin:6px 0}
.bar{height:8px;border-radius:4px;background:var(--line);overflow:hidden}.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--acc),var(--acc2));animation:grow .8s ease-out both}
@keyframes grow{from{width:0!important}}
.newsbox{background:var(--soft);border-radius:12px;padding:10px 12px;margin:6px 0}
.news{list-style:none;padding:0;margin:6px 0}.news li{padding:8px 0;border-bottom:1px solid var(--line)}.news li:last-child{border:0}
.news a{color:var(--ink);text-decoration:none;font-weight:500}.news a:hover{color:var(--acc)}
.news .sm{color:var(--mute);font-size:13px;margin-top:2px}
details.more{background:var(--card);border:1px solid var(--line);border-radius:14px;margin:10px 0}
details.more>summary{font-weight:600}details.more>.body{border-top:1px dashed var(--line);padding-top:8px}
details.sub{margin:8px 0}details.sub>summary{padding:6px 0;color:var(--acc);font-size:14px}
.empty{text-align:center;padding:18px;color:var(--mute)}
ul{padding-left:20px;margin:6px 0}a{color:var(--acc)}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _pct(x, d=1) -> str:
    return "-" if x is None or pd.isna(x) else f"{x:+.{d}%}"


def _bar(label, v) -> str:
    v = 0.0 if v is None or pd.isna(v) else float(v)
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


def _ring(v: float, color: str = "var(--acc)") -> str:
    v = max(0.0, min(float(v), 100.0))
    return f'<div class="ring" style="--v:{v:.0f};--c:{color}"><b>{v:.0f}</b></div>'


def _ring_color(v: float) -> str:
    return "#e0352b" if v >= 75 else ("#f08c00" if v >= 60 else "#8a94a6")


def _news_html(news: list[dict] | None, nsum: dict | None, summary_only: bool = False) -> str:
    nsum = nsum or summarize(news or [])
    lean = nsum.get("lean", "")
    lc = "bull" if lean == "偏多" else ("bear" if lean == "偏空" else "")
    chips = "".join(f'<span class="tag">{_e(t)} ×{c}</span>' for t, c in nsum.get("topics", []))
    top = (f'<h4>📰 新聞摘要 <span class="{lc}" style="font-size:13px">{_e(lean)}</span></h4>'
           f'<div class="newsbox">{_e(nsum["text"])}<div>{chips}</div></div>')
    if summary_only:
        return top
    H = [f'<h4>🗞 相關新聞（{len(news or [])} 則，已去重複）</h4>'] if news else []
    if news:
        li = []
        for n in news:
            t = n.get("tone", "中性")
            cls = "bull" if t == "利多" else ("bear" if t == "利空" else "")
            srcs = "、".join(n.get("sources") or [n.get("source", "")])
            more = f'・{n["count"]} 則報導' if n.get("count", 1) > 1 else ""
            sm = f'<div class="sm">{_e(n["summary"])}</div>' if n.get("summary") else ""
            rel = '<span class="tag">同產業</span>' if n.get("related") else ""
            li.append(f'<li><span class="tag {cls}">{_e(t)}</span>{rel}<a href="{_e(n.get("link", ""))}" target="_blank" rel="noopener">{_e(n["title"])}</a>'
                      f'{sm}<div class="mute">{_e(srcs)} · {_e(n.get("date", ""))}{more}</div></li>')
        H.append('<ul class="news">' + "".join(li) + "</ul>")
    H.append('<div class="mute">來源：FinMind、Yahoo 股市、鉅亨網；標題相似的只留一則。利多／利空只看標題關鍵字，請點原文確認。</div>')
    return "".join(H)


def _detail(p: Pick, news: list[dict] | None, nsum: dict | None) -> str:
    H = [_news_html(news, nsum, summary_only=True), '<div class="plan">'
         f'<div><span class="mute">收盤</span><b>{p.close:.2f}</b></div>'
         f'<div><span class="mute">進場區間</span><b>{p.buy_low:g}~{p.buy_high:g}</b></div>'
         f'<div><span class="mute">停損</span><b class="bear">{p.stop:g}</b><span class="mute">{p.stop / p.close - 1:+.1%}</span></div>'
         f'<div><span class="mute">目標</span><b class="bull">{p.target:g}</b><span class="mute">{p.target / p.close - 1:+.1%}</span></div>'
         f'<div><span class="mute">最長持有</span><b>{p.hold_days} 日</b></div></div>',
         f'<div class="mute">訊號：{_e(p.signals)}</div>',
         "<h4>💡 為什麼值得看</h4><ul>" + "".join(f"<li>{_e(x)}</li>" for x in explain(p)) + "</ul>"]
    parts = p.extra.get("mis_parts")
    if parts:
        H.append("<h4>🎯 錯殺可能性怎麼算</h4><div class='bars'>" + "".join(_bar(k, v) for k, v in parts.items()) + "</div>"
                 '<div class="mute">財報 35%、跌幅 15%、跟著大盤跌 15%、新聞不偏空 15%、止跌／法人回補 20%。分數越高越像「好公司被大盤拖下去」。</div>')
    H.append("<h4>📊 分數</h4><div class='bars'>" + _bar("總分", p.total) + _bar("技術", p.tech) + _bar("財報", p.fund) + _bar("歷史", p.hist) + "</div>")
    if p.risk_flags:
        H.append("<h4>⚠️ 風險提醒</h4><ul>" + "".join(f'<li class="warn">{_e(f)}</li>' for f in p.risk_flags) + "</ul>")
    H.append(_news_html(news, nsum))
    rv = p.review
    if rv is not None and rv.knn is not None and len(rv.knn.horizon_stats):
        hs = rv.knn.horizon_stats
        rows = "".join(f"<tr><td>{_e(k)}</td><td>{int(r['樣本'])}</td><td>{r['勝率']:.0%}</td><td>{_pct(r['平均報酬'])}</td>"
                       f"<td>{_pct(r['中位數'])}</td><td>{_pct(r['P10'])}</td><td>{_pct(r['P90'])}</td></tr>"
                       for k, r in hs.iterrows() if r.get("樣本", 0))
        H.append(f'<h4>🔁 相似情境回測（最像的 {rv.knn.n} 次，已扣成本）</h4><div class="scroll"><table>'
                 f"<tr><th>持有</th><th>樣本</th><th>勝率</th><th>平均</th><th>中位數</th><th>最差一成</th><th>最好一成</th></tr>{rows}</table></div>")
        a = rv.knn.analogs
        if len(a):
            H.append(f'<div class="mute">20 日內最大回檔中位數 {_pct(a["MAE20"].median())}、最大漲幅中位數 {_pct(a["MFE20"].median())}</div>')
            top = a.head(8)
            H.append('<details class="sub"><summary>▸ 最像的歷史時點</summary><div class="scroll"><table><tr><th>日期</th><th>5 日</th><th>10 日</th><th>20 日</th><th>20 日內最大回檔</th></tr>' +
                     "".join(f"<tr><td>{pd.Timestamp(d):%Y-%m-%d}</td><td>{_pct(r['r5'])}</td><td>{_pct(r['r10'])}</td><td>{_pct(r['r20'])}</td>"
                             f"<td>{_pct(r['MAE20'])}</td></tr>" for d, r in top.iterrows()) + "</table></div></details>")
        rt = rv.knn.rule_table
        if len(rt):
            rt = rt.sort_values("平均報酬", ascending=False).head(5)
            H.append('<details class="sub"><summary>▸ 出場規則比較（前 5 名）</summary><div class="scroll"><table><tr><th>停損</th><th>停利</th><th>最長</th><th>勝率</th><th>平均</th><th>最差一成</th><th>平均持有</th></tr>' +
                     "".join(_rule_row(r) for _, r in rt.iterrows()) + "</table></div></details>")
    if rv is not None and rv.same_signal is not None and rv.same_signal.n:
        name = "歷史上同樣超跌" if p.kind == "rebound" else "歷史上同樣訊號"
        from .similarity import summarize_text
        H.append(f"<h4>{name}</h4><p>{_e(summarize_text(rv.same_signal))}</p>")
    if rv is not None and rv.strategy_stats:
        H.append("<details class='sub'><summary>▸ 策略回測（這檔的歷史交易）</summary><ul>" + "".join(
            f"<li>{_e(n)}：{st['交易次數']} 筆，勝率 {st['勝率']:.0%}，每筆平均 {_pct(st['平均每筆報酬'])}，平均持有 {st['平均持有天數']:.0f} 日</li>"
            for n, st in rv.strategy_stats.items() if "勝率" in st) + "</ul></details>")
    if p.fundamental is not None and p.fundamental.metrics:
        m = p.fundamental.metrics
        fmt = {k: (f"{v:.1%}" if isinstance(v, float) and ("率" in k or "年增" in k or "負債比" in k or "變化" in k) and abs(v) < 20
                   else (f"{v / 1e8:,.1f} 億" if isinstance(v, float) and abs(v) >= 1e6 else (f"{v:.2f}" if isinstance(v, float) else v)))
               for k, v in m.items()}
        H.append('<details class="sub"><summary>▸ 財報拆解</summary><div class="scroll"><table>' +
                 "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in fmt.items()) + "</table></div></details>")
    H.append(f'<div class="mute">K 線：<a href="https://tw.stock.yahoo.com/quote/{_e(p.stock_id)}/technical-analysis" target="_blank" rel="noopener">Yahoo 股市</a></div>')
    return "\n".join(H)


def pick_card(p: Pick, i: int, news: list[dict] | None, nsum: dict | None = None, open_: bool = False) -> str:
    if p.kind == "rebound" and "mis_score" in p.extra:
        v, lab = p.extra["mis_score"], p.extra.get("mis_label", "")
        ring = _ring(v, _ring_color(v))
        sub = f'錯殺可能性 {v:.0f}%・反彈分 {p.total:.0f}'
        badge = f'<span class="lvl {_e(lab)}">{_e(lab)}</span>'
    else:
        ring = _ring(p.total)
        sub = f"進場 {p.buy_low:g}~{p.buy_high:g}・停損 {p.stop:g}・目標 {p.target:g}"
        badge = '<span class="lvl 高">觀察</span>'
    return (f'<details class="stock" id="s{_e(p.stock_id)}" style="animation-delay:{i * 60}ms"{" open" if open_ else ""}>'
            f'<summary>{ring}<div class="who"><span class="nm">{_e(p.name)}</span><span class="id">{_e(p.stock_id)}</span>'
            f'<div class="sub">{_e(sub)}</div></div>{badge}<span class="chev">›</span></summary>'
            f'<div class="body">{_detail(p, news, nsum)}</div></details>')


def build_html(day: date, regime: Regime, chosen: list[Pick], rest: list[Pick], rb_chosen: list[Pick],
               rb_rest: list[Pick], watch: pd.DataFrame, news: dict[str, list[dict]], n_scan: int, n_rb: int,
               news_sum: dict[str, dict] | None = None) -> str:
    news_sum = news_sum or {}
    cls = "bull" if regime.label == "多頭" else ("bear" if regime.label == "空頭" else "")
    H = [f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
         f"<title>台股每日觀察 {day:%Y-%m-%d}</title><style>{CSS}</style></head><body><main>",
         f'<div class="hero"><a href="index.html">← 所有日期</a><h1>台股每日觀察 {day:%m/%d}</h1>'
         f'<span class="pill {cls}">大盤 {_e(regime.label)}</span><span class="pill">觀察股 {len(chosen)} 檔</span>'
         f'<span class="pill">錯殺候選 {len(rb_chosen) + len(rb_rest)} 檔</span>'
         f'<div style="font-size:13px;opacity:.9;margin-top:6px">{_e(regime.line())}</div></div>']
    if chosen:
        H.append(f'<h2>📈 今日觀察名單 <span class="count">點開看細節</span></h2>')
        H.append("".join(pick_card(p, i, news.get(p.stock_id), news_sum.get(p.stock_id)) for i, p in enumerate(chosen, 1)))
    else:
        H.append(f'<div class="card empty">今天沒有股票達到順勢門檻（{_e(regime.label)}要 {regime.min_score:.0f} 分），建議觀望。<br>下面是大盤急跌時可能被錯殺的股票。</div>')
    rb = sorted(rb_chosen + rb_rest, key=lambda p: -p.extra.get("mis_score", p.total))
    if rb:
        H.append('<h2>🔄 錯殺候選 <span class="count">依錯殺可能性排序・部位減半、嚴守停損</span></h2>')
        H.append("".join(pick_card(p, i, news.get(p.stock_id), news_sum.get(p.stock_id)) for i, p in enumerate(rb, 1)))
    elif not chosen:
        H.append('<div class="card empty">今天也沒有符合條件的錯殺反彈股。</div>')
    if watch is not None and len(watch):
        H.append(f'<details class="more"><summary>👀 觀望名單（{len(watch)} 檔）<span class="chev" style="margin-left:auto">›</span></summary><div class="body scroll"><table><tr><th>代號</th><th>名稱</th><th>類型</th><th>加入日</th><th>加入價</th><th>現價</th><th>分數</th><th>天數</th><th>還差什麼</th></tr>' +
                 "".join(f"<tr><td>{_e(r['stock_id'])}</td><td>{_e(r['name'])}</td><td>{'反彈' if r['kind'] == 'rebound' else '順勢'}</td>"
                         f"<td>{_e(r['added'])}</td><td>{float(r['added_close']):.2f}</td><td>{float(r['last_close']):.2f}</td>"
                         f"<td>{float(r['last_score']):.0f}</td><td>{int(r['days'])}</td><td style='white-space:normal'>{_e(r['missing'])}</td></tr>"
                         for _, r in watch.iterrows()) + "</table></div></details>")
    if rest:
        H.append(f'<details class="more"><summary>🗂 其他分析過的順勢候選（{len(rest)} 檔）<span class="chev" style="margin-left:auto">›</span></summary><div class="body scroll"><table><tr><th>代號</th><th>名稱</th><th>總分</th><th>技術</th><th>財報</th><th>歷史</th><th>訊號</th></tr>' +
                 "".join(f"<tr><td>{_e(p.stock_id)}</td><td>{_e(p.name)}</td><td>{p.total:.0f}</td>"
                         f"<td>{p.tech:.0f}</td><td>{p.fund:.0f}</td><td>{p.hist:.0f}</td><td>{_e(p.signals)}</td></tr>"
                         for p in sorted(rest, key=lambda x: -x.total)) + "</table></div></details>")
    H.append('<details class="more"><summary>📘 方法說明<span class="chev" style="margin-left:auto">›</span></summary><div class="body mute"><ul>'
             f"<li>今天掃描全市場上市櫃普通股：順勢候選 {n_scan} 檔、超跌股 {n_rb} 檔。</li>"
             "<li>掃盤：量增突破、法人連買、投信認養、多頭排列、回測月線、營收年增 ≥20%。</li>"
             "<li>相似情境回測：用 16 個技術、籌碼、營收特徵，在該股 2012 年以來的歷史找最像今天的時點（同一波行情只算一次），假設隔天開盤買進，統計之後的報酬；已扣手續費、證交稅與滑價。</li>"
             "<li>總分 = 技術 35% + 財報 25% + 歷史 40% − 風險扣分；錯殺反彈分 = 技術 25% + 財報 35% + 歷史 40%（看 10 日）。</li>"
             "<li>錯殺可能性 = 財報 35% + 跌幅 15% + 跟著大盤跌 15% + 新聞不偏空 15% + 止跌／法人回補 20%。</li>"
             "<li>新聞來自 FinMind、Yahoo 股市、鉅亨網，近 3 日，標題相似的合併成一則。</li></ul></div></details>")
    H.append(f'<p class="mute">{_e(DISCLAIMER)}</p></main></body></html>')
    return "\n".join(H)


def build_index(site_dir: Path) -> str:
    pages = sorted((p.stem for p in site_dir.glob("20??-??-??.html")), reverse=True)
    reviews = {p.stem[7:] for p in site_dir.glob("review-20??-??-??.html")}
    days = sorted(set(pages) | reviews, reverse=True)
    items = "".join(
        f'<li>{d}　' + (f'<a href="{d}.html">📈 觀察股</a>' if d in pages else "") +
        ("　" if d in pages and d in reviews else "") + (f'<a href="review-{d}.html">📋 收盤復盤</a>' if d in reviews else "") + "</li>"
        for d in days)
    latest = (f'<a href="{pages[0]}.html">最新觀察股 →</a>' if pages else "") + (
        f'　<a href="review-{max(reviews)}.html">最新復盤 →</a>' if reviews else "")
    return (f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>台股每日觀察</title><style>{CSS}</style></head><body><main><div class='hero'><h1>台股每日觀察</h1>"
            f"<span class='pill'>觀察股 每個交易日 21:30</span><span class='pill'>收盤復盤 15:05</span></div>"
            f'<div class="card">{latest}</div>'
            f'<div class="card"><ul>{items}</ul></div><p class="mute">{_e(DISCLAIMER)}</p></main></body></html>')


def write_site(site_dir: Path, day: date, page: str) -> Path:
    site_dir.mkdir(parents=True, exist_ok=True)
    path = site_dir / f"{day:%Y-%m-%d}.html"
    path.write_text(page, encoding="utf-8")
    (site_dir / "index.html").write_text(build_index(site_dir), encoding="utf-8")
    (site_dir / ".nojekyll").write_text("")
    return path
