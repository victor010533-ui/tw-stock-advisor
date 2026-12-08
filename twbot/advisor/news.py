"""新聞：FinMind、Yahoo 股市、鉅亨網三個來源合併，去除重複，產生摘要。

- FinMind TaiwanStockNews：免費，一次只能抓一天（不能帶 end_date）。
- Yahoo 股市 RSS：https://tw.stock.yahoo.com/rss?s=代號
- 鉅亨網：關鍵字搜尋 API（用公司名稱）
任一來源失敗就略過，不影響其他來源。
"""
from __future__ import annotations

import html as _html
import re
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import pandas as pd
import requests

from ..data.finmind import FinMindClient

NEWS_DS = "TaiwanStockNews"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}
YAHOO_RSS = "https://tw.stock.yahoo.com/rss?s={sid}"
CNYES_SEARCH = "https://ess.api.cnyes.com/ess/api/v1/news/keyword?q={q}&limit=30&page=1"

POS = ["創新高", "新高", "成長", "大增", "看好", "上修", "調升", "受惠", "強勁", "接單", "擴產", "利多", "漲停", "買超",
       "獲利", "旺", "爆發", "攀升", "翻倍", "轉盈", "突破", "回補", "加碼", "樂觀", "優於預期"]
NEG = ["衰退", "下修", "調降", "虧損", "利空", "跌停", "賣超", "減產", "砍單", "疑慮", "警示", "處置", "下滑", "保守",
       "裁員", "重挫", "暴跌", "失守", "轉虧", "減碼", "低於預期", "示警", "看淡", "賣壓", "崩"]
TOPICS = {"營收": ["營收"], "獲利/EPS": ["EPS", "獲利", "淨利", "毛利"], "法人買賣": ["外資", "投信", "法人", "自營商"],
          "法說/展望": ["法說", "展望", "財測", "指引"], "AI/伺服器": ["AI", "伺服器", "輝達", "NVIDIA", "GB"],
          "股利": ["股利", "除息", "除權", "配息"], "目標價/評等": ["目標價", "評等", "調升", "調降"],
          "接單/產能": ["接單", "訂單", "擴產", "產能", "出貨"]}
JUNK = re.compile(r"個股概覽|股價走勢|即時股價|技術分析圖|股價行情|基本資料")  # 報價頁、資料頁，不是新聞
SUFFIX = re.compile(r"\s*[-|｜]\s*(鉅亨網|Yahoo.*|經濟日報|工商時報|中時.*|自由.*|MoneyDJ.*|聯合.*|ETtoday.*|財訊.*|商周.*|Anue.*)$")


def _clean(text, n: int = 160) -> str:
    """去掉 HTML 標籤與 &#10; 之類的符號，只留前 n 字。"""
    t = _html.unescape(re.sub(r"<[^>]+>", " ", _html.unescape(str(text or ""))))
    t = re.sub(r"\s+", " ", t).strip()
    return t[:n] + ("…" if len(t) > n else "")


def tone(title: str) -> str:
    p = sum(w in title for w in POS)
    n = sum(w in title for w in NEG)
    return "利多" if p > n else ("利空" if n > p else "中性")


def _norm(title: str) -> str:
    t = SUFFIX.sub("", title)
    return re.sub(r"[\s\W_]+", "", t)


def _norm_title(title: str) -> str:
    return SUFFIX.sub("", title).strip()


def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


def similar(a: str, b: str, th: float = 0.5) -> bool:
    A, B = _bigrams(_norm(a)), _bigrams(_norm(b))
    return len(A & B) / max(1, min(len(A), len(B))) >= th


def dedupe(items: list[dict]) -> list[dict]:
    """標題相似（字元雙字組重疊 ≥50%）視為同一則，保留最早出現的，並記錄有幾家媒體報導、來源清單。"""
    out: list[dict] = []
    for it in sorted(items, key=lambda x: x["date"]):
        hit = next((o for o in out if similar(o["title"], it["title"])), None)
        if hit:
            hit["count"] += 1
            if not hit.get("summary") and it.get("summary"):
                hit["summary"] = it["summary"]
            if it["source"] and it["source"] not in hit["sources"]:
                hit["sources"].append(it["source"])
            continue
        it = dict(it, count=1, sources=[it["source"]] if it["source"] else [])
        it.setdefault("summary", "")
        out.append(it)
    return sorted(out, key=lambda x: (x["count"], x["date"]), reverse=True)


# ---------------- 來源 ----------------
def from_finmind(client: FinMindClient, sid: str, asof, days: int) -> list[dict]:
    rows = []
    for i in range(days):
        d = (pd.Timestamp(asof) - pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        try:
            df = client.fetch_day(NEWS_DS, sid, d)
        except RuntimeError as e:
            if "402" in str(e):
                raise
            continue
        for _, r in (df if df is not None else pd.DataFrame()).iterrows():
            title = str(r.get("title", "")).strip()
            if title:
                rows.append({"date": str(r.get("date", d))[:16], "title": title,
                             "source": str(r.get("source", "") or "FinMind"), "link": str(r.get("link", ""))})
    return rows


def from_yahoo(sid: str, since: pd.Timestamp, session: requests.Session | None = None) -> list[dict]:
    s = session or requests
    try:
        r = s.get(YAHOO_RSS.format(sid=sid), headers=UA, timeout=20)
        if r.status_code != 200 or "<rss" not in r.text[:500]:
            return []
        root = ET.fromstring(r.content)
    except (requests.RequestException, ET.ParseError):
        return []
    rows = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        try:
            dt = pd.Timestamp(parsedate_to_datetime(it.findtext("pubDate") or "")).tz_convert("Asia/Taipei").tz_localize(None)
        except (TypeError, ValueError):
            dt = pd.NaT
        if not title or (pd.notna(dt) and dt < since):
            continue
        rows.append({"date": dt.strftime("%Y-%m-%d %H:%M") if pd.notna(dt) else "", "title": title,
                     "source": "Yahoo股市", "link": (it.findtext("link") or "").strip(),
                     "summary": _clean(it.findtext("description") or "")})
    return rows


def from_cnyes(name: str, since: pd.Timestamp, session: requests.Session | None = None) -> list[dict]:
    if not name:
        return []
    s = session or requests
    js = {}
    for attempt in range(2):  # 鉅亨偶爾回 500，重試一次
        try:
            r = s.get(CNYES_SEARCH.format(q=requests.utils.quote(name)), headers=UA, timeout=20)
            if r.status_code == 200:
                js = r.json()
                break
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2)
    items = (js.get("data") or {}).get("items") or js.get("items") or []
    rows = []
    for it in items:
        title = re.sub(r"<[^>]+>", "", str(it.get("title", ""))).strip()
        ts = it.get("publishAt") or it.get("publish_at")
        try:
            dt = pd.Timestamp(int(ts), unit="s", tz="UTC").tz_convert("Asia/Taipei").tz_localize(None)
        except (TypeError, ValueError):
            dt = pd.NaT
        if not title or (pd.notna(dt) and dt < since):
            continue
        nid = it.get("newsId") or it.get("id")
        rows.append({"date": dt.strftime("%Y-%m-%d %H:%M") if pd.notna(dt) else "", "title": title,
                     "source": "鉅亨網", "link": f"https://news.cnyes.com/news/id/{nid}" if nid else "",
                     "summary": _clean(it.get("summary", ""))})
    return rows


def recent_news(client: FinMindClient, sid: str, asof, name: str = "", days: int = 3, limit: int = 10) -> list[dict]:
    since = pd.Timestamp(asof) - pd.Timedelta(days=days - 1)
    rows = from_finmind(client, sid, asof, days) + from_yahoo(sid, since) + from_cnyes(_short(name), since)
    rows = [r for r in rows if not r["date"] or r["date"][:10] <= str(asof)[:10]]
    rows = [r for r in rows if not JUNK.search(r["title"])]
    for r in rows:
        r["tone"] = tone(r["title"])
    items = dedupe(rows)
    keys = [k for k in (sid, _short(name)) if k]
    rel = [i for i in items if any(k in i["title"] or k in i.get("summary", "") for k in keys)]
    if len(rel) < 3:  # 公司本身的新聞太少，才補同產業／大盤新聞，並標註
        rel += [dict(i, related=True) for i in items if i not in rel][:3 - len(rel) + 2]
    return rel[:limit]


def _short(name: str) -> str:
    """「材料-KY」→「材料」，搜尋與比對用。"""
    return re.sub(r"[-－]?KY$", "", str(name or "").replace("*", "")).strip()


def summarize(items: list[dict]) -> dict:
    """不靠 AI 的新聞摘要：多空比例、熱門主題、最多媒體報導的 3 則重點。"""
    if not items:
        return {"text": "近 3 日沒有相關新聞。", "pos": 0, "neg": 0, "neu": 0, "topics": [], "headlines": [], "lean": "無"}
    own = [i for i in items if not i.get("related")]
    items = own or items
    p = sum(i["tone"] == "利多" for i in items)
    n = sum(i["tone"] == "利空" for i in items)
    topics = []
    for k, words in TOPICS.items():
        c = sum(any(w in i["title"] for w in words) for i in items)
        if c:
            topics.append((k, c))
    topics.sort(key=lambda x: -x[1])
    lean = "偏多" if p > n else ("偏空" if n > p else "中性")
    heads = [i["title"] for i in items[:3]]
    tp = "、".join(t for t, _ in topics[:3])
    text = f"近 3 日 {len(items)} 則不重複新聞，整體{lean}（利多 {p}、利空 {n}）。" + (f"焦點在{tp}。" if tp else "")
    top = items[0]
    if top.get("count", 1) > 1:
        text += f"最多媒體報導的是「{_norm_title(top['title'])}」（{top['count']} 則）。"
    return {"text": text, "pos": p, "neg": n, "neu": len(items) - p - n, "topics": topics[:4], "headlines": heads, "lean": lean}


def tone_summary(items: list[dict]) -> str:
    return summarize(items)["text"]
