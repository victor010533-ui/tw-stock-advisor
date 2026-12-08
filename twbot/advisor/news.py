"""新聞：FinMind TaiwanStockNews（免費，一次只能抓一天，不能帶 end_date）。"""
from __future__ import annotations

import pandas as pd

from ..data.finmind import FinMindClient

NEWS_DS = "TaiwanStockNews"

POS = ["創新高", "成長", "大增", "看好", "上修", "調升", "受惠", "強勁", "接單", "擴產", "利多", "漲停", "買超", "獲利", "旺"]
NEG = ["衰退", "下修", "調降", "虧損", "利空", "跌停", "賣超", "減產", "砍單", "疑慮", "警示", "處置", "下滑", "保守", "裁員"]


def tone(title: str) -> str:
    p = sum(w in title for w in POS)
    n = sum(w in title for w in NEG)
    return "利多" if p > n else ("利空" if n > p else "中性")


def recent_news(client: FinMindClient, sid: str, asof, days: int = 3, limit: int = 8) -> list[dict]:
    """抓 asof 往前 days 個日曆日的新聞標題（去重），每則附簡單的利多/利空判斷。"""
    rows = []
    for i in range(days):
        d = (pd.Timestamp(asof) - pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        try:
            df = client.fetch_day(NEWS_DS, sid, d)
        except RuntimeError as e:
            if "402" in str(e):
                raise
            continue
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            title = str(r.get("title", "")).strip()
            if not title:
                continue
            rows.append({"date": str(r.get("date", d))[:16], "title": title, "source": str(r.get("source", "")),
                         "link": str(r.get("link", "")), "tone": tone(title)})
    seen, out = set(), []
    for r in sorted(rows, key=lambda x: x["date"], reverse=True):
        key = r["title"][:30]
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out[:limit]


def tone_summary(items: list[dict]) -> str:
    if not items:
        return "近 3 日沒有相關新聞"
    p = sum(i["tone"] == "利多" for i in items)
    n = sum(i["tone"] == "利空" for i in items)
    return f"近 3 日 {len(items)} 則新聞：偏多 {p}、偏空 {n}、中性 {len(items) - p - n}（以標題關鍵字粗略判斷）"
