"""證交所（上市）與櫃買中心（上櫃）官方免費資料：全市場日行情、三大法人、處置/注意股、除權息預告、月營收。

FinMind 免費版不能一次抓全市場，所以掃盤用官方資料：每天每個來源只要 1 次請求。
證交所有頻率限制（約每 5 秒 3 次），這裡每次請求間隔 sleep_sec 秒。
欄位名稱用「關鍵字比對」，官方改版增減欄位時比較不容易壞。
"""
from __future__ import annotations

import json
import re
import time
from datetime import date

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

TWSE_QUOTES = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={ymd}&type=ALLBUT0999&response=json"
TWSE_T86 = "https://www.twse.com.tw/rwd/zh/fund/T86?date={ymd}&selectType=ALLBUT0999&response=json"
TWSE_PUNISH = "https://openapi.twse.com.tw/v1/announcement/punish"
TWSE_NOTICE = "https://openapi.twse.com.tw/v1/announcement/notice"
TWSE_EXDIV = "https://www.twse.com.tw/rwd/zh/exRight/TWT48U?response=json"
TWSE_REVENUE = "https://openapi.twse.com.tw/v1/opendata/t187ap05_L"

# 上櫃：歷史日行情的網址櫃買改版過，依序嘗試；最後退回 OpenAPI（只有最新一天）
TPEX_QUOTES = [
    "https://www.tpex.org.tw/www/zh-tw/afterTrading/otc?date={slash}&type=EW&response=json",
    "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQ?date={slash}&type=EW&response=json",
]
TPEX_QUOTES_OPENAPI = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
TPEX_INSTI = "https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={slash}&response=json"
TPEX_PUNISH = "https://www.tpex.org.tw/openapi/v1/tpex_disposal_information"
TPEX_NOTICE = "https://www.tpex.org.tw/openapi/v1/tpex_trading_warning_information"
TPEX_EXDIV = "https://www.tpex.org.tw/openapi/v1/tpex_exright_prepost"
TPEX_REVENUE = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"

QUOTE_COLS = ["stock_id", "name", "open", "high", "low", "close", "volume", "value"]


class Exchange:
    def __init__(self, sleep_sec: float = 3.0, session: requests.Session | None = None, verbose: bool = True):
        self.sleep_sec = sleep_sec
        self.s = session or requests.Session()
        self.s.headers.update(UA)
        self.verbose = verbose
        self._last = 0.0

    def get_json(self, url: str):
        wait = self.sleep_sec - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            try:
                r = self.s.get(url, timeout=30)
                self._last = time.time()
                if r.status_code == 200:
                    txt = r.text.strip()
                    if txt.startswith("<"):
                        return None   # 改版後的 404 頁面
                    return json.loads(txt)
            except (requests.RequestException, ValueError) as e:
                if self.verbose:
                    print(f"  請求失敗 {url[:80]}：{e}")
            time.sleep(5 * (attempt + 1))
        return None

    # ---------------- 日行情 ----------------
    def twse_quotes(self, d: date) -> pd.DataFrame:
        js = self.get_json(TWSE_QUOTES.format(ymd=d.strftime("%Y%m%d")))
        if not js or js.get("stat") != "OK":
            df = pd.DataFrame(columns=QUOTE_COLS)
            df.attrs["holiday"] = bool(js)   # 有回應但沒有資料 = 休市；沒回應 = 連線失敗
            return df
        df = pick_quote_table(js)
        idx = index_from_mi(js)
        if idx is not None:
            df.attrs["taiex"] = idx
        return df

    def tpex_quotes(self, d: date) -> pd.DataFrame:
        for url in TPEX_QUOTES:
            js = self.get_json(url.format(slash=d.strftime("%Y/%m/%d")))
            if js:
                df = pick_quote_table(js)
                if len(df):
                    return df
        # 退路：OpenAPI 只有最新交易日，確認日期相符才用
        js = self.get_json(TPEX_QUOTES_OPENAPI)
        if isinstance(js, list) and js:
            df = records_to_quotes(js)
            if df.attrs.get("date") in (None, d):
                return df
        return pd.DataFrame(columns=QUOTE_COLS)

    # ---------------- 三大法人 ----------------
    def twse_inst(self, d: date) -> pd.DataFrame:
        js = self.get_json(TWSE_T86.format(ymd=d.strftime("%Y%m%d")))
        if not js or js.get("stat") != "OK":
            return pd.DataFrame(columns=["stock_id", "foreign_net", "trust_net", "dealer_net"])
        return parse_twse_t86(js["fields"], js["data"])

    def tpex_inst(self, d: date) -> pd.DataFrame:
        js = self.get_json(TPEX_INSTI.format(slash=d.strftime("%Y/%m/%d")))
        tables = (js or {}).get("tables") or []
        t = next((t for t in tables if t.get("data")), None)
        if not t:
            return pd.DataFrame(columns=["stock_id", "foreign_net", "trust_net", "dealer_net"])
        return parse_tpex_insti(t["fields"], t["data"])

    # ---------------- 風險/事件 ----------------
    def risk_lists(self) -> dict[str, pd.DataFrame]:
        out = {}
        for key, url in [("處置", TWSE_PUNISH), ("注意", TWSE_NOTICE), ("處置_櫃", TPEX_PUNISH), ("注意_櫃", TPEX_NOTICE)]:
            js = self.get_json(url)
            out[key] = pd.DataFrame(js) if isinstance(js, list) else pd.DataFrame()
        return out

    def exdividend_schedule(self) -> pd.DataFrame:
        rows = []
        js = self.get_json(TWSE_EXDIV)
        if js and js.get("data"):
            for r in js["data"]:
                rows.append({"stock_id": str(r[1]).strip(), "date": roc_to_date(r[0]), "type": r[3]})
        js = self.get_json(TPEX_EXDIV)
        if isinstance(js, list):
            for r in js:
                sid = _find_val(r, ["SecuritiesCompanyCode", "Code", "代號"])
                dt = _find_val(r, ["ExRightsExDividendDate", "ExDividendDate", "Date", "除權息日期", "日期"])
                if sid and dt:
                    rows.append({"stock_id": str(sid).strip(), "date": roc_to_date(str(dt)), "type": _find_val(r, ["Type", "除權息"]) or ""})
        df = pd.DataFrame(rows, columns=["stock_id", "date", "type"])
        return df.dropna(subset=["date"])

    def monthly_revenue(self) -> pd.DataFrame:
        """全市場最新一個月營收（上市＋上櫃），回傳 stock_id、yoy（年增率）、mom、month。"""
        frames = []
        for url in (TWSE_REVENUE, TPEX_REVENUE):
            js = self.get_json(url)
            if isinstance(js, list) and js:
                frames.append(parse_revenue_records(js))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["stock_id", "yoy", "mom"])


# ---------------- 解析工具 ----------------
def num(x) -> float:
    if x is None:
        return float("nan")
    s = re.sub(r"<[^>]+>", "", str(x)).replace(",", "").strip()
    if s in ("", "--", "---", "X", "除權息", "N/A"):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def roc_to_date(s: str):
    """'115年12月08日'、'115/12/08'、'1151208'、'2026-12-08' → Timestamp。"""
    s = str(s).strip()
    m = re.match(r"(\d{2,3})\D(\d{1,2})\D(\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        y = y + 1911 if y < 1000 else y
        return pd.Timestamp(y, mo, d)
    m = re.match(r"^(\d{3})(\d{2})(\d{2})$", s)
    if m:
        y, mo, d = map(int, m.groups())
        return pd.Timestamp(y + 1911, mo, d)
    try:
        return pd.Timestamp(s)
    except (ValueError, TypeError):
        return pd.NaT


KEYS = {
    "stock_id": ["證券代號", "代號", "股票代號", "SecuritiesCompanyCode", "Code"],
    "name": ["證券名稱", "名稱", "CompanyName", "Name"],
    "open": ["開盤", "Open"],
    "high": ["最高", "High"],
    "low": ["最低", "Low"],
    "close": ["收盤", "Close"],
    "volume": ["成交股數", "TradingShares", "TradeVolume"],
    "value": ["成交金額", "TransactionAmount", "TradeValue"],
}


def _match_cols(fields: list[str]) -> dict[str, int]:
    out = {}
    for key, cands in KEYS.items():
        for c in cands:
            hit = [i for i, f in enumerate(fields) if c in str(f) and i not in out.values()]
            if key == "close":
                hit = [i for i in hit if "均" not in str(fields[i]) and "Average" not in str(fields[i])]
            if hit:
                out[key] = hit[0]
                break
    return out


def pick_quote_table(js: dict) -> pd.DataFrame:
    tables = js.get("tables") or ([{"fields": js.get("fields"), "data": js.get("data")}] if js.get("fields") else [])
    if js.get("aaData"):
        tables.append({"fields": None, "data": js["aaData"]})
    for t in tables:
        fields, data = t.get("fields") or [], t.get("data") or []
        if not data:
            continue
        cols = _match_cols(fields)
        if not {"stock_id", "close", "volume"} <= set(cols):
            continue
        df = pd.DataFrame([{k: r[i] for k, i in cols.items() if i < len(r)} for r in data])
        return _clean_quotes(df)
    return pd.DataFrame(columns=QUOTE_COLS)


def records_to_quotes(recs: list[dict]) -> pd.DataFrame:
    fields = list(recs[0].keys())
    cols = _match_cols(fields)
    df = pd.DataFrame([{k: r.get(fields[i]) for k, i in cols.items()} for r in recs])
    out = _clean_quotes(df)
    dkey = next((k for k in fields if k.lower() == "date"), None)
    if dkey:
        d = roc_to_date(recs[0][dkey])
        out.attrs["date"] = d.date() if pd.notna(d) else None
    return out


def _clean_quotes(df: pd.DataFrame) -> pd.DataFrame:
    for c in QUOTE_COLS:
        if c not in df:
            df[c] = float("nan")
    df["stock_id"] = df["stock_id"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()
    for c in ["open", "high", "low", "close", "volume", "value"]:
        df[c] = df[c].map(num)
    return df[QUOTE_COLS].reset_index(drop=True)


def index_from_mi(js: dict) -> float | None:
    for t in js.get("tables") or []:
        for r in t.get("data") or []:
            if r and str(r[0]).strip() == "發行量加權股價指數":
                return num(r[1])
    return None


def parse_twse_t86(fields: list[str], data: list[list]) -> pd.DataFrame:
    def idx(pred):
        return next(i for i, f in enumerate(fields) if pred(f))
    i_id = idx(lambda f: "代號" in f)
    i_f = idx(lambda f: "外陸資買賣超" in f)
    i_fd = next((i for i, f in enumerate(fields) if "外資自營商買賣超" in f), None)
    i_t = idx(lambda f: "投信買賣超" in f)
    i_d = idx(lambda f: f.startswith("自營商買賣超股數") and "(" not in f)
    rows = []
    for r in data:
        fn = num(r[i_f]) + (num(r[i_fd]) if i_fd is not None else 0.0)
        rows.append({"stock_id": str(r[i_id]).strip(), "foreign_net": fn, "trust_net": num(r[i_t]), "dealer_net": num(r[i_d])})
    return pd.DataFrame(rows)


def parse_tpex_insti(fields: list[str], data: list[list]) -> pd.DataFrame:
    """櫃買三大法人表：代號、名稱，之後每 3 欄一組（買、賣、買賣超）：
    外資(不含自營) / 外資自營商 / 外資合計 / 投信 / 自營(自行) / 自營(避險) / 自營合計，最後一欄三大法人合計。"""
    rows = []
    for r in data:
        if len(r) < 24:
            continue
        rows.append({"stock_id": str(r[0]).strip(), "foreign_net": num(r[10]), "trust_net": num(r[13]), "dealer_net": num(r[22])})
    return pd.DataFrame(rows)


def _find_val(rec: dict, keys: list[str]):
    for k in keys:
        for rk, v in rec.items():
            if k.lower() == str(rk).lower() or k in str(rk):
                return v
    return None


def parse_revenue_records(recs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in recs:
        sid = _find_val(r, ["公司代號", "SecuritiesCompanyCode", "Code"])
        yoy = _find_val(r, ["去年同月增減(%)", "營業收入-去年同月增減(%)", "去年同月增減"])
        mom = _find_val(r, ["上月比較增減(%)", "營業收入-上月比較增減(%)", "上月比較增減"])
        ym = _find_val(r, ["資料年月", "YearMonth"])
        if sid:
            rows.append({"stock_id": str(sid).strip(), "yoy": num(yoy) / 100, "mom": num(mom) / 100, "month": ym})
    return pd.DataFrame(rows)
