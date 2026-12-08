"""策略實驗室的資料層：選股票池、從 FinMind 抓長期日線＋法人＋融資，存成每檔一個精簡 gz 檔。

- 股票池：用全市場倉庫（data_store，證交所/櫃買）最近 20 天平均成交值排名前 N 的普通股。
  注意：用「現在」流動性選池有倖存者偏差，報告會拿「同股票池隨機進場」當基準來扣除這個偏差。
- 還原股價：FinMind TaiwanStockPrice 的 spread（漲跌價差）是相對「參考價」，
  所以除權息日 (close - spread) / 前收 就是調整因子，不用另外抓除權息資料（省額度）。
- 每檔 4 個請求（股價、法人、融資、除權息）；每小時最多 150 次、台灣時間 20:50～22:40 暫停，避免搶走每日報告的額度。
"""
from __future__ import annotations

import os
import re
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.adjust import apply_adjustment
from ..data.finmind import FinMindClient
from ..data.loader import tidy_inst, tidy_margin

COLS = ["open", "high", "low", "close", "volume", "value", "spread",
        "foreign_net", "trust_net", "dealer_net", "margin_balance"]
TPE = ZoneInfo("Asia/Taipei")
COMMON_RE = re.compile(r"^[1-9]\d{3}$")


class OutOfTime(Exception):
    pass


class LabData:
    def __init__(self, root: str | Path, client: FinMindClient | None = None, deadline: float | None = None):
        self.root = Path(root)
        (self.root / "stocks").mkdir(parents=True, exist_ok=True)
        self.client = client
        self.deadline = deadline
        self.n_events = 0
        self.event_log: list[pd.DataFrame] = []
        self._stamps: list[float] = []

    # ---------- FinMind 請求（限速、避開每日報告時段、402 等待、時間預算） ----------
    # 和每日觀察股、歷史重播回測共用同一個 FINMIND_TOKEN（每小時 600 次）：
    # 這裡每小時最多 MAX_PER_HOUR 次，且台灣時間 20:50～22:40 暫停（讓 21:30 的每日報告先用）。
    MAX_PER_HOUR = int(os.environ.get("LAB_MAX_PER_HOUR", "150"))
    QUIET = ((20, 50), (22, 40))

    def _throttle(self):
        while True:
            now = datetime.now(TPE)
            hm = (now.hour, now.minute)
            if self.QUIET[0] <= hm < self.QUIET[1]:
                end = now.replace(hour=self.QUIET[1][0], minute=self.QUIET[1][1], second=0, microsecond=0)
                wait = (end - now).total_seconds()
            else:
                t = time.time()
                self._stamps = [x for x in self._stamps if t - x < 3600]
                if len(self._stamps) < self.MAX_PER_HOUR:
                    self._stamps.append(t)
                    return
                wait = 3600 - (t - self._stamps[0]) + 1
            if self.deadline and time.time() + wait > self.deadline:
                raise OutOfTime()
            print(f"  FinMind 限速／避開每日報告時段，等 {wait / 60:.0f} 分鐘…", flush=True)
            time.sleep(min(wait, 600))

    def _req(self, dataset: str, sid: str, start: str, end: str) -> pd.DataFrame:
        for _ in range(12):
            self._throttle()
            if self.deadline and time.time() > self.deadline:
                raise OutOfTime()
            try:
                return self.client._request(dataset, sid, start, end)
            except RuntimeError as e:
                if "402" not in str(e):
                    raise
                if self.deadline and time.time() + 600 > self.deadline:
                    raise OutOfTime()
                print("  FinMind 額度用完，等 10 分鐘…", flush=True)
                time.sleep(600)
        raise RuntimeError("FinMind 額度一直用完")

    # ---------- 股票池 ----------
    def industry_map(self) -> pd.DataFrame:
        p = self.root / "info.csv"
        if p.exists() and time.time() - p.stat().st_mtime < 30 * 86400:
            return pd.read_csv(p, dtype={"stock_id": str})
        raw = self._req("TaiwanStockInfo", "", "2000-01-01", None)
        raw = raw[raw["stock_id"].astype(str).str.match(COMMON_RE)]
        info = (raw.sort_values("date").drop_duplicates("stock_id", keep="last")
                [["stock_id", "stock_name", "industry_category", "type"]])
        info.to_csv(p, index=False)
        return info

    @staticmethod
    def select_universe(store_dir: str | Path, n: int, ex=None, min_days: int = 5) -> pd.DataFrame:
        from ..market.store import MarketStore
        store = MarketStore(store_dir)
        if len(store.dates()) < min_days and ex is not None:
            d = date.today()
            tries = 0
            while len(store.dates()) < min_days and tries < 15:
                if d.weekday() < 5 and not store.has(d):
                    store.fetch_day(ex, d)
                d -= timedelta(days=1)
                tries += 1
        panel = store.panel(20)
        if not panel:
            raise RuntimeError("全市場倉庫沒有資料，無法選股票池")
        v = panel["value"].mean().dropna()
        v = v[[bool(COMMON_RE.match(str(s))) for s in v.index]]
        top = v.sort_values(ascending=False).head(n)
        meta = panel["_meta"].reindex(top.index)
        return pd.DataFrame({"stock_id": top.index, "name": meta["name"].values,
                             "market": meta["market"].values, "avg_value": top.values})

    # ---------- 個股資料 ----------
    def path(self, sid: str) -> Path:
        return self.root / "stocks" / f"{sid}.csv.gz"

    def div_path(self, sid: str) -> Path:
        return self.root / "stocks" / f"{sid}_div.csv"

    def update_dividends(self, sid: str, start: str, end: str) -> bool:
        """除權息結果（除權息前收盤價、參考價）。每 30 天重抓一次。回傳是否有發出請求。"""
        p = self.div_path(sid)
        if p.exists() and time.time() - p.stat().st_mtime < 30 * 86400:
            return False
        raw = self._req("TaiwanStockDividendResult", sid, start, end)
        if raw.empty:
            p.write_text("date,before_price,after_price\n")
        else:
            raw[["date", "before_price", "after_price"]].to_csv(p, index=False)
        return True

    def update_stock(self, sid: str, start: str, end: str) -> str:
        """回傳 'skip' / 'new' / 'tail'。"""
        self.update_dividends(sid, start, end)
        p = self.path(sid)
        old = None
        if p.exists():
            old = pd.read_csv(p, parse_dates=["date"])
            last = old["date"].max()
            if last >= pd.Timestamp(end) - pd.Timedelta(days=4):
                return "skip"
            fetch_from = (last - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        else:
            fetch_from = start
        price = self._req("TaiwanStockPrice", sid, fetch_from, end)
        if price.empty:
            if old is None:
                pd.DataFrame(columns=["date", *COLS]).to_csv(p, index=False)
            return "new"
        pr = price.rename(columns={"max": "high", "min": "low", "Trading_Volume": "volume",
                                   "Trading_money": "value"})
        pr["date"] = pd.to_datetime(pr["date"])
        pr = pr.set_index("date")[["open", "high", "low", "close", "volume", "value", "spread"]].astype(float)
        inst = tidy_inst(self._req("TaiwanStockInstitutionalInvestorsBuySell", sid, fetch_from, end))
        try:
            margin = tidy_margin(self._req("TaiwanStockMarginPurchaseShortSale", sid, fetch_from, end))
        except RuntimeError as e:
            print(f"  {sid} 融資資料失敗（略過）：{str(e)[:60]}")
            margin = pd.DataFrame(columns=["margin_balance"])
        df = pr.join(inst[["foreign_net", "trust_net", "dealer_net"]], how="left").join(
            margin[["margin_balance"]] if "margin_balance" in margin else margin, how="left")
        for c in COLS:
            if c not in df:
                df[c] = np.nan
        df = df[COLS].reset_index()
        if old is not None:
            df = pd.concat([old, df], ignore_index=True).drop_duplicates("date", keep="last").sort_values("date")
        df.to_csv(p, index=False)
        return "tail" if old is not None else "new"

    def load(self, sid: str) -> pd.DataFrame:
        p = self.path(sid)
        if not p.exists():
            return pd.DataFrame()
        df = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
        if df.empty:
            return df
        return self.adjust(df, sid)

    def adjust(self, df: pd.DataFrame, sid: str = "") -> pd.DataFrame:
        df = df[(df["close"] > 0) & (df["open"] > 0) & (df["volume"] > 0)].copy()
        df = df.iloc[20:]                      # 剛上市前 20 天沒有漲跌幅限制，跳過
        if len(df) < 30:
            return pd.DataFrame()
        # FinMind 的 spread 在除權息日是 0（不是相對參考價），不能拿來還原；改用除權息結果的「參考價 / 除權息前收盤」
        prev = df["close"].shift(1)
        ev = pd.Series(dtype=float)
        dp = self.div_path(sid)
        if dp.exists():
            dv = pd.read_csv(dp, parse_dates=["date"])
            dv = dv[(dv["before_price"] > 0) & (dv["after_price"] > 0)]
            if not dv.empty:
                ev = (dv["after_price"] / dv["before_price"]).groupby(dv["date"]).prod()
                ev = ev[((ev - 1).abs() > 1e-4) & (ev > 0.2) & (ev < 1.05)]
        self.n_events += len(ev)
        if len(ev):
            self.event_log.append(pd.DataFrame({"sid": sid, "date": ev.index, "factor": ev.values}))
        events = pd.DataFrame({"factor": ev, "share_event": ev < 0.9})
        price = df[["open", "high", "low", "close", "volume", "value"]]
        adj = apply_adjustment(price, events, sid, verbose=False)
        for c in ["foreign_net", "trust_net", "dealer_net", "margin_balance"]:
            adj[c] = df[c]
        adj[["foreign_net", "trust_net", "dealer_net"]] = adj[["foreign_net", "trust_net", "dealer_net"]].fillna(0.0)
        adj["margin_balance"] = adj["margin_balance"].ffill()
        adj["raw_close"] = df["close"]
        return adj


def load_taiex(lab: LabData, start: str, end: str) -> pd.Series:
    p = lab.root / "TAIEX.csv"
    if p.exists():
        s = pd.read_csv(p, parse_dates=["date"]).set_index("date")["close"]
        if s.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=4):
            return s
    raw = lab._req("TaiwanStockPrice", "TAIEX", start, end)
    raw["date"] = pd.to_datetime(raw["date"])
    s = raw.set_index("date")["close"].astype(float).sort_index()
    s.to_frame().to_csv(p)
    return s
