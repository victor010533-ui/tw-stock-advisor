"""全市場日資料倉庫：每天一個 CSV（上市＋上櫃日行情＋三大法人），掃盤時讀最近 N 天組成面板。

第一次使用要回補約 90 個交易日（每天 4 次請求，約 20~30 分鐘）；之後每天只補當天。
注意：這裡是「未還原」價格，只用來做短期（60 日內）掃盤；個股深入分析與回測改用 FinMind 還原股價。
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .exchange import Exchange

COLS = ["stock_id", "name", "market", "open", "high", "low", "close", "volume", "value",
        "foreign_net", "trust_net", "dealer_net"]


class MarketStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "daily").mkdir(parents=True, exist_ok=True)

    def path(self, d: date) -> Path:
        return self.root / "daily" / f"{d:%Y-%m-%d}.csv"

    def has(self, d: date) -> bool:
        return self.path(d).exists()

    def dates(self) -> list[date]:
        return sorted(pd.Timestamp(p.stem).date() for p in (self.root / "daily").glob("*.csv"))

    def fetch_day(self, ex: Exchange, d: date) -> pd.DataFrame | None:
        """抓某一天全市場資料；休市日回傳 None（並記錄在 holidays.txt 避免重抓）。"""
        tw = ex.twse_quotes(d)
        if tw.empty:
            if tw.attrs.get("holiday"):
                self._mark_holiday(d)
            else:
                print(f"  {d} 證交所沒有回應，下次再補")
            return None
        tw["market"] = "上市"
        taiex = tw.attrs.get("taiex")
        tw = tw.merge(ex.twse_inst(d), on="stock_id", how="left")
        tp = ex.tpex_quotes(d)
        if not tp.empty:
            tp["market"] = "上櫃"
            tp = tp.merge(ex.tpex_inst(d), on="stock_id", how="left")
        df = pd.concat([tw, tp], ignore_index=True)
        for c in COLS:
            if c not in df:
                df[c] = float("nan")
        df = df[COLS]
        df.to_csv(self.path(d), index=False, encoding="utf-8")
        if taiex:
            self._save_index(d, taiex)
        return df

    def update(self, ex: Exchange, end: date | None = None, backfill_days: int = 90,
               max_requests_days: int | None = None) -> list[date]:
        """補齊到 end（含）。回傳新抓到的交易日。"""
        end = end or date.today()
        hol = self._holidays()
        start = end - timedelta(days=int(backfill_days * 1.5))
        have = set(self.dates())
        todo = [start + timedelta(days=i) for i in range((end - start).days + 1)]
        todo = [d for d in todo if d.weekday() < 5 and d not in have and d not in hol]
        # 只回補還不夠的部分：已有足夠天數時，只抓最新缺的日子
        if len(have) >= backfill_days:
            last = max(have)
            todo = [d for d in todo if d > last]
        if max_requests_days:
            todo = todo[-max_requests_days:]
        got = []
        for i, d in enumerate(sorted(todo), 1):
            df = self.fetch_day(ex, d)
            print(f"  [{i}/{len(todo)}] {d} {'休市' if df is None else f'{len(df)} 檔'}")
            if df is not None:
                got.append(d)
        return got

    def panel(self, n_days: int = 90) -> dict[str, pd.DataFrame]:
        """回傳 {欄位: DataFrame(index=日期, columns=股票代號)}，加上 'name'、'market' 對照（最新一天）。"""
        ds = self.dates()[-n_days:]
        if not ds:
            return {}
        frames = []
        for d in ds:
            df = pd.read_csv(self.path(d), dtype={"stock_id": str})
            df["date"] = pd.Timestamp(d)
            frames.append(df)
        big = pd.concat(frames, ignore_index=True)
        big = big[big["close"] > 0]
        out = {c: big.pivot_table(index="date", columns="stock_id", values=c, aggfunc="last")
               for c in ["open", "high", "low", "close", "volume", "value", "foreign_net", "trust_net", "dealer_net"]}
        last = frames[-1].drop_duplicates("stock_id").set_index("stock_id")
        out["_meta"] = last[["name", "market"]]
        return out

    def stock_frame(self, panel: dict, sid: str) -> pd.DataFrame:
        cols = ["open", "high", "low", "close", "volume", "value", "foreign_net", "trust_net", "dealer_net"]
        df = pd.DataFrame({c: panel[c][sid] for c in cols if sid in panel[c]}).dropna(subset=["close"])
        return df

    def index_series(self) -> pd.Series:
        p = self.root / "taiex.csv"
        if not p.exists():
            return pd.Series(dtype=float)
        s = pd.read_csv(p, parse_dates=["date"]).drop_duplicates("date", keep="last").set_index("date")["close"]
        return s.sort_index()

    def _save_index(self, d: date, v: float):
        p = self.root / "taiex.csv"
        line = f"{d:%Y-%m-%d},{v}\n"
        if not p.exists():
            p.write_text("date,close\n" + line, encoding="utf-8")
        else:
            with p.open("a", encoding="utf-8") as f:
                f.write(line)

    def _holidays(self) -> set[date]:
        p = self.root / "holidays.txt"
        if not p.exists():
            return set()
        return {pd.Timestamp(x).date() for x in p.read_text().split() if x}

    def _mark_holiday(self, d: date):
        if d >= date.today():
            return  # 今天可能只是資料還沒出來
        with (self.root / "holidays.txt").open("a") as f:
            f.write(f"{d:%Y-%m-%d}\n")
