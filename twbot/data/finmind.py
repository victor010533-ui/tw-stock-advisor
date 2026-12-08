"""FinMind API 用戶端，含本地 CSV 快取。

無 token 也可使用（額度較低，約每小時 300 次）；
有 token 時設環境變數 FINMIND_TOKEN 即可提高額度。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.finmindtrade.com/api/v4/data"


class FinMindClient:
    def __init__(self, cache_dir: str | Path = "data_cache", token: str | None = None,
                 sleep_sec: float = 0.5):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.token = _clean_secret(token if token is not None else os.environ.get("FINMIND_TOKEN", ""), "FINMIND_TOKEN")
        self.sleep_sec = sleep_sec
        self.session = requests.Session()
        self.n_requests = 0
        self.wait_on_402 = 0   # 額度用完時最多等幾次（每次 10 分鐘）；0 = 直接報錯

    def _cache_path(self, dataset: str, stock_id: str) -> Path:
        return self.cache_dir / dataset / f"{stock_id}.csv"

    def fetch(self, dataset: str, stock_id: str, start: str, end: str,
              use_cache: bool = True, sparse: bool = False, max_age_days: float | None = None) -> pd.DataFrame:
        """sparse=True 用於事件型資料（除權息等）：只要有快取檔（含空結果）就直接使用。
        max_age_days：快取檔超過幾天就整份重抓（財報、月營收這類不是每天更新的資料用）。
        一般日資料：快取已涵蓋起始日、只缺最近幾天時，只補抓尾端再合併（省流量）。"""
        path = self._cache_path(dataset, stock_id)
        cached = None
        if use_cache and path.exists():
            age_days = (time.time() - path.stat().st_mtime) / 86400
            try:
                cached = pd.read_csv(path, dtype={"stock_id": str})
            except pd.errors.EmptyDataError:
                cached = pd.DataFrame()
            fresh = max_age_days is None or age_days <= max_age_days
            if (sparse or max_age_days is not None) and fresh:
                if cached.empty:
                    return cached
                return _between(cached, start, end)
            if max_age_days is None and not cached.empty and cached["date"].min() <= start:
                if cached["date"].max() >= _last_bday(end):
                    return _between(cached, start, end)
                # 只補尾端
                tail_start = (pd.Timestamp(cached["date"].max()) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
                tail = self._request(dataset, stock_id, tail_start, end)
                df = pd.concat([cached, tail], ignore_index=True)
                keys = [c for c in ("date", "stock_id", "name", "type") if c in df.columns]
                df = df.drop_duplicates(subset=keys, keep="last").sort_values("date").reset_index(drop=True)
                df.to_csv(path, index=False)
                return _between(df, start, end)
        df = self._request(dataset, stock_id, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not df.empty:
            df.to_csv(path, index=False)
        elif sparse or max_age_days is not None:
            path.write_text("")  # 記錄「查過、沒有資料」
        return df

    def fetch_day(self, dataset: str, stock_id: str, day: str) -> pd.DataFrame:
        """只能一次抓一天的資料集（例如新聞）：不帶 end_date，每天一個快取檔；今天的資料 3 小時後重抓。"""
        path = self.cache_dir / dataset / stock_id / f"{day}.csv"
        if path.exists():
            age_h = (time.time() - path.stat().st_mtime) / 3600
            if day < pd.Timestamp.today().strftime("%Y-%m-%d") or age_h < 3:
                try:
                    return pd.read_csv(path, dtype={"stock_id": str})
                except pd.errors.EmptyDataError:
                    return pd.DataFrame()
        df = self._request(dataset, stock_id, day, None)
        path.parent.mkdir(parents=True, exist_ok=True)
        if df.empty:
            path.write_text("")
        else:
            df.to_csv(path, index=False)
        return df

    def _request(self, dataset: str, stock_id: str, start: str, end: str | None) -> pd.DataFrame:
        params = {"dataset": dataset, "start_date": start}
        if stock_id:
            params["data_id"] = stock_id
        if end:
            params["end_date"] = end
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        waited, attempt = 0, 0
        while attempt < 3:
            r = self.session.get(API_URL, params=params, headers=headers, timeout=60)
            if r.status_code == 200:
                break
            if r.status_code == 402:
                if waited < self.wait_on_402:
                    waited += 1
                    print(f"  FinMind 額度用完，等 10 分鐘再試（{waited}/{self.wait_on_402}）", flush=True)
                    time.sleep(600)
                    continue
                raise RuntimeError("FinMind 額度用完（402）。請稍候一小時，或設定 FINMIND_TOKEN。")
            if r.status_code == 400:
                raise RuntimeError(f"FinMind 拒絕 {dataset} {stock_id}: {r.text[:200]}")
            attempt += 1
            time.sleep(2 * attempt)
        if r.status_code != 200:
            raise RuntimeError(f"FinMind 請求失敗 {dataset} {stock_id}: HTTP {r.status_code} {r.text[:200]}")
        payload = r.json()
        if payload.get("status") not in (200, None):
            raise RuntimeError(f"FinMind 錯誤 {dataset} {stock_id}: {payload.get('msg')}")
        df = pd.DataFrame(payload.get("data", []))
        if not df.empty and "stock_id" in df:
            df["stock_id"] = df["stock_id"].astype(str)
        self.n_requests += 1
        time.sleep(self.sleep_sec)
        return df


def _clean_secret(v: str, name: str) -> str:
    """去掉貼上時多出的空白、引號；含中文或全形字元時提醒並改用無 token（避免整個程式當掉）。"""
    v = (v or "").strip().strip('"').strip("'").strip()
    if v and not v.isascii():
        bad = sorted({c for c in v if not c.isascii()})[:5]
        print(f"⚠️ {name} 含有非英數字元 {bad}（可能多貼了文字），先改用無 token 模式。請重新設定這個 Secret。")
        return ""
    return v


def _between(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    if "date" not in df.columns:
        return df
    return df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)


def _last_bday(end: str) -> str:
    """快取判斷用：結束日若是假日，往前找最近的週一~週五。"""
    d = pd.Timestamp(end)
    today = pd.Timestamp.today().normalize()
    if d > today:
        d = today - pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    # 容忍連假 5 天
    return (d - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
