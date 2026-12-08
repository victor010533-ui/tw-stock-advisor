"""相似情境回測（單檔）：找出歷史上和指定日期最像的時點，統計勝率、報酬分布、最大回檔與最佳出場。

用法：
    python scripts/similar_case.py 2330                     # 以最新交易日為基準
    python scripts/similar_case.py 2454 --date 2026-11-20   # 指定日期
    python scripts/similar_case.py 3231 --k 60 --signal 量增突破   # 只比對歷史上同樣出現「量增突破」的日子
輸出：螢幕摘要 + reports/similar/<代號>_<日期>_*.csv
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twbot.advisor import fundamentals, similarity as sim  # noqa: E402
from twbot.advisor.features import compute_features, signals_from_features  # noqa: E402
from twbot.advisor.reviewer import HISTORY_START, market_close  # noqa: E402
from twbot.data.finmind import FinMindClient  # noqa: E402
from twbot.data.loader import load_stock  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="相似情境回測")
    p.add_argument("stock")
    p.add_argument("--date", default=None)
    p.add_argument("--k", type=int, default=40)
    p.add_argument("--signal", nargs="*", default=None, help="只比對同訊號：量增突破 法人連買 投信認養 多頭排列 回測月線 營收成長")
    p.add_argument("--cache-dir", default=str(ROOT / "data_cache"))
    p.add_argument("--out", default=str(ROOT / "reports" / "similar"))
    a = p.parse_args()
    client = FinMindClient(a.cache_dir)
    end = a.date or date.today().isoformat()
    df = load_stock(client, a.stock, HISTORY_START, end)
    fr = fundamentals.analyze(client, a.stock, end)
    f = compute_features(df, market=market_close(client, end), revenue_yoy=fr.revenue_yoy_series)
    asof = f.index[f.index <= pd.Timestamp(end)][-1]
    sigs = signals_from_features(df, f)
    print(f"{a.stock} 基準日 {asof.date()}，今日訊號：{'、'.join(sigs.columns[sigs.loc[asof]]) or '無'}")
    print(fr.text())
    if a.signal:
        res = sim.analyze(df, f, asof, a.stock, k=a.k, mode="signal", signal_mask=sigs[a.signal].any(axis=1))
    else:
        res = sim.analyze(df, f, asof, a.stock, k=a.k)
    print(f"\n使用特徵：{', '.join(res.features_used)}")
    print(sim.summarize_text(res))
    pd.set_option("display.width", 200)
    if len(res.horizon_stats):
        print("\n各持有天數（已扣交易成本）：")
        print(res.horizon_stats.map(lambda x: f"{x:.1%}" if isinstance(x, float) and abs(x) < 10 else x).to_string())
    if len(res.rule_table):
        rt = res.rule_table.sort_values("平均報酬", ascending=False).head(10)
        print("\n出場規則前 10 名：")
        print(rt[["停損", "停利", "最長持有", "樣本", "勝率", "平均報酬", "P10", "平均持有天數", "停損比例", "停利比例"]].to_string(index=False))
    if len(res.analogs):
        print("\n最相似的 10 個歷史時點：")
        print(res.analogs.head(10).to_string())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.stock}_{asof:%Y%m%d}"
    res.analogs.to_csv(out / f"{stem}_相似時點.csv", encoding="utf-8-sig")
    res.rule_table.to_csv(out / f"{stem}_出場規則.csv", index=False, encoding="utf-8-sig")
    print(f"\n明細已存到 {out}")


if __name__ == "__main__":
    main()
