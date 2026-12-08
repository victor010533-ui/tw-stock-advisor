"""一鍵回測：抓資料 → 樣本內/樣本外回測 → 產出報告。

用法（在專案根目錄）：
    python scripts/run_backtest.py                       # 預設 30 檔、2018 起、2023 切樣本外
    python scripts/run_backtest.py --stocks 2330 2317 --split 2022-01-01
    python scripts/run_backtest.py --no-grid              # 不做樣本內參數掃描
環境變數 FINMIND_TOKEN（選填）：有的話額度較高。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twbot.backtest.engine import run_backtest  # noqa: E402
from twbot.backtest.metrics import buy_and_hold, format_summary, max_drawdown, summarize  # noqa: E402
from twbot.config import BENCHMARK, DEFAULT_UNIVERSE, CostModel  # noqa: E402
from twbot.data.finmind import FinMindClient  # noqa: E402
from twbot.data.loader import load_stock, load_universe  # noqa: E402
from twbot.strategies import STRATEGIES  # noqa: E402


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="台股波段策略回測")
    p.add_argument("--stocks", nargs="*", default=DEFAULT_UNIVERSE)
    p.add_argument("--start", default="2018-01-01", help="資料起始日（前 3 個月作為指標暖身）")
    p.add_argument("--split", default="2023-01-01", help="樣本外起始日")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--strategies", nargs="*", default=list(STRATEGIES))
    p.add_argument("--capital", type=float, default=1_000_000)
    p.add_argument("--max-positions", type=int, default=5)
    p.add_argument("--lot-size", type=int, default=1, help="1=零股，1000=整張")
    p.add_argument("--fee-discount", type=float, default=1.0, help="手續費折扣，例如 0.28")
    p.add_argument("--slippage", type=float, default=0.001)
    p.add_argument("--no-grid", action="store_true")
    p.add_argument("--cache-dir", default=str(ROOT / "data_cache"))
    p.add_argument("--out", default=str(ROOT / "reports"))
    return p.parse_args()


def main():
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    client = FinMindClient(a.cache_dir)
    cost = CostModel(fee_discount=a.fee_discount, slippage=a.slippage)

    print("== 下載/讀取資料 ==")
    data = load_universe(client, a.stocks, a.start, a.end)
    bench = load_stock(client, BENCHMARK, a.start, a.end, with_chips=False)
    if not data:
        sys.exit("沒有資料，請確認網路或 FinMind 額度")

    trade_start = (pd.Timestamp(a.start) + pd.DateOffset(months=3)).strftime("%Y-%m-%d")
    split_prev = (pd.Timestamp(a.split) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    periods = {"樣本內": (trade_start, split_prev), "樣本外": (a.split, a.end)}

    kw = dict(initial_capital=a.capital, max_positions=a.max_positions, lot_size=a.lot_size, cost=cost)
    rows, report_lines, equity_frames = [], [], {}

    for name in a.strategies:
        cls = STRATEGIES[name]
        candidates = [cls()]
        if not a.no_grid:
            keys = list(cls.PARAM_GRID)
            candidates = [cls(**dict(zip(keys, vals))) for vals in itertools.product(*cls.PARAM_GRID.values())]

        # 樣本內選參數（以夏普值，交易次數至少 20 筆）
        is_start, is_end = periods["樣本內"]
        grid_rows = []
        for strat in candidates:
            res = run_backtest(data, strat, is_start, is_end, **kw)
            s = summarize(res.equity["equity"], res.trades, a.capital)
            grid_rows.append((strat, s))
        eligible = [g for g in grid_rows if g[1]["交易次數"] >= 20] or grid_rows
        best, _ = max(eligible, key=lambda g: g[1]["夏普值"])
        best_params = {k: getattr(best, k) for k in cls.PARAM_GRID}

        if len(grid_rows) > 1:
            gdf = pd.DataFrame([{**{k: getattr(st, k) for k in cls.PARAM_GRID}, **format_summary(s)}
                                for st, s in grid_rows])
            gdf.to_csv(out / f"{name}_樣本內參數掃描.csv", index=False, encoding="utf-8-sig")

        for period, (ps, pe) in periods.items():
            res = run_backtest(data, best, ps, pe, **kw)
            s = summarize(res.equity["equity"], res.trades, a.capital)
            rows.append({"策略": name, "區間": f"{period} {ps}~{pe}", "參數": json.dumps(best_params), **format_summary(s)})
            res.trades.to_csv(out / f"{name}_{period}_交易明細.csv", index=False, encoding="utf-8-sig")
            equity_frames[(name, period)] = res.equity["equity"]

    for period, (ps, pe) in periods.items():
        bh = buy_and_hold(bench, ps, pe, a.capital)
        years = len(bh) / 245
        rows.append({"策略": f"買進持有 {BENCHMARK}", "區間": f"{period} {ps}~{pe}", "參數": "-",
                     "總報酬": f"{bh.iloc[-1] / a.capital - 1:.1%}",
                     "年化報酬": f"{(bh.iloc[-1] / a.capital) ** (1 / years) - 1:.1%}",
                     "最大回撤": f"{max_drawdown(bh):.1%}"})
        equity_frames[(f"{BENCHMARK}", period)] = bh

    table = pd.DataFrame(rows).fillna("-")
    table.to_csv(out / "績效摘要.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(equity_frames).to_csv(out / "權益曲線.csv", encoding="utf-8-sig")

    md = ["# 台股波段策略回測報告", "",
          f"- 股票池：{len(data)} 檔（{', '.join(data)}）",
          f"- 資金 {a.capital:,.0f} 元，最多同時持有 {a.max_positions} 檔，{'零股' if a.lot_size == 1 else '整張'}交易",
          f"- 成本：手續費 0.1425%×{a.fee_discount}（最低 20 元）、證交稅 0.3%、單邊滑價 {a.slippage:.2%}",
          "- 訊號於收盤後產生，隔日開盤成交；開盤漲停不買、跌停不賣",
          "", "## 績效摘要", "", md_table(table), ""]
    (out / "報告.md").write_text("\n".join(md), encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\n" + table.to_string(index=False))
    print(f"\n報告已輸出到 {out}")


if __name__ == "__main__":
    main()
