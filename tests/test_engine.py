import pandas as pd
import pytest

from twbot.backtest.engine import run_backtest
from twbot.backtest.metrics import summarize, max_drawdown
from twbot.config import CostModel
from twbot.strategies import InstitutionalFollow, VolumeBreakout
from twbot.strategies.base import Strategy
from twbot.strategies.inst_follow import consecutive_true
from tests.synthetic import make_stock


def universe():
    return {f"S{i}": make_stock(i) for i in range(8)}


def test_consecutive_true():
    s = pd.Series([True, True, False, True, True, True])
    assert consecutive_true(s).tolist() == [1, 2, 0, 1, 2, 3]


@pytest.mark.parametrize("strat", [InstitutionalFollow(min_avg_value=0), VolumeBreakout(min_avg_value=0)])
def test_strategies_run_and_respect_slots(strat):
    res = run_backtest(universe(), strat, "2020-06-01", "2023-06-01", max_positions=3)
    assert len(res.trades) > 0
    assert res.equity["n_pos"].max() <= 3
    assert (res.equity["cash"] >= -1e-6).all()
    s = summarize(res.equity["equity"], res.trades, 1_000_000)
    assert -1 < s["最大回撤"] <= 0


class AlwaysIn(Strategy):
    """每天都想進場、隔天出場：用來驗證成本計算。"""
    def generate(self, df):
        return pd.DataFrame({"entry": True, "exit": True, "score": 1.0}, index=df.index)


def test_costs_drain_flat_market():
    dates = pd.bdate_range("2021-01-01", periods=60)
    flat = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                         "volume": 1e6, "value": 1e8}, index=dates)
    res = run_backtest({"X": flat}, AlwaysIn(min_avg_value=0), "2021-01-01", "2021-12-31",
                       max_positions=1, cost=CostModel(slippage=0.0))
    # 價格完全不動，每趟虧損 ≈ 0.1425%*2 + 0.3% = 0.585%
    assert res.trades["return"].mean() == pytest.approx(-0.00585, abs=2e-4)
    assert res.equity["equity"].iloc[-1] < 1_000_000


def test_no_lookahead_entry_at_next_open():
    dates = pd.bdate_range("2021-01-01", periods=10)
    px = pd.DataFrame({"open": range(100, 110), "high": 200, "low": 1, "close": range(100, 110),
                       "volume": 1e6, "value": 1e8}, index=dates, dtype=float)

    class OneShot(Strategy):
        def generate(self, df):
            e = pd.Series(False, index=df.index); e.iloc[2] = True
            return pd.DataFrame({"entry": e, "exit": False, "score": 1.0}, index=df.index)

    res = run_backtest({"X": px}, OneShot(min_avg_value=0, stop_loss=0.5, max_hold_days=99), "2021-01-01", "2021-12-31",
                       cost=CostModel(slippage=0.0))
    t = res.trades.iloc[0]
    assert pd.Timestamp(t["entry_date"]) == dates[3]   # 訊號日 dates[2]，隔日開盤進場
    assert t["entry_price"] == 103.0


def test_limit_up_open_not_filled():
    dates = pd.bdate_range("2021-01-01", periods=5)
    px = pd.DataFrame({"open": [100, 100, 100, 110, 112], "high": 120, "low": 90,
                       "close": [100, 100, 100, 110, 112], "volume": 1e6, "value": 1e8}, index=dates, dtype=float)

    class Sig(Strategy):
        def generate(self, df):
            e = pd.Series(False, index=df.index); e.iloc[2] = True
            return pd.DataFrame({"entry": e, "exit": False, "score": 1.0}, index=df.index)

    res = run_backtest({"X": px}, Sig(min_avg_value=0), "2021-01-01", "2021-12-31")
    assert res.trades.empty


def test_max_drawdown():
    assert max_drawdown(pd.Series([100, 120, 90, 130])) == pytest.approx(-0.25)
