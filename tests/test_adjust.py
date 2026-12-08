import pandas as pd
import pytest

from twbot.data.adjust import apply_adjustment


def _px(closes, opens=None):
    d = pd.bdate_range("2024-01-01", periods=len(closes))
    opens = opens or closes
    return pd.DataFrame({"open": opens, "high": closes, "low": closes, "close": closes,
                         "volume": 1000.0, "value": 1.0}, index=d, dtype=float)


def test_split_event_removes_gap_and_adjusts_volume():
    px = _px([200, 200, 50, 51])           # 1 拆 4
    ev = pd.DataFrame({"factor": [0.25], "share_event": [True]}, index=[px.index[2]])
    adj = apply_adjustment(px, ev, verbose=False)
    assert adj["close"].tolist() == pytest.approx([50, 50, 50, 51])
    assert adj["volume"].iloc[0] == pytest.approx(4000)
    assert adj["volume"].iloc[3] == pytest.approx(1000)


def test_cash_dividend_keeps_volume():
    px = _px([100, 100, 97, 98])           # 除息 3 元
    ev = pd.DataFrame({"factor": [97 / 100], "share_event": [False]}, index=[px.index[2]])
    adj = apply_adjustment(px, ev, verbose=False)
    assert adj["close"].pct_change().iloc[2] == pytest.approx(0)
    assert adj["volume"].iloc[0] == 1000


def test_unexplained_gap_fallback():
    px = _px([300, 300, 100, 102], opens=[300, 300, 100, 101])
    adj = apply_adjustment(px, pd.DataFrame(columns=["factor", "share_event"]), verbose=False)
    assert adj["close"].iloc[:3].tolist() == pytest.approx([100, 100, 100])


def test_normal_limit_move_untouched():
    px = _px([100, 110, 99])
    adj = apply_adjustment(px, pd.DataFrame(columns=["factor", "share_event"]), verbose=False)
    assert adj["close"].tolist() == pytest.approx([100, 110, 99])
