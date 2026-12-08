import pandas as pd

from twbot.data.loader import tidy_inst, tidy_margin, tidy_price


def test_tidy_functions():
    price = pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "stock_id": "2330", "Trading_Volume": [100, 0],
                          "Trading_money": [1000, 0], "open": [1, 0], "max": [2, 0], "min": [1, 0],
                          "close": [2, 0], "spread": 0, "Trading_turnover": 1})
    p = tidy_price(price)
    assert list(p.columns) == ["open", "high", "low", "close", "volume", "value"] and len(p) == 1
    inst = pd.DataFrame({"date": ["2024-01-02"] * 3, "stock_id": "2330",
                         "name": ["Foreign_Investor", "Investment_Trust", "Dealer_self"],
                         "buy": [100, 50, 10], "sell": [40, 0, 20]})
    i = tidy_inst(inst)
    assert i.loc["2024-01-02", "foreign_net"] == 60 and i.loc["2024-01-02", "inst_net"] == 100
    m = tidy_margin(pd.DataFrame({"date": ["2024-01-02"], "stock_id": "2330",
                                  "MarginPurchaseTodayBalance": [5], "ShortSaleTodayBalance": [1]}))
    assert m.iloc[0]["margin_balance"] == 5
