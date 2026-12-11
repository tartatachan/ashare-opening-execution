import numpy as np
import pandas as pd
from harness import backtest


def test_arrow_microsecond_sessions_match_calendar_strings():
    dates = np.array(["2010-01-04", "2010-01-05"], dtype="datetime64[us]")
    bars = pd.DataFrame(
        {
            "date": dates,
            "code": "000001.SZ",
            "open": 10.0,
            "close": 10.0,
            "open_adj_factor": 1.0,
            "adj_close": 10.0,
            "amount": 1e6,
            "is_suspended": False,
            "is_open_limit_up": False,
            "is_open_limit_down": False,
        }
    )
    weights = pd.DataFrame({"date": [dates[0]], "code": ["000001.SZ"], "weight": [0.0]})
    book = backtest(
        bars, weights=weights, trading_calendar=["2010-01-04", "2010-01-05"]
    )
    assert list(book.daily.nav) == [1.0, 1.0]
