import pandas as pd
import qlib

qlib.init(provider_uri="~/.qlib/qlib_data/multiasset_data", region="us")

from qlib.data import D

# every symbol that was ever in the pool, with its full history (the backtest config applies membership dates)
instruments = D.list_instruments(D.instruments("multiasset"), as_list=True)
fields = ["$open", "$close", "$high", "$low", "$volume", "$factor"]


def calendar_features() -> pd.DataFrame:
    """Position of each trading day within its month and quarter (0 = first / last trading day).

    Exchange calendars are published in advance, so counting the days still to come is not look-ahead.
    The final month and quarter in the data may be incomplete, so their "days to end" is left empty.
    """
    days = pd.DatetimeIndex(D.calendar(freq="day"), name="datetime")
    cal = pd.DataFrame(index=days)
    month = cal.groupby(days.to_period("M")).cumcount
    cal["$days_since_month_start"] = month()
    for name, freq in (("$days_to_month_end", "M"), ("$days_to_quarter_end", "Q")):
        period = days.to_period(freq)
        cal[name] = cal.groupby(period).cumcount(ascending=False).astype(float)
        cal.loc[period == period[-1], name] = float("nan")
    return cal


def add_calendar(data: pd.DataFrame) -> pd.DataFrame:
    return data.join(calendar_features(), on="datetime")


data = D.features(instruments, fields, freq="day").swaplevel().sort_index().loc["2008-12-29":].sort_index()

add_calendar(data).to_hdf("./daily_pv_all.h5", key="data")


# Debug sample: 100 instruments that have data in the debug window: every bond ETF and FX series, then stocks.
debug = D.features(instruments, fields, start_time="2018-01-01", end_time="2019-12-31", freq="day").swaplevel().sort_index()
debug_instruments = debug.reset_index()["instrument"].unique()
stocks = set(D.list_instruments(D.instruments("nasdaq100"), as_list=True))
others = [i for i in debug_instruments if i not in stocks]
debug_instruments = others + [i for i in debug_instruments if i in stocks][: 100 - len(others)]
data = debug.swaplevel().loc[sorted(debug_instruments)].swaplevel().sort_index()

add_calendar(data).to_hdf("./daily_pv_debug.h5", key="data")
