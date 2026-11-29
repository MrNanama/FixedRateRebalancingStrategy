"""Write the two funds' daily data up to a date. Run inside the Qlib image: python export_data.py OUT END"""

import sys

import pandas as pd
import qlib
from qlib.data import D

FIELDS = ["$open", "$close", "$high", "$low", "$volume", "$factor"]
START = "2002-07-30"  # the bond fund's first days


def calendar_features() -> pd.DataFrame:
    """Position of each trading day in its month and quarter (0 = first / last), as in
    factor_data_template/generate.py: these are not stored in the data. Counted on the whole exchange calendar,
    so they are right at the end of a shortened sample; the calendar's own unfinished month is left empty."""
    days = pd.DatetimeIndex(D.calendar(freq="day"), name="datetime")
    cal = pd.DataFrame(index=days)
    cal["$days_since_month_start"] = cal.groupby(days.to_period("M")).cumcount()
    for name, freq in (("$days_to_month_end", "M"), ("$days_to_quarter_end", "Q")):
        period = days.to_period(freq)
        cal[name] = cal.groupby(period).cumcount(ascending=False).astype(float)
        cal.loc[period == period[-1], name] = float("nan")
    return cal


def main(out: str, end: str) -> None:
    qlib.init(provider_uri="/data", region="us")
    frame = D.features(["SPY", "IEF"], FIELDS, start_time=START, end_time=end)
    frame = frame.swaplevel().sort_index().dropna(subset=["$close"])
    frame.index.names = ["datetime", "instrument"]
    frame = frame.join(calendar_features(), on="datetime")
    frame.to_hdf(out, key="data", mode="w")
    for name, part in frame.groupby(level="instrument"):
        days = part.index.get_level_values("datetime")
        print(f"{name}: {len(part)} days, {days.min().date()} to {days.max().date()}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
