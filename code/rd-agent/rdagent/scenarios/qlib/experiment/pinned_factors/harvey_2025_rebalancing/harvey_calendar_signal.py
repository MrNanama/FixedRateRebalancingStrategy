"""Calendar rebalancing signal of Harvey, Mazzoleni and Melone, "The Unintended Consequences of Rebalancing".

Hand-written from Section 1.2 and Appendix B; used as is, never generated or edited by the model.

A 60/40 stock-bond portfolio drifts with returns (w is the stock weight):

    drift(w, R_s, R_b) = w (1 + R_s) / (w (1 + R_s) + (1 - w)(1 + R_b))

It is rebalanced on the last business day of every month (eq. for w^C):

    w_{t+1} = 60%                              if t is the last business day of the month
    w_{t+1} = drift(w_t, R_s,t+1, R_b,t+1)     otherwise

and the signal is the drifted weight's distance from target (B.2):

    signal_{t+1} = drift(w_t, R_s,t+1, R_b,t+1) - 60%

A positive value means stocks are overweight. The paper finds its effect in the last five trading days of the month
($days_to_month_end <= 4). Month ends come from the calendar column, which is known in advance. The paper uses
S&P 500 and 10-year Treasury note futures; the SPY and IEF funds stand in for them. The value is market-wide:
every instrument gets the same number on a given day.
"""

import numpy as np
import pandas as pd

TARGET = 0.60
STOCKS, BONDS = "SPY", "IEF"


def drift(weight, stock_return, bond_return):
    grown = weight * (1.0 + stock_return)
    return grown / (grown + (1.0 - weight) * (1.0 + bond_return))


def calendar_signal(stock_returns: pd.Series, bond_returns: pd.Series, last_day_of_month: pd.Series) -> pd.Series:
    """The signal for each day. ``last_day_of_month`` is True on a month's last business day."""
    signal = np.empty(len(stock_returns))
    weight = TARGET
    previous_was_last = False
    flags = last_day_of_month.reindex(stock_returns.index).fillna(False).astype(bool).to_numpy()
    for i, (rs, rb) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy())):
        drifted = drift(weight, rs, rb)
        signal[i] = drifted - TARGET
        weight = TARGET if previous_was_last else drifted  # "previous" is day t in w_{t+1}
        previous_was_last = flags[i]
    return pd.Series(signal, index=stock_returns.index)


def asset_returns(data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Daily close-to-close returns of the two funds, on the days both have a price."""
    close = data["$close"].loc[data.index.get_level_values("instrument").isin([STOCKS, BONDS])]
    close = close.unstack("instrument").sort_index()
    if STOCKS not in close or BONDS not in close:
        raise ValueError(f"The data must contain {STOCKS} and {BONDS}")
    returns = close[[STOCKS, BONDS]].astype(float).dropna().pct_change().dropna()
    return returns[STOCKS], returns[BONDS]


def calculate_harvey_calendar_signal() -> None:
    data = pd.read_hdf("daily_pv.h5", key="data").sort_index()
    last_day = data["$days_to_month_end"].groupby(level="datetime").first() == 0
    signal = calendar_signal(*asset_returns(data), last_day)
    values = signal.reindex(data.index.get_level_values("datetime"))
    result = pd.DataFrame({"Harvey_Calendar_Signal": values.to_numpy()}, index=data.index)
    result.to_hdf("result.h5", key="data", mode="w")


if __name__ == "__main__":
    calculate_harvey_calendar_signal()
