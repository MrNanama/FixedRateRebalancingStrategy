"""Front-running rebalancing flows: Harvey, Mazzoleni and Melone, "The Unintended Consequences of Rebalancing".

The position decided at the close of day t is long SPY and short IEF by the same amount when positive:

    position = (m_threshold + m_calendar) / 2

A simulated 60/40 stock-bond portfolio drifts with returns, drift(w) = w (1 + R_s) / (w (1 + R_s) + (1 - w)(1 + R_b)).
Threshold signal: the drifted weight minus 60%, averaged over 26 portfolios that are each reset to 60% after a day
on which their weight was at least delta away from it, delta = 0%, 0.1%, ..., 2.5%.
Calendar signal: the drifted weight minus 60% of a portfolio reset to 60% after the last business day of each month.

    m_threshold = -Threshold / 1.5%
    m_calendar  = sign(-Calendar)                                    in the last five trading days of a month
                = sign(Calendar on the 4th-last day of the previous month)   on the first trading day of a month
                = 0                                                  otherwise
"""

import numpy as np
import pandas as pd

TARGET = 0.60
DELTAS = np.arange(26) * 0.001
SCALE = 0.015
WINDOW = 5  # trading days at the end of the month in which the calendar signal is traded
THRESHOLD_SHARE = 0.5


def drift(weight, stock_return, bond_return):
    grown = weight * (1.0 + stock_return)
    return grown / (grown + (1.0 - weight) * (1.0 + bond_return))


def threshold_signal(stock_returns: pd.Series, bond_returns: pd.Series, target=TARGET, deltas=DELTAS) -> pd.Series:
    deltas = np.asarray(deltas, dtype=float)
    weights = np.full(len(deltas), target)
    signal = np.empty(len(stock_returns))
    for i, (rs, rb) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy())):
        drifted = drift(weights, rs, rb)
        signal[i] = drifted.mean() - target
        # the tiny allowance keeps "|w - target| >= delta" true when the two are equal apart from rounding
        weights = np.where(np.abs(weights - target) >= deltas - 1e-12, target, drifted)
    return pd.Series(signal, index=stock_returns.index)


def calendar_signal(stock_returns: pd.Series, bond_returns: pd.Series, last_day: pd.Series, target=TARGET) -> pd.Series:
    signal = np.empty(len(stock_returns))
    weight, previous_was_last = target, False
    for i, (rs, rb, last) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy(), last_day.to_numpy())):
        drifted = drift(weight, rs, rb)
        signal[i] = drifted - target
        weight = target if previous_was_last else drifted
        previous_was_last = bool(last)
    return pd.Series(signal, index=stock_returns.index)


def position(stock_returns, bond_returns, days_to_month_end, target=TARGET, deltas=DELTAS, scale=SCALE,
             window=WINDOW, threshold_share=THRESHOLD_SHARE) -> pd.Series:
    threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
    calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
    m_threshold = -threshold / scale
    last_week = days_to_month_end <= window - 1
    m_calendar = pd.Series(0.0, index=stock_returns.index)
    m_calendar[last_week] = np.sign(-calendar[last_week])
    month = stock_returns.index.to_period("M")
    month_of_day = pd.Series(month, index=stock_returns.index)
    first_day = month_of_day.ne(month_of_day.shift(1))
    # one value per month (its 4th-last day when the window is five days), carried to the following month
    previous = calendar.where(days_to_month_end == window - 2).groupby(month).max().shift(1)
    reversal = pd.Series(previous.reindex(month).to_numpy(), index=stock_returns.index)
    m_calendar[first_day] = np.sign(reversal[first_day]).fillna(0.0)
    return threshold_share * m_threshold + (1 - threshold_share) * m_calendar


def calculate_position() -> None:
    data = pd.read_hdf("daily_pv.h5", key="data").sort_index()
    close = data["$close"].unstack("instrument")[["SPY", "IEF"]].astype(float).dropna()
    returns = close.pct_change().dropna()
    to_end = data["$days_to_month_end"].xs("SPY", level="instrument").reindex(returns.index)
    values = position(returns["SPY"], returns["IEF"], to_end)
    result = pd.DataFrame({"position": values.reindex(data.index.get_level_values("datetime")).to_numpy()}, index=data.index)
    result.to_hdf("result.h5", key="data", mode="w")


if __name__ == "__main__":
    calculate_position()
