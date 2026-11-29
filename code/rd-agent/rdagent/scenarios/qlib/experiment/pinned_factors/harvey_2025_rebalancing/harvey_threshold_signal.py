"""Threshold rebalancing signal of Harvey, Mazzoleni and Melone, "The Unintended Consequences of Rebalancing".

Hand-written from Section 1.2 and Appendix B; used as is, never generated or edited by the model.

A 60/40 stock-bond portfolio drifts with returns (w is the stock weight):

    drift(w, R_s, R_b) = w (1 + R_s) / (w (1 + R_s) + (1 - w)(1 + R_b))

For a threshold delta the simulated weight is reset to 60% after a day on which it was too far off (eq. for w^T):

    w_{t+1} = 60%                              if |w_t - 60%| >= delta
    w_{t+1} = drift(w_t, R_s,t+1, R_b,t+1)     otherwise

and the signal is the drifted weight's distance from target (B.1):

    signal^delta_{t+1} = drift(w_t, R_s,t+1, R_b,t+1) - 60%

The factor is the average of signal^delta over delta = 0%, 0.1%, ..., 2.5% (eq. 2). A positive value means stocks
are overweight. The paper uses S&P 500 and 10-year Treasury note futures; the SPY and IEF funds stand in for them.
The value is market-wide: every instrument gets the same number on a given day.
"""

import numpy as np
import pandas as pd

TARGET = 0.60
DELTAS = np.arange(26) * 0.001  # 0% to 2.5% in steps of 0.1%
STOCKS, BONDS = "SPY", "IEF"


def drift(weight, stock_return, bond_return):
    grown = weight * (1.0 + stock_return)
    return grown / (grown + (1.0 - weight) * (1.0 + bond_return))


def threshold_signal_one(stock_returns: pd.Series, bond_returns: pd.Series, delta: float) -> pd.Series:
    """signal^delta for each day, from returns up to and including that day. The portfolio starts on target."""
    signal = np.empty(len(stock_returns))
    weight = TARGET
    for i, (rs, rb) in enumerate(zip(stock_returns.to_numpy(), bond_returns.to_numpy())):
        drifted = drift(weight, rs, rb)
        signal[i] = drifted - TARGET
        # the tiny allowance keeps "|w - 60%| >= delta" true when the two are equal apart from rounding
        weight = TARGET if abs(weight - TARGET) >= delta - 1e-12 else drifted
    return pd.Series(signal, index=stock_returns.index)


def threshold_signal(stock_returns: pd.Series, bond_returns: pd.Series) -> pd.Series:
    return sum(threshold_signal_one(stock_returns, bond_returns, d) for d in DELTAS) / len(DELTAS)


def asset_returns(data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Daily close-to-close returns of the two funds, on the days both have a price."""
    close = data["$close"].loc[data.index.get_level_values("instrument").isin([STOCKS, BONDS])]
    close = close.unstack("instrument").sort_index()
    if STOCKS not in close or BONDS not in close:
        raise ValueError(f"The data must contain {STOCKS} and {BONDS}")
    returns = close[[STOCKS, BONDS]].astype(float).dropna().pct_change().dropna()
    return returns[STOCKS], returns[BONDS]


def calculate_harvey_threshold_signal() -> None:
    data = pd.read_hdf("daily_pv.h5", key="data").sort_index()
    signal = threshold_signal(*asset_returns(data))
    values = signal.reindex(data.index.get_level_values("datetime"))
    result = pd.DataFrame({"Harvey_Threshold_Signal": values.to_numpy()}, index=data.index)
    result.to_hdf("result.h5", key="data", mode="w")


if __name__ == "__main__":
    calculate_harvey_threshold_signal()
