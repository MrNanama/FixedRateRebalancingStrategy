import numpy as np
import pandas as pd

TARGET = 0.60
DELTAS = np.arange(26) * 0.001
SCALE = 0.015
WINDOW = 5  # trading days at the end of the month in which the calendar signal is traded
THRESHOLD_SHARE = 0.5
CALENDAR_SCALE = 0.005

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
        # The tiny allowance preserves threshold equality apart from rounding.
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

def tail_risk_overlay(stock_returns: pd.Series) -> pd.Series:
    returns = stock_returns.to_numpy(dtype=float)
    raw = np.zeros(len(returns), dtype=float)
    for end in range(63, len(returns) + 1):
        sample = returns[end - 63:end]
        if not np.isfinite(sample).all() or np.all(sample == sample[0]):
            continue
        centered = sample - sample.mean()
        scale = np.sqrt(np.mean(centered ** 2))
        if scale == 0.0:
            continue
        skew = np.mean((centered / scale) ** 3)
        raw[end - 1] = -0.25 * np.sign(skew) * np.clip((abs(skew) - 0.25) / 1.25, 0.0, 1.0)
    j = pd.Series(raw, index=stock_returns.index)
    return (j + j.shift(1, fill_value=0.0) + j.shift(2, fill_value=0.0) +
            j.shift(3, fill_value=0.0) + j.shift(4, fill_value=0.0)) / 5.0

def position(stock_returns, bond_returns, days_to_month_end, days_since_month_start, intraday_overlay,
             target=TARGET, deltas=DELTAS, scale=SCALE, window=WINDOW,
             threshold_share=THRESHOLD_SHARE) -> pd.Series:
    threshold = threshold_signal(stock_returns, bond_returns, target, deltas)
    calendar = calendar_signal(stock_returns, bond_returns, days_to_month_end == 0, target)
    m_threshold = -threshold / scale

    first_day = days_since_month_start == 0
    last_week = days_to_month_end.between(0, window - 1) & ~first_day
    m_calendar = pd.Series(0.0, index=stock_returns.index)
    m_calendar[last_week] = (-calendar[last_week] / CALENDAR_SCALE).clip(-1.0, 1.0)

    month = stock_returns.index.to_period('M')
    reference_day = days_to_month_end == window - 2
    reference = calendar[reference_day].groupby(month[reference_day.to_numpy()]).max()
    reversal = pd.Series(reference.reindex(month[first_day.to_numpy()] - 1).to_numpy(),
                         index=stock_returns.index[first_day.to_numpy()])
    m_calendar[first_day] = np.sign(reversal).fillna(0.0)
    month_end_overlay = -0.25 * (days_to_month_end == 1).fillna(False)
    return (threshold_share * m_threshold + (1 - threshold_share) * m_calendar +
            intraday_overlay + month_end_overlay + tail_risk_overlay(stock_returns)).clip(-1.5, 1.5)

def calculate_position() -> None:
    data = pd.read_hdf('daily_pv.h5', key='data')
    result = pd.DataFrame({'position': 0.0}, index=data.index)
    if not data.empty:
        close = data['$close'].unstack('instrument').reindex(columns=['SPY', 'IEF']).sort_index().astype(float).dropna()
        returns = close.pct_change(fill_method=None).dropna()
        if not returns.empty:
            spy = data.xs('SPY', level='instrument').reindex(returns.index)
            # Use the adjusted OHLC open directly, without applying $factor a second time.
            opens = data['$open'].unstack('instrument').reindex(index=returns.index, columns=close.columns).astype(float)
            log_moves = np.log(close.reindex(returns.index) / opens.where(opens > 0.0))
            intraday_spread = log_moves['SPY'] - log_moves['IEF']
            intraday_overlay = (-0.20 * np.sign(intraday_spread) *
                                ((intraday_spread.abs() - 0.005) / 0.015).clip(0.0, 1.0)).fillna(0.0)
            values = position(returns['SPY'], returns['IEF'], spy['$days_to_month_end'],
                              spy['$days_since_month_start'], intraday_overlay)
            values = values.where(np.isfinite(returns).all(axis=1), 0.0)
            result['position'] = values.reindex(data.index.get_level_values('datetime'), fill_value=0.0).to_numpy()
    result.to_hdf('result.h5', key='data', mode='w')

if __name__ == '__main__':
    calculate_position()
