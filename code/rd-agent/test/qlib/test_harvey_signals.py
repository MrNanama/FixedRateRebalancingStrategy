"""The hand-written Harvey rebalancing signals against the paper's rules and worked example."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FOLDER = Path(__file__).parents[2] / "rdagent/scenarios/qlib/experiment/pinned_factors/harvey_2025_rebalancing"
threshold = runpy.run_path(str(FOLDER / "harvey_threshold_signal.py"))
calendar = runpy.run_path(str(FOLDER / "harvey_calendar_signal.py"))


def series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-27", periods=len(values)), dtype=float)


def test_worked_example_from_the_paper():
    # 60/40, stocks +10% and bonds flat: stocks become 66/106 = 62.26% of the portfolio
    assert threshold["drift"](0.60, 0.10, 0.0) == pytest.approx(66 / 106)
    assert calendar["drift"](0.60, 0.10, 0.0) == pytest.approx(0.6226, abs=1e-4)
    # restoring 60/40 means selling about 2.4% of the initial 100
    assert (66 / 106 - 0.60) * 106 == pytest.approx(0.60 * 0.40 * 0.10 * 100, abs=1e-9)


def test_signals_start_as_the_one_day_drift():
    stocks, bonds = series([0.10]), series([0.0])
    for signal in (
        threshold["threshold_signal_one"](stocks, bonds, 0.02),
        calendar["calendar_signal"](stocks, bonds, series([0])),
    ):
        assert signal.iloc[0] == pytest.approx(66 / 106 - 0.60)


def test_zero_threshold_resets_every_day():
    stocks, bonds = series([0.03, -0.02, 0.01, 0.04]), series([0.0, 0.01, -0.01, 0.0])
    signal = threshold["threshold_signal_one"](stocks, bonds, 0.0)
    expected = threshold["drift"](0.60, stocks, bonds) - 0.60
    np.testing.assert_allclose(signal.to_numpy(), expected.to_numpy())


@pytest.mark.parametrize("direction", [1, -1])
def test_threshold_reset_applies_in_both_directions_the_day_after_the_breach(direction):
    drift = threshold["drift"]
    stocks, bonds = series([0.10 * direction, 0.01, 0.02]), series([0.0, 0.0, 0.0])
    signal = threshold["threshold_signal_one"](stocks, bonds, 0.02)
    w1 = drift(0.60, stocks.iloc[0], 0.0)  # off target by more than 2%
    assert abs(w1 - 0.60) >= 0.02
    assert signal.iloc[1] == pytest.approx(drift(w1, 0.01, 0.0) - 0.60)  # still measured from the drifted weight
    assert signal.iloc[2] == pytest.approx(drift(0.60, 0.02, 0.0) - 0.60)  # reset: only the last day's move


def test_threshold_not_reset_inside_the_band():
    drift = threshold["drift"]
    stocks, bonds = series([0.01, 0.01, 0.01]), series([0.0, 0.0, 0.0])
    signal = threshold["threshold_signal_one"](stocks, bonds, 0.02)
    weight = 0.60
    for i in range(3):
        weight = drift(weight, 0.01, 0.0)
        assert signal.iloc[i] == pytest.approx(weight - 0.60)


def test_threshold_averages_26_bands():
    assert len(threshold["DELTAS"]) == 26
    assert threshold["DELTAS"][0] == 0 and threshold["DELTAS"][-1] == pytest.approx(0.025)
    rng = np.random.default_rng(0)
    stocks, bonds = series(rng.normal(0, 0.02, 60)), series(rng.normal(0, 0.005, 60))
    each = [threshold["threshold_signal_one"](stocks, bonds, d) for d in threshold["DELTAS"]]
    np.testing.assert_allclose(threshold["threshold_signal"](stocks, bonds).to_numpy(), sum(each).to_numpy() / 26)


def test_calendar_resets_after_the_last_business_day():
    drift = calendar["drift"]
    stocks, bonds = series([0.02] * 8), series([0.0] * 8)
    last = series([0, 0, 0, 0, 1, 0, 0, 0])  # day 4 is the month's last business day
    signal = calendar["calendar_signal"](stocks, bonds, last)
    weight = 0.60
    for i in range(6):  # drifts through the month end and into the first day after it
        weight = drift(weight, 0.02, 0.0)
        assert signal.iloc[i] == pytest.approx(weight - 0.60)
    assert signal.iloc[6] == pytest.approx(drift(0.60, 0.02, 0.0) - 0.60)
    assert signal.iloc[7] == pytest.approx(drift(drift(0.60, 0.02, 0.0), 0.02, 0.0) - 0.60)


def test_later_data_never_changes_earlier_values():
    rng = np.random.default_rng(1)
    stocks, bonds = series(rng.normal(0, 0.02, 120)), series(rng.normal(0, 0.005, 120))
    last = pd.Series(stocks.index.month, index=stocks.index).diff(-1).fillna(0) != 0
    for full, short in (
        (threshold["threshold_signal"](stocks, bonds), threshold["threshold_signal"](stocks[:70], bonds[:70])),
        (calendar["calendar_signal"](stocks, bonds, last), calendar["calendar_signal"](stocks[:70], bonds[:70], last)),
    ):
        np.testing.assert_allclose(full.iloc[:70].to_numpy(), short.to_numpy())
