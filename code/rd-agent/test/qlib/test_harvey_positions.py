"""The trading rule of section 4, and that no position uses information from after its decision day."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

module = runpy.run_path(str(Path(__file__).parents[2] / "research/harvey_trading_test.py"), run_name="not_main")
positions = module["positions"]


def two_months():
    days = pd.bdate_range("2020-01-02", "2020-02-28")
    month = days.to_period("M")
    to_end = pd.Series(days, index=days).groupby(month).cumcount(ascending=False)
    rng = np.random.default_rng(0)
    threshold = pd.Series(rng.normal(0, 0.005, len(days)), index=days)
    calendar = pd.Series(rng.normal(0, 0.01, len(days)), index=days)
    return days, to_end, threshold, calendar


def test_paper_trading_rule():
    days, to_end, threshold, calendar = two_months()
    w = positions(threshold, calendar, to_end)
    np.testing.assert_allclose(w["threshold"], -threshold / 0.015)
    last_week = to_end <= 4
    np.testing.assert_allclose(w["calendar"][last_week], np.sign(-calendar[last_week]))
    january = days[days.month == 1]
    first_of_february = days[days.month == 2][0]
    assert w["calendar"][first_of_february] == np.sign(calendar[january[-4]])  # fourth-last day, positive sign
    quiet = ~last_week & (days != first_of_february)
    assert (w["calendar"][quiet] == 0).all()
    np.testing.assert_allclose(w["combined"], (w["threshold"] + w["calendar"]) / 2)


def test_first_month_has_no_reversal_position():
    days, to_end, threshold, calendar = two_months()
    assert positions(threshold, calendar, to_end)["calendar"].iloc[0] == 0


def test_positions_do_not_change_when_later_data_is_removed():
    days, to_end, threshold, calendar = two_months()
    full = positions(threshold, calendar, to_end)
    for cut in (10, 25, len(days) - 3):
        short = positions(threshold[:cut], calendar[:cut], to_end[:cut])
        pd.testing.assert_frame_equal(full.iloc[:cut], short)


def test_bootstrap_interval_brackets_a_clear_positive_series():
    r = pd.Series(np.random.default_rng(1).normal(0.001, 0.005, 2000))
    low, high = module["bootstrap_interval"](r, draws=500)
    assert 0 < low < module["sharpe"](r) < high
    assert module["sharpe"](pd.Series([0.01, -0.01] * 50)) == pytest.approx(0.0, abs=1e-9)
