"""The return split, cleaning and ranking used by research/lou_polk_skouras_test.py."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

m = runpy.run_path(str(Path(__file__).parents[2] / "research/lou_polk_skouras_test.py"), run_name="not_main")


def prices(days=70, names=10, seed=0):
    index = pd.bdate_range("2020-01-02", periods=days)
    rng = np.random.default_rng(seed)
    columns = [f"S{i}" for i in range(names)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (days, names)), axis=0)), index=index, columns=columns)
    opens = close.shift(1).fillna(100) * (1 + rng.normal(0, 0.005, (days, names)))
    high = np.maximum(opens, close) * 1.001
    low = np.minimum(opens, close) * 0.999
    return opens, high, low, close


def test_overnight_and_daytime_multiply_to_close_to_close():
    opens, high, low, close = prices()
    night, day, bad = m["components"](opens, high, low, close)
    assert not bad.any().any()
    total = (1 + night) * (1 + day) - 1
    np.testing.assert_allclose(total.iloc[1:], (close / close.shift(1) - 1).iloc[1:], atol=1e-12)
    assert night.iloc[5, 0] == pytest.approx(opens.iloc[5, 0] / close.iloc[4, 0] - 1)


def test_open_outside_the_days_range_is_dropped_with_the_next_overnight_only():
    opens, high, low, close = prices()
    opens.iloc[10, 0] = high.iloc[10, 0] * 3
    night, day, bad = m["components"](opens, high, low, close)
    assert bad.sum().sum() == 1
    assert np.isnan(night.iloc[10, 0]) and np.isnan(day.iloc[10, 0]) and np.isnan(night.iloc[11, 0])
    assert np.isfinite(day.iloc[11, 0]) and np.isfinite(night.iloc[12, 0])


def test_large_but_consistent_moves_are_kept():
    opens, high, low, close = prices()
    opens.iloc[10, 0] = close.iloc[9, 0] * 1.4
    high.iloc[10, 0] = opens.iloc[10, 0] * 1.01
    night, _, bad = m["components"](opens, high, low, close)
    assert not bad.iloc[10, 0] and night.iloc[10, 0] == pytest.approx(0.4)


def test_ranking_uses_only_the_previous_month():
    opens, high, low, close = prices(days=90, names=30)
    night, _, _ = m["components"](opens, high, low, close)
    total, count = m["monthly"](night)
    member = pd.DataFrame(True, index=total.index, columns=total.columns)
    top, bottom = m["form_groups"](total, count, member)
    assert not top.iloc[0].any()  # nothing to rank on in the first month
    assert top.iloc[1].sum() == 6 and bottom.iloc[1].sum() == 6
    assert set(top.columns[top.iloc[1]]) == set(total.iloc[0].nlargest(6).index)
    changed = total.copy()
    changed.iloc[1:] = -changed.iloc[1:]  # later months must not matter
    again, _ = m["form_groups"](changed, count, member)
    pd.testing.assert_series_equal(top.iloc[1], again.iloc[1])


def test_non_members_are_not_ranked():
    opens, high, low, close = prices(days=90, names=30)
    night, _, _ = m["components"](opens, high, low, close)
    total, count = m["monthly"](night)
    member = pd.DataFrame(True, index=total.index, columns=total.columns)
    member["S0"] = False
    top, bottom = m["form_groups"](total, count, member)
    assert not top["S0"].any() and not bottom["S0"].any()


def test_newey_west_matches_the_ordinary_t_for_no_lags():
    x = pd.Series(np.random.default_rng(3).normal(0.5, 1, 200))
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert m["newey_west_t"](x, lags=0) == pytest.approx(plain)
