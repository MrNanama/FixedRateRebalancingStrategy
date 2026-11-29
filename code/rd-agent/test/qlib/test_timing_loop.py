"""The fixed checks of the timing-rule loop: backtest, prediction test, code rules, verdicts and spending limit."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rdagent.scenarios.qlib.timing import backtest
from rdagent.scenarios.qlib.timing.budget import BudgetExceeded, SpendGuard
from rdagent.scenarios.qlib.timing.feedback import decide, read_review
from rdagent.scenarios.qlib.timing.proposal import read_proposal

ROOT = Path(__file__).parents[2]
BASELINE = ROOT / "rdagent/scenarios/qlib/timing/baseline_strategy.py"


def synthetic(start="2002-07-30", end="2008-12-31", seed=0) -> pd.DataFrame:
    days = pd.bdate_range(start, "2009-03-31")
    cal = pd.DataFrame(index=days)
    cal["$days_since_month_start"] = cal.groupby(days.to_period("M")).cumcount()
    for name, freq in (("$days_to_month_end", "M"), ("$days_to_quarter_end", "Q")):
        cal[name] = cal.groupby(days.to_period(freq)).cumcount(ascending=False).astype(float)
    rng = np.random.default_rng(seed)
    parts = {}
    for name, vol in (("IEF", 0.004), ("SPY", 0.012)):
        close = 100 * np.exp(np.cumsum(rng.normal(0, vol, len(days))))
        frame = cal.copy()
        frame["$close"] = close
        frame["$open"] = close * (1 + rng.normal(0, vol / 3, len(days)))
        parts[name] = frame
    data = pd.concat(parts, names=["instrument", "datetime"]).swaplevel().sort_index()
    return data[data.index.get_level_values("datetime") <= end]


@pytest.fixture(scope="module")
def market():
    return backtest.market_frame(synthetic())


def test_missing_calendar_columns_are_an_error():
    data = synthetic()
    data["$days_to_month_end"] = np.nan
    with pytest.raises(ValueError, match="calendar column"):
        backtest.market_frame(data)


def test_position_earns_the_next_days_gap_after_costs(market):
    position = pd.Series(0.0, index=market.index)
    day = market.index[600]
    position[day] = 1.0
    out = backtest.daily_returns(position, market, cost_bp=1.0)
    after, later = market.index[601], market.index[602]
    assert out.gross[after] == pytest.approx(market.gap[after])
    assert out.gross[day] == 0
    assert out.net[after] == pytest.approx(market.gap[after] - 2e-4)  # entering: one unit on each of two funds
    assert out.net[later] == pytest.approx(-2e-4)  # leaving


def test_positions_must_be_market_wide_and_are_limited(market):
    data = synthetic()
    result = pd.DataFrame({"position": 5.0}, index=data.index)
    assert (backtest.positions_from_result(result, market.index) == backtest.CAP).all()
    result.iloc[0::2, 0] = -5.0
    with pytest.raises(ValueError, match="market-wide"):
        backtest.positions_from_result(result, market.index)
    with pytest.raises(ValueError, match="missing"):
        backtest.positions_from_result(pd.DataFrame({"position": np.nan}, index=data.index), market.index)


def test_improvement_needs_a_reliably_higher_sharpe(market):
    zero = pd.Series(0.0, index=market.index)
    foresight = np.sign(market.gap.shift(-1)).fillna(0)  # deliberately uses the future, to make a clear winner
    assert backtest.improvement(foresight, zero + 0.5, market)["improves"]
    assert not backtest.improvement(zero + 0.5, zero + 0.5, market)["improves"]
    assert not backtest.improvement(zero + 0.5, foresight, market)["improves"]


def test_improvement_must_show_in_both_halves(market):
    steady = pd.Series(0.5, index=market.index)
    foresight = np.sign(market.gap.shift(-1)).fillna(0)  # deliberately uses the future
    days = backtest.daily_returns(steady, market).index
    later = pd.Series(market.index >= days[len(days) // 2], index=market.index)
    both = backtest.improvement(steady + 0.1 * foresight, steady, market)
    assert both["improves"] and both["sharpe_difference_first_half"] > 0 and both["sharpe_difference_second_half"] > 0
    one = backtest.improvement(steady + foresight.where(~later, -0.05 * foresight), steady, market)
    assert one["sharpe_difference"] > 0 and one["share_of_resamples_better"] >= backtest.REQUIRED_SHARE
    assert one["sharpe_difference_second_half"] < 0 and not one["improves"]


def test_starting_rule_uses_no_later_data(market):
    rule = runpy.run_path(str(BASELINE), run_name="x")
    cut = market.index[900]
    short = market.loc[:cut]
    full_position = rule["position"](market.spy_return, market.ief_return, market.to_end)
    short_position = rule["position"](short.spy_return, short.ief_return, short.to_end)
    pd.testing.assert_series_equal(full_position.loc[:cut], short_position)


def test_starting_rule_matches_the_hand_checked_signals(market):
    rule = runpy.run_path(str(BASELINE), run_name="x")
    pinned = ROOT / "rdagent/scenarios/qlib/experiment/pinned_factors/harvey_2025_rebalancing"
    threshold = runpy.run_path(str(pinned / "harvey_threshold_signal.py"))["threshold_signal"]
    calendar = runpy.run_path(str(pinned / "harvey_calendar_signal.py"))["calendar_signal"]
    s, b = market.spy_return, market.ief_return
    np.testing.assert_allclose(rule["threshold_signal"](s, b), threshold(s, b), atol=1e-12)
    np.testing.assert_allclose(rule["calendar_signal"](s, b, market.to_end == 0), calendar(s, b, market.to_end == 0),
                               atol=1e-12)


@pytest.mark.parametrize(
    "line",
    [
        "import os",
        "from pathlib import Path",
        "x = pd.read_csv('daily_pv.h5')",
        "x = pd.read_hdf('/somewhere/else/daily_pv.h5')",
        "df.to_csv('out.csv')",
        "x = open('daily_pv.h5')",
        "x = np.load('a.npy')",
        "mask = days > '2008-09-01'",
        "mask = year == 2008",
        "x = pd.__builtins__",
    ],
)
def test_code_rules_reject(line):
    assert backtest.code_problem(f"import numpy as np\nimport pandas as pd\n{line}\n") is not None


def test_code_rules_accept_the_starting_rule():
    assert backtest.code_problem(BASELINE.read_text()) is None


def test_control_starting_point_runs_and_lacks_the_calendar_part(tmp_path, monkeypatch):
    from rdagent.app.qlib_rd_loop.harvey import _threshold_only

    code = _threshold_only(BASELINE.read_text())
    assert "calendar_signal" not in code and backtest.code_problem(code) is None
    data = synthetic()
    data.to_hdf(tmp_path / "daily_pv.h5", key="data")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "factor.py").write_text(code)
    runpy.run_path("factor.py", run_name="__main__")
    market = backtest.market_frame(data)
    position = backtest.positions_from_result(pd.read_hdf("result.h5"), market.index)
    rule = runpy.run_path(str(BASELINE), run_name="x")
    expected = (-rule["threshold_signal"](market.spy_return, market.ief_return) / 0.015).clip(-1.5, 1.5)
    np.testing.assert_allclose(position, expected, atol=1e-12)


def reply(**changes):
    value = {"hypothesis": "h", "reason": "r", "economic_mechanism": "m", "mechanism_justification": "j", "formula": "f"}
    value.update(changes)
    return json.dumps(value)


def test_proposals_are_checked():
    assert read_proposal(reply()).economic_mechanism == "m"
    for bad in ("not json", "[]", reply(economic_mechanism=" "), reply(formula=None)):
        with pytest.raises(ValueError):
            read_proposal(bad)


def test_both_gates_are_needed_and_only_a_literal_yes_counts():
    good = read_review(json.dumps({"economically_grounded": True}))
    assert decide({"improves": True}, good)[0]
    assert not decide({"improves": False}, good)[0]
    for text in ("garbage", "[]", "{}", json.dumps({"economically_grounded": "yes"}),
                 json.dumps({"economically_grounded": False})):
        assert not decide({"improves": True}, read_review(text))[0]


def test_control_cases_are_valid_rules(tmp_path, monkeypatch):
    from rdagent.app.qlib_rd_loop.harvey import _control_cases

    data = synthetic()
    market = backtest.market_frame(data)
    scen = SimpleNamespace(market=market, baseline_code=BASELINE.read_text())
    data.to_hdf(tmp_path / "daily_pv.h5", key="data")
    monkeypatch.chdir(tmp_path)
    positions = {}
    for case in _control_cases(scen):
        for side in ("before", "after"):
            assert backtest.code_problem(case[side]) is None, case["label"]
            (tmp_path / "factor.py").write_text(case[side])
            runpy.run_path("factor.py", run_name="__main__")
            positions[side] = backtest.positions_from_result(pd.read_hdf("result.h5"), market.index)
        assert (positions["before"] - positions["after"]).abs().max() > 1e-3, case["label"]


def fake_completion(**kwargs):
    fake_completion.calls.append(kwargs)
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=2000))


def test_spending_limit(tmp_path):
    fake_completion.calls = []
    guard = SpendGuard(tmp_path / "spend.jsonl", cap=0.40, completion=fake_completion)
    request = dict(model="gpt-4o", messages=[{"role": "user", "content": "hello"}], stream=True)
    guard.completion(**request)
    cost = 1000 * 2.5e-6 + 2000 * 10e-6
    assert guard.spent() == pytest.approx(cost)
    sent = fake_completion.calls[0]
    assert sent["stream"] is False and sent["max_completion_tokens"] == 16000 and "max_tokens" not in sent
    guard.completion(**request)
    guard.completion(**request)
    guard.completion(**request)
    guard.completion(**request)
    with pytest.raises(BudgetExceeded):
        for _ in range(100):
            guard.completion(**request)
    assert guard.spent() <= 0.40
    assert SpendGuard(tmp_path / "spend.jsonl", cap=0.40).spent() == guard.spent()  # kept across runs
    assert not issubclass(BudgetExceeded, Exception)
    with pytest.raises(BudgetExceeded, match="No price"):
        guard.completion(model="no-such-model", messages=request["messages"])
