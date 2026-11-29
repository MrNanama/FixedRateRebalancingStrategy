"""Run the coded rule through the fixed checks and backtest."""

import subprocess

import numpy as np

from rdagent.components.coder.factor_coder.config import FACTOR_COSTEER_SETTINGS
from rdagent.components.coder.factor_coder.past_data_check import _run, find_look_ahead
from rdagent.core.developer import Developer
from rdagent.core.exception import FactorEmptyError
from rdagent.core.experiment import Experiment
from rdagent.scenarios.qlib.timing import backtest
from rdagent.scenarios.qlib.timing.proposal import current_best
from rdagent.scenarios.qlib.timing.scenario import TimingScenario


def run_position(code: str, scen: TimingScenario, data=None, market=None):
    """The position the code produces. Raises FactorEmptyError if it breaks a rule or cannot be run."""
    data = scen.data if data is None else data
    market = scen.market if market is None else market
    problem = backtest.code_problem(code)
    if problem is None:
        try:
            problem = find_look_ahead(code, data, python_bin=FACTOR_COSTEER_SETTINGS.python_bin, timeout=600)
            if problem is None:
                result = _run(code, data, 0, FACTOR_COSTEER_SETTINGS.python_bin, 600)
                return backtest.positions_from_result(result, market.index)
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            problem = str(error)
    raise FactorEmptyError(f"The rule was not tested: {problem}")


class TimingRunner(Developer):
    def __init__(self, scen: TimingScenario) -> None:
        super().__init__(scen)
        self.trace = None  # set by the loop, so that results can be compared with the current best rule

    def develop(self, exp: Experiment) -> Experiment:
        scen: TimingScenario = self.scen
        workspace = exp.sub_workspace_list[0]
        if workspace is None or "factor.py" not in workspace.file_dict:
            raise FactorEmptyError("No code was produced")
        code = workspace.file_dict["factor.py"]
        position = run_position(code, scen)
        best = current_best(self.trace, scen)
        metrics = backtest.metrics(position, scen.market)
        exp.result = {
            "code": code,
            "position": position,
            "metrics": metrics,
            "compared_with": best["name"],
            "improvement": backtest.improvement(position, best["position"], scen.market),
            "share_of_random_tweaks_below": round(float(np.mean(np.array(scen.random_sharpes) < metrics["sharpe"])), 3),
            "share_of_days_changed": round(float(((position - best["position"]).abs() > 1e-6).mean()), 3),
        }
        return exp
