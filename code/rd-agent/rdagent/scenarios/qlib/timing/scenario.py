"""What the loop knows: the data, the starting rule and its results."""

import runpy
from pathlib import Path

import pandas as pd

from rdagent.core.experiment import Task
from rdagent.core.scenario import Scenario
from rdagent.scenarios.qlib.timing import backtest
from rdagent.utils.agent.tpl import T

BASELINE_FILE = Path(__file__).with_name("baseline_strategy.py")
DATA_FILE = "daily_pv.h5"
PAPER_FILE = "paper_excerpt.txt"


class TimingScenario(Scenario):
    """data_folder holds daily_pv.h5 (the development sample only) and paper_excerpt.txt."""

    def __init__(self, data_folder: str | Path | None = None, random_count: int = 200) -> None:
        super().__init__()
        if data_folder is None:
            from rdagent.components.coder.factor_coder.config import FACTOR_COSTEER_SETTINGS

            data_folder = FACTOR_COSTEER_SETTINGS.data_folder
        folder = Path(data_folder)
        self.data = pd.read_hdf(folder / DATA_FILE, key="data").sort_index()
        paper = folder / PAPER_FILE
        self.paper = paper.read_text() if paper.exists() else "(no excerpt available)"
        self.market = backtest.market_frame(self.data)

        baseline = runpy.run_path(str(BASELINE_FILE), run_name="baseline")
        self.baseline_code = BASELINE_FILE.read_text()
        self.baseline_position = baseline["position"](
            self.market.spy_return, self.market.ief_return, self.market.to_end
        ).clip(-backtest.CAP, backtest.CAP)
        self.baseline_metrics = backtest.metrics(self.baseline_position, self.market)
        self.random_sharpes = backtest.random_tweaks(baseline, self.market, count=random_count)

    def text(self, name: str, **kwargs) -> str:
        return T(f".prompts:{name}").r(**kwargs)

    @property
    def background(self) -> str:
        return self.text("background")

    def get_source_data_desc(self, task: Task | None = None) -> str:
        return self.text("source_data")

    @property
    def interface(self) -> str:
        return self.text("interface")

    @property
    def output_format(self) -> str:
        return self.text("output_format")

    @property
    def simulator(self) -> str:
        return self.text("simulator")

    @property
    def rich_style_description(self) -> str:
        return self.text("rich_style_description")

    def get_scenario_all_desc(
        self, task: Task | None = None, filtered_tag: str | None = None, simple_background: bool | None = None
    ) -> str:
        if simple_background:
            return f"Background of the scenario:\n{self.background}"
        return (
            f"Background of the scenario:\n{self.background}\n"
            f"The source data you can use:\n{self.get_source_data_desc(task)}\n"
            f"The interface you should follow to write the runnable code:\n{self.interface}\n"
            f"The output of your code should be in the format:\n{self.output_format}\n"
            f"The simulator used to test the rule:\n{self.simulator}\n"
        )

    def get_runtime_environment(self) -> str:
        return "Python 3 with numpy and pandas."
