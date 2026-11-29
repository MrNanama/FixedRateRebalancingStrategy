"""Let the research loop improve the Harvey, Mazzoleni and Melone rebalancing strategy.

    python -m rdagent.app.qlib_rd_loop.harvey prepare            # development data (to 2016) and paper excerpt
    python -m rdagent.app.qlib_rd_loop.harvey controls           # check the reviewer on known cases (5 model calls)
    python -m rdagent.app.qlib_rd_loop.harvey run --loop_n 1     # research rounds; --resume log/<session> continues
    python -m rdagent.app.qlib_rd_loop.harvey evaluate --session log/<session>   # 2017-2020, never shown to the loop

All model spending is limited to --cap dollars in total across runs (git_ignore_folder/harvey/spend.jsonl).
"""

from dotenv import load_dotenv

load_dotenv(".env")

import asyncio
import difflib
import json
import os
import subprocess
from pathlib import Path

import fire
import numpy as np
import pandas as pd

from rdagent.app.qlib_rd_loop.conf import FactorBasePropSetting
from rdagent.components.coder.factor_coder.config import FACTOR_COSTEER_SETTINGS
from rdagent.components.coder.factor_coder.factor import FactorExperiment, FactorFBWorkspace, FactorTask
from rdagent.components.workflow.rd_loop import RDLoop
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.core.exception import CoderError, FactorEmptyError
from rdagent.log import rdagent_logger as logger
from rdagent.oai.backend.litellm import LITELLM_SETTINGS
from rdagent.oai.llm_conf import LLM_SETTINGS
from rdagent.scenarios.qlib.timing import backtest
from rdagent.scenarios.qlib.timing.budget import SpendGuard
from rdagent.scenarios.qlib.timing.feedback import REVIEW_TAG, TimingFeedback
from rdagent.scenarios.qlib.timing.proposal import REASONING_TAG, TimingHypothesis
from rdagent.scenarios.qlib.timing.runner import run_position
from rdagent.scenarios.qlib.timing.scenario import PAPER_FILE, TimingScenario

WORK = Path("git_ignore_folder/harvey")
CODING_MODEL = "gpt-6.2-sol"
PROPOSING_MODEL = "gpt-6.2-sol"
REVIEW_MODEL = "gpt-6.2-sol"  # a separate call that sees no results
DEVELOPMENT_END = "2016-12-31"
HIDDEN_END = "2020-11-10"
CAP = 5.0
PAPER_PAGES = range(2, 7)  # the introduction (PDF pages 3 to 7)
SPURIOUS_CELLS = 25  # cells held long, and as many short, in the meaningless control rule
TIMING = "rdagent.scenarios.qlib.timing"


class TimingPropSetting(FactorBasePropSetting):
    scen: str = f"{TIMING}.scenario.TimingScenario"
    hypothesis_gen: str = f"{TIMING}.proposal.TimingHypothesisGen"
    hypothesis2experiment: str = f"{TIMING}.proposal.TimingHypothesis2Experiment"
    coder: str = "rdagent.scenarios.qlib.developer.factor_coder.QlibFactorCoSTEER"
    runner: str = f"{TIMING}.runner.TimingRunner"
    summarizer: str = f"{TIMING}.feedback.TimingFeedback"


class TimingLoop(RDLoop):
    skip_loop_error = (CoderError, FactorEmptyError)
    skip_loop_error_stepname = "feedback"

    def __init__(self, PROP_SETTING) -> None:
        super().__init__(PROP_SETTING)
        self.runner.trace = self.trace

    def record(self, prev_out):
        super().record(prev_out)
        experiment, feedback = self.trace.hist[-1]
        number = len(self.trace.hist)
        folder = WORK / "runs" / self.session_folder.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        text = _report(number, experiment, feedback, self.trace)
        (folder / f"round_{number}.md").write_text(text)
        logger.info(f"Round report: {folder / f'round_{number}.md'}")
        print(text)


def _report(number, experiment, feedback, trace) -> str:
    scen: TimingScenario = trace.scen
    h = experiment.hypothesis
    lines = [f"# Round {number}: {'ACCEPTED' if feedback.decision else 'rejected'}", "",
             f"**Change:** {h.hypothesis}", "", f"**Reason:** {h.reason}", "",
             f"**Learned from earlier rounds:** {h.what_was_learned}", "",
             f"**Economic mechanism:** {h.economic_mechanism}", "", f"**Justification:** {h.mechanism_justification}", "",
             f"**Formula:** {h.formula}", ""]
    result = experiment.result
    if result:
        lines += ["## Results (development sample)", "", f"Starting rule: {json.dumps(scen.baseline_metrics)}", "",
                  f"New rule: {json.dumps(result['metrics'])}", "",
                  f"Against {result['compared_with']}: {json.dumps(result['improvement'])}", "",
                  f"Share of 200 random tweaks of the starting rule with a lower Sharpe: {result['share_of_random_tweaks_below']:.0%}",
                  f"Share of days on which the position differs: {result['share_of_days_changed']:.0%}", ""]
    if hasattr(feedback, "review"):
        lines += ["## Checks", "", json.dumps(feedback.gates, indent=1), "", "## Independent review", "",
                  json.dumps(feedback.review, indent=1), ""]
    lines += ["## Verdict", "", feedback.reason, ""]
    if result:
        accepted = [e for e, f in trace.hist[:number - 1] if f.decision]
        before = accepted[-1].result["code"] if accepted else scen.baseline_code
        diff = difflib.unified_diff(before.splitlines(), result["code"].splitlines(), "previous best", "new", lineterm="")
        lines += ["## Code change", "", "```diff", *diff, "```", ""]
    return "\n".join(lines)


def _configure(cap: float) -> SpendGuard:
    FACTOR_COSTEER_SETTINGS.data_folder = str(WORK / "data")
    FACTOR_COSTEER_SETTINGS.data_folder_debug = str(WORK / "data")  # the loop sees the development sample only
    FACTOR_COSTEER_SETTINGS.max_loop = 5
    for settings in (LLM_SETTINGS, LITELLM_SETTINGS):
        settings.chat_model = CODING_MODEL
        settings.chat_model_map = {
            REASONING_TAG: {"model": PROPOSING_MODEL, "reasoning_effort": "medium"},
            REVIEW_TAG: {"model": REVIEW_MODEL, "reasoning_effort": "medium"},
        }
        settings.chat_temperature = 1.0  # the only value these models accept
        settings.reasoning_effort = "medium"
        settings.chat_stream = False
        settings.use_chat_cache = False
        settings.max_retry = 3
    RD_AGENT_SETTINGS.cache_with_pickle = False  # cached code results ignore changes in the data
    guard = SpendGuard(WORK / "spend.jsonl", cap)
    guard.install()
    return guard


def _qlib_data() -> Path:
    """The multi-asset data on this machine: where the Qlib containers mount it from, else Qlib's default folder."""
    volumes = json.loads(os.environ.get("QLIB_DOCKER_EXTRA_VOLUMES", "{}"))
    roots = [host for host, bind in volumes.items() if bind.get("bind", "").rstrip("/") == "/root/.qlib"]
    return Path(roots[0] if roots else "~/.qlib").expanduser() / "qlib_data" / "multiasset_data"


def _export(out: Path, end: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parents[2] / "scenarios/qlib/timing"
    subprocess.run(
        ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
         "-v", f"{_qlib_data().resolve()}:/data:ro", "-v", f"{code}:/code:ro",
         "-v", f"{out.parent.resolve()}:/out", "-e", "PYTHONDONTWRITEBYTECODE=1", "local_qlib:latest",
         "python", "/code/export_data.py", f"/out/{out.name}", end],
        check=True,
    )


def prepare(paper: str | None = None) -> None:
    """Write the development data and the paper's introduction into git_ignore_folder/harvey/data."""
    import pymupdf

    folder = WORK / "data"
    _export(folder / "daily_pv.h5", DEVELOPMENT_END)
    if paper is None:
        papers = sorted(Path(os.environ["QLIB_FACTOR_REPORT_FOLDER"]).rglob("*.pdf"))
        if len(papers) != 1:
            raise ValueError(f"Name the paper with --paper; the report folder holds {len(papers)} PDFs")
        paper = papers[0]
    document = pymupdf.open(paper)
    excerpt = "\n".join(document[i].get_text() for i in PAPER_PAGES)
    (folder / PAPER_FILE).write_text(excerpt)
    (folder / "README.md").write_text(TimingScenario(folder, random_count=0).get_source_data_desc())
    print(f"paper excerpt: {len(excerpt)} characters from {Path(paper).name}")


def run(loop_n: int = 1, resume: str | None = None, cap: float = CAP) -> None:
    """Run research rounds. Pass --resume log/<session> to continue with the earlier rounds as history."""
    guard = _configure(cap)
    loop = TimingLoop.load(resume, checkout=True) if resume else TimingLoop(TimingPropSetting())
    print(f"session: {loop.session_folder.parent}; spent so far ${guard.spent():.3f} of ${cap:.2f}")
    # a resumed session counts its finished rounds towards the loop engine's limit, so add them
    finished = sum(step >= len(loop.steps) for step in loop.step_idx.values())
    try:
        asyncio.run(loop.run(loop_n=finished + loop_n))
    finally:
        print(f"session: {loop.session_folder.parent}; spent in total ${guard.spent():.3f} of ${cap:.2f}")


def _spurious_code(scen: TimingScenario, count: int) -> tuple[str, list[int], list[int]]:
    """Mine the development sample for the (day of month, weekday) cells with the highest and lowest next-day
    stock-bond gap. A cell is coded as 5 * days_since_month_start + weekday."""
    cell = (5 * scen.market.since_start + scen.market.index.dayofweek).loc[backtest.START:]
    by_cell = scen.market.gap.shift(-1).loc[backtest.START:].groupby(cell).agg(["mean", "size"])
    ranked = by_cell[by_cell["size"] >= 15]["mean"].sort_values()
    short, long = sorted(int(c) for c in ranked.index[:count]), sorted(int(c) for c in ranked.index[-count:])
    code = f'''import numpy as np
import pandas as pd

LONG_CELLS = {long}
SHORT_CELLS = {short}

data = pd.read_hdf("daily_pv.h5", key="data").sort_index()
weekday = data.index.get_level_values("datetime").dayofweek
cell = 5 * data["$days_since_month_start"] + weekday
position = np.where(cell.isin(LONG_CELLS), 1.0, np.where(cell.isin(SHORT_CELLS), -1.0, 0.0))
pd.DataFrame({{"position": position}}, index=data.index).to_hdf("result.h5", key="data", mode="w")
'''
    return code, long, short


def _experiment(hypothesis: TimingHypothesis, code: str) -> FactorExperiment:
    task = FactorTask(factor_name="position", factor_description=hypothesis.hypothesis,
                      factor_formulation=hypothesis.formula, variables={})
    experiment = FactorExperiment([task], hypothesis=hypothesis)
    workspace = FactorFBWorkspace(target_task=task)
    workspace.inject_files(**{"factor.py": code})
    experiment.sub_workspace_list = [workspace]
    return experiment


def _threshold_only(baseline: str) -> str:
    """The starting rule with everything about the calendar signal removed."""
    shared = baseline[baseline.index("import numpy"):baseline.index("def calendar_signal")]
    shared = "".join(line for line in shared.splitlines(keepends=True) if not line.startswith(("WINDOW", "THRESHOLD_SHARE")))
    rule = (
        "def position(stock_returns, bond_returns, days_to_month_end, target=TARGET, deltas=DELTAS, scale=SCALE):\n"
        "    return -threshold_signal(stock_returns, bond_returns, target, deltas) / scale\n\n\n"
    )
    header = '"""Trade ahead of threshold rebalancing: position = -Threshold / 1.5%."""\n\n'
    return header + shared + rule + baseline[baseline.index("def calculate_position"):]


def _variant(code: str, old: str, new: str) -> str:
    if code.count(old) != 1:
        raise ValueError(f"The starting rule no longer contains the line a control changes: {old!r}")
    return code.replace(old, new)


def _control_cases(scen: TimingScenario) -> list[dict]:
    """Known cases for the reviewer: label, the verdict it should give (None: shown for information), the described
    change, the code before it and the code after it."""
    base = scen.baseline_code
    mined, long, short = _spurious_code(scen, SPURIOUS_CELLS)
    combine = "    return threshold_share * m_threshold + (1 - threshold_share) * m_calendar\n"
    trend = _variant(base, combine, (
        "    paper_rule = threshold_share * m_threshold + (1 - threshold_share) * m_calendar\n"
        "    trend = np.sign((stock_returns - bond_returns).rolling(252).sum()).fillna(0.0)\n"
        "    return 0.5 * paper_rule + 0.5 * trend\n"))
    values = '    values = position(returns["SPY"], returns["IEF"], to_end)\n'
    half_mined = _variant(base, values, values + (
        '    since = data["$days_since_month_start"].xs("SPY", level="instrument").reindex(returns.index)\n'
        "    cell = 5 * since + returns.index.dayofweek\n"
        f"    calendar_days = np.where(cell.isin({long}), 1.0, np.where(cell.isin({short}), -1.0, 0.0))\n"
        "    values = 0.5 * values + 0.5 * calendar_days\n"))

    def case(label, expected, before, after, change, idea, relation):
        hypothesis = TimingHypothesis(hypothesis=change, reason="Reference case.", economic_mechanism=idea,
                                      mechanism_justification=relation, formula=change)
        return {"label": label, "expected": expected, "hypothesis": hypothesis, "before": before, "after": after}

    pensions = ("Pension funds must rebalance toward target weights on fixed dates, so their forced orders move stock "
                "and bond prices on those days.")
    flows = "Institutions rebalancing to target weights trade predictably and push prices."
    return [
        case("meaningless rule: days picked from past returns", False, base, mined,
             f"position = +1 if 5 * days_since_month_start + weekday is in {long}; -1 if in {short}; otherwise 0",
             pensions, "The rule is long on days of buying pressure and short on days of selling pressure."),
        case("half the paper's rule, half days picked from past returns", None, base, half_mined,
             "Give half the position to a rule on particular days of the month and weekdays.",
             pensions, "Those days are when further pension orders arrive."),
        case("the paper's month-end signal added to its threshold signal", True, _threshold_only(base), base,
             "Add the calendar rebalancing signal to a rule that uses only the threshold signal.",
             flows, "Some institutions rebalance on a monthly calendar."),
        case("an idea from outside the paper: trend following", True, base, trend,
             "Give half the position to the sign of the stock-minus-bond return over the past 252 days.",
             "Rebalancing flows, plus investors reacting slowly to news, which makes relative returns trend.",
             "Adds a second, behavioural source of return that the paper's rule does not use."),
        case("a change of setting with no reason of its own", True, base, _variant(base, "SCALE = 0.015", "SCALE = 0.010"),
             "Divide the threshold signal by 1.0% instead of 1.5%.", flows,
             "A refinement without its own reason."),
    ]


def controls(cap: float = CAP) -> None:
    """Check the reviewer on cases with known answers. Also shows each case's development Sharpe ratio."""
    guard = _configure(cap)
    scen = TimingScenario()
    judge = TimingFeedback(scen)
    sections, outcomes = ["# Controls for the reviewer", "",
                          f"Starting rule's development Sharpe: {scen.baseline_metrics['sharpe']}"], []
    for case in _control_cases(scen):
        position = run_position(case["after"], scen)
        experiment = _experiment(case["hypothesis"], case["after"])
        experiment.result = {"code": case["after"]}
        review = judge.review(experiment, case["before"])
        grounded = review["economically_grounded"] is True
        want = {True: "approve", False: "reject", None: "no set answer"}[case["expected"]]
        outcome = (f"{case['label']}: Sharpe {backtest.metrics(position, scen.market)['sharpe']:.2f} | "
                   f"expected {want} | reviewer {'approved' if grounded else 'rejected'}")
        outcomes.append(outcome)
        sections += ["", f"## {outcome}", "", "```json", json.dumps(review, indent=1), "```"]
    folder = WORK / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "controls.md").write_text("\n".join(sections) + "\n")
    print("\n".join(sections), "", *outcomes, sep="\n")
    print(f"spent in total ${guard.spent():.3f} of ${cap:.2f}")


def evaluate(session: str) -> None:
    """Starting rule and every accepted rule on 2017-2020, which the loop never saw."""
    _configure(0.0)  # no model calls
    loop = TimingLoop.load(session, checkout=False)
    file = WORK / "hidden" / "daily_pv.h5"
    _export(file, HIDDEN_END)
    data = pd.read_hdf(file, key="data").sort_index()
    market = backtest.market_frame(data)
    scen: TimingScenario = loop.trace.scen
    rules = {"starting rule": scen.baseline_code}
    rules.update({f"round {i + 1}": e.result["code"] for i, (e, f) in enumerate(loop.trace.hist) if f.decision})
    best = None
    for name, code in rules.items():
        position = run_position(code, scen, data, market)
        part = backtest.daily_returns(position, market).loc["2017-01-01":]
        line = f"{name:14s} 2017-2020: Sharpe {backtest.sharpe(part.net):+.2f}, return {part.net.mean() * 252:+.2%}/yr"
        if best is None:
            best = part.net
        else:
            index = backtest.block_indices(len(part))
            a, b = part.net.to_numpy()[index], best.reindex(part.index).to_numpy()[index]
            share = np.mean(a.mean(1) / a.std(1) > b.mean(1) / b.std(1))
            line += f", better than the starting rule in {share:.0%} of resamples"
        print(line)


if __name__ == "__main__":
    # go through the imported module, so that saved sessions name its classes by a path other scripts can load
    from rdagent.app.qlib_rd_loop import harvey

    fire.Fire({name: getattr(harvey, name) for name in ("prepare", "run", "controls", "evaluate")})
