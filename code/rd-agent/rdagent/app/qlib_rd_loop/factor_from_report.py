import ast
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import fire

from rdagent.app.qlib_rd_loop.conf import FACTOR_FROM_REPORT_PROP_SETTING
from rdagent.app.qlib_rd_loop.factor import FactorRDLoop
from rdagent.components.coder.CoSTEER.evaluators import CoSTEERMultiFeedback
from rdagent.components.coder.factor_coder.evaluators import FactorSingleFeedback
from rdagent.components.coder.factor_coder.factor import (
    FactorFBWorkspace,
    FactorTask,
    has_no_values,
)
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.core.proposal import Hypothesis
from rdagent.log import rdagent_logger as logger
from rdagent.oai.llm_utils import APIBackend
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment
from rdagent.scenarios.qlib.factor_experiment_loader.json_loader import (
    FactorExperimentLoaderFromDict,
)
from rdagent.scenarios.qlib.factor_experiment_loader.paper_library import read_library
from rdagent.utils.agent.tpl import T
from rdagent.utils.workflow import LoopMeta


def _build_notes(papers: list[dict]) -> tuple[list[dict], dict, dict]:
    """Number the relevant papers (P01...), their quotations (P01-Q1) and their signals (P01-S1)."""
    notes, quotes, signals = [], {}, {}
    for number, paper in enumerate((p for p in papers if p["relevant"]), start=1):
        doc = f"P{number:02d}"
        file = Path(paper["file"]).name
        doc_quotes = {f"{doc}-Q{i}": q for i, q in enumerate(paper["quotes"], start=1)}
        doc_signals = {}
        for i, (name, factor) in enumerate(paper["factors"].items(), start=1):
            signals[f"{doc}-S{i}"] = {"name": name, "file": file, **factor}
            doc_signals[f"{doc}-S{i}"] = {"name": name, **{k: factor[k] for k in ("description", "formulation")}}
        quotes.update({key: {"quote": q, "file": file} for key, q in doc_quotes.items()})
        notes.append(
            {"id": doc, "file": file, "summary": paper["summary"], "quotations": doc_quotes, "signals": doc_signals}
        )
    return notes, quotes, signals


def _check_answer(answer: dict, notes: list[dict], quotes: dict, signals: dict, max_signals: int) -> list[str]:
    """What is wrong with a synthesis answer (empty if nothing)."""
    problems = []
    if not str(answer.get("hypothesis", "")).strip() or not str(answer.get("reason", "")).strip():
        problems.append("'hypothesis' and 'reason' must be non-empty text")
    chosen = answer.get("signals") or []
    unknown = [s for s in chosen if s not in signals]
    if not chosen or unknown or len(chosen) > max_signals:
        problems.append(f"'signals' must list 1 to {max_signals} of the listed signal ids (unknown: {unknown})")
    if quotes and not answer.get("citations"):
        problems.append(f"'citations' must include at least one of these quotation ids: {list(quotes)}")
    documents = answer.get("documents") or {}
    missing = [n["id"] for n in notes if not str(documents.get(n["id"], "")).strip()]
    if missing:
        problems.append(f"'documents' must cover every document; missing: {missing}")
    return problems


def synthesise_experiment(papers: list[dict]) -> QlibFactorExperiment | None:
    """One hypothesis informed by all the papers, with the signals chosen to test it."""
    notes, quotes, signals = _build_notes(papers)
    if not signals:
        return None
    max_signals = FACTOR_FROM_REPORT_PROP_SETTING.max_factors_per_exp
    system_prompt = T(".prompts:combined_hypothesis.system").r(max_signals=max_signals)
    user_prompt = json.dumps(notes, indent=1)
    api = APIBackend()
    if api.build_messages_and_calculate_token(user_prompt=user_prompt, system_prompt=system_prompt) > api.chat_token_limit:
        raise RuntimeError("The notes on these papers are too long for one request; use fewer papers.")

    request = user_prompt
    for attempt in range(3):
        answer = json.loads(
            api.build_messages_and_create_chat_completion(
                user_prompt=request, system_prompt=system_prompt, json_mode=True
            )
        )
        # an unknown quotation id is simply dropped, as long as a real one remains
        answer["citations"] = [c for c in (answer.get("citations") or []) if c in quotes]
        problems = _check_answer(answer, notes, quotes, signals, max_signals)
        if not problems:
            break
        logger.warning(f"Synthesis answer rejected (attempt {attempt + 1}): {problems}")
        request = f"{user_prompt}\n\nYour previous answer was not usable: {'; '.join(problems)}. Answer again."
    else:
        raise RuntimeError(f"No usable synthesis after 3 attempts: {problems}")

    # the quotations are inserted from the verified list, so they cannot be altered or invented here
    reason = [str(answer["reason"]).strip()]
    if answer.get("citations"):
        reason.append("Supporting quotations:")
        reason += [f'- "{quotes[c]["quote"]}" ({c}, {quotes[c]["file"]})' for c in dict.fromkeys(answer["citations"])]
    reason.append("How each paper informs this:")
    reason += [f"- {n['id']} ({n['file']}): {answer['documents'][n['id']]}" for n in notes]

    factors: dict = {}
    for key in dict.fromkeys(answer["signals"]):
        signal = signals[key]
        name = signal["name"] if signal["name"] not in factors else f"{signal['name']}_{key.split('-')[0]}"
        factors[name] = {
            "description": f"{signal['description']} (source: {signal['file']})",
            "formulation": signal["formulation"],
            "variables": signal["variables"],
        }
    sources = sorted({signals[k]["file"] for k in answer["signals"]})
    exp = FactorExperimentLoaderFromDict().load(factors)
    exp.hypothesis = Hypothesis(
        hypothesis=str(answer["hypothesis"]).strip(),
        reason="\n".join(reason),
        concise_reason=str(answer["reason"]).strip(),
        concise_observation=f"Notes from {len(notes)} research papers",
        concise_justification=f"Signals from {', '.join(sources)}",
        concise_knowledge=str(answer["hypothesis"]).strip(),
    )
    logger.log_object({"notes": notes, "answer": answer}, tag="paper_synthesis")
    return exp


def pinned_experiment(folder: Path, hypothesis: Hypothesis) -> QlibFactorExperiment:
    """An experiment whose factors are the hand-written files in ``folder``, one factor per file."""
    files = sorted(folder.glob("*.py"))
    if not files:
        raise FileNotFoundError(f"No factor files (*.py) in {folder}")
    tasks, workspaces = [], []
    for file in files:
        code = file.read_text()
        about = ast.get_docstring(ast.parse(code)) or "Hand-written factor."
        fingerprint = hashlib.sha256(code.encode()).hexdigest()[:12]  # a changed file must not reuse old results
        task = FactorTask(
            factor_name=file.stem,
            factor_description=f"{about}\n(supplied code {file.name}, version {fingerprint})",
            factor_formulation="Defined by the supplied code.",
            variables={},
        )
        workspace = FactorFBWorkspace(target_task=task)
        workspace.inject_files(**{"factor.py": code})
        tasks.append(task)
        workspaces.append(workspace)
    exp = QlibFactorExperiment(sub_tasks=tasks, hypothesis=hypothesis)
    exp.sub_workspace_list = workspaces
    exp.pinned = True
    logger.info(f"Using supplied factor code from {folder}: {[f.name for f in files]}")
    return exp


def accept_pinned(exp: QlibFactorExperiment) -> None:
    """Run the same checks generated factors get. A supplied factor that fails stops the run."""
    feedback = []
    for task, workspace in zip(exp.sub_tasks, exp.sub_workspace_list):
        message, values = workspace.execute("Debug")
        problem = None
        if values is None:
            problem = f"it does not run: {message}"
        elif has_no_values(values):
            problem = "its output contains no values"
        else:
            problem = workspace.look_ahead_problem()
        if problem:
            raise RuntimeError(f"Supplied factor {task.factor_name} was rejected: {problem}")
        feedback.append(
            FactorSingleFeedback(
                execution_feedback=message,
                value_generated_flag=True,
                code_feedback="Supplied code, used as is.",
                value_feedback="Runs, has values and uses only past data.",
                final_decision=True,
                final_feedback="Accepted.",
                final_decision_based_on_gt=False,
            )
        )
    exp.prop_dev_feedback = CoSTEERMultiFeedback(feedback)


class FactorReportLoop(FactorRDLoop, metaclass=LoopMeta):
    """One loop informed by every paper in the folder: read them all, form one hypothesis, then code and test it."""

    def __init__(self, report_folder: str = None, pinned_factors: str = None):
        super().__init__(PROP_SETTING=FACTOR_FROM_REPORT_PROP_SETTING)
        self.pinned_factors = pinned_factors or FACTOR_FROM_REPORT_PROP_SETTING.pinned_factors_folder
        report_folder = report_folder or FACTOR_FROM_REPORT_PROP_SETTING.report_folder
        if report_folder is None:
            with open(FACTOR_FROM_REPORT_PROP_SETTING.report_result_json_file_path, "r") as f:
                self.judge_pdf_data_items = [Path(i) for i in json.load(f)]
        else:
            folder = Path(report_folder).expanduser()
            self.judge_pdf_data_items = sorted(folder.rglob("*.pdf"))
            if not self.judge_pdf_data_items:
                raise FileNotFoundError(f"No PDF files found under {folder}")
            logger.info(f"Found {len(self.judge_pdf_data_items)} reports under {folder}")

        self.loop_n = 1

    async def direct_exp_gen(self, prev_out: dict[str, Any]):
        while True:
            if self.get_unfinished_loop_cnt(self.loop_idx) < RD_AGENT_SETTINGS.get_max_parallel():
                with logger.tag("papers"):
                    papers = read_library(
                        self.judge_pdf_data_items, Path(FACTOR_FROM_REPORT_PROP_SETTING.paper_cache_folder)
                    )
                    logger.log_object(papers, tag="paper_readings")
                exp = synthesise_experiment(papers)
                if exp is None:
                    logger.warning("No paper gave a signal that can be computed with the available data.")
                    raise self.LoopTerminationError("Nothing to test")
                if self.pinned_factors:
                    exp = pinned_experiment(Path(self.pinned_factors).expanduser(), exp.hypothesis)
                exp.based_experiments = [QlibFactorExperiment(sub_tasks=[], hypothesis=exp.hypothesis)] + [
                    t[0] for t in self.trace.hist if t[1]
                ]
                exp.base_features = self.plan["features"]
                exp.based_experiments[-1].base_features = self.plan["features"]
                logger.log_object(exp.hypothesis, tag="hypothesis generation")
                logger.log_object(exp.sub_tasks, tag="experiment generation")
                return exp
            await asyncio.sleep(1)

    def coding(self, prev_out: dict[str, Any]):
        exp = prev_out["direct_exp_gen"]
        if getattr(exp, "pinned", False):
            accept_pinned(exp)  # the code is supplied: check it, never rewrite it
        else:
            exp = self.coder.develop(exp)
        logger.log_object(exp.sub_workspace_list, tag="coder result")
        return exp


def main(report_folder=None, path=None, all_duration=None, checkout=True, pinned_factors=None):
    """
    Test one hypothesis drawn from a folder of research papers.

    Args:
        report_folder (str, optional): The folder with the PDF files (searched with its subfolders). All of them
            inform the hypothesis. Defaults to QLIB_FACTOR_REPORT_FOLDER.
        pinned_factors (str, optional): Folder of hand-written factor files to test instead of generated code.
        path (str, optional): The path for loading a session. If provided, the session will be loaded.
        step_n (int, optional): Step number to continue running a session.
    """
    if path is not None:
        model_loop = FactorReportLoop.load(path, checkout=checkout)
    else:
        model_loop = FactorReportLoop(report_folder=report_folder, pinned_factors=pinned_factors)

    asyncio.run(model_loop.run(all_duration=all_duration))


if __name__ == "__main__":
    fire.Fire(main)
