"""One change to the current best rule per round, with the rule as a whole kept grounded in economics."""

import json

from rdagent.components.coder.factor_coder.factor import FactorExperiment, FactorTask
from rdagent.core.proposal import Hypothesis, Hypothesis2Experiment, HypothesisGen, Trace
from rdagent.log import rdagent_logger as logger
from rdagent.oai.llm_utils import APIBackend
from rdagent.scenarios.qlib.timing.scenario import TimingScenario
from rdagent.utils.agent.tpl import T

REASONING_TAG = "timing_reasoning"  # model calls under this tag use the proposing model
TEXT_FIELDS = ("hypothesis", "reason", "economic_mechanism", "mechanism_justification", "formula")


class TimingHypothesis(Hypothesis):
    def __init__(self, *, formula: str, implementation_notes: str = "", what_was_learned: str = "",
                 knowledge: str = "", **kwargs) -> None:
        super().__init__(concise_reason=kwargs.get("reason", ""), concise_observation=what_was_learned,
                         concise_justification=kwargs.get("mechanism_justification", ""),
                         concise_knowledge=knowledge, **kwargs)
        self.formula = formula
        self.implementation_notes = implementation_notes
        self.what_was_learned = what_was_learned

    def __str__(self) -> str:
        return (f"Hypothesis: {self.hypothesis}\nReason: {self.reason}\nEconomic mechanism: {self.economic_mechanism}\n"
                f"Justification: {self.mechanism_justification}\nFormula: {self.formula}")


def current_best(trace: Trace, scen: TimingScenario) -> dict:
    """The last accepted rule, or the starting rule if nothing has been accepted."""
    _, experiment = trace.get_sota_hypothesis_and_experiment()
    if experiment is None:
        return {"name": "the paper's starting rule", "code": scen.baseline_code, "position": scen.baseline_position,
                "metrics": scen.baseline_metrics}
    result = experiment.result
    return {"name": f"accepted change: {experiment.hypothesis.hypothesis}", "code": result["code"],
            "position": result["position"], "metrics": result["metrics"]}


def history(trace: Trace) -> list[dict]:
    items = []
    for experiment, feedback in trace.hist:
        lines = [str(experiment.hypothesis)]
        if experiment.result:
            result = experiment.result
            lines.append(f"Results: {json.dumps(result['metrics'])}")
            lines.append(f"Against the best rule then: {json.dumps(result['improvement'])}")
        lines.append(f"Verdict: {feedback.reason}")
        items.append({"accepted": bool(feedback.decision), "text": "\n".join(lines)})
    return items


def read_proposal(text: str) -> TimingHypothesis:
    """Check the model's reply and build the hypothesis; raise ValueError with a message the model can act on."""
    try:
        reply = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"It was not valid JSON ({error})") from error
    if not isinstance(reply, dict):
        raise ValueError("It must be one JSON object")
    fields = {}
    for name in TEXT_FIELDS:
        value = reply.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"'{name}' must be a non-empty string")
        fields[name] = value.strip()
    return TimingHypothesis(
        implementation_notes=str(reply.get("implementation_notes", "")),
        what_was_learned=str(reply.get("what_was_learned", "")),
        knowledge=str(reply.get("knowledge", "")),
        **fields,
    )


class TimingHypothesisGen(HypothesisGen):
    def gen(self, trace: Trace, plan=None) -> TimingHypothesis:
        scen: TimingScenario = self.scen
        best = current_best(trace, scen)
        system = T(".prompts:proposal_system").r(
            background=scen.background, source_data=scen.get_source_data_desc(), paper=scen.paper
        )
        error = None
        for _ in range(3):
            user = T(".prompts:proposal_user").r(
                best_name=best["name"], best_metrics=json.dumps(best["metrics"]), best_code=best["code"],
                history=history(trace), error=error,
            )
            with logger.tag(REASONING_TAG):
                reply = APIBackend().build_messages_and_create_chat_completion(
                    user_prompt=user, system_prompt=system, json_mode=True
                )
            try:
                return read_proposal(reply)
            except ValueError as problem:
                error = str(problem)
        raise RuntimeError(f"No usable proposal after three attempts: {error}")


class TimingHypothesis2Experiment(Hypothesis2Experiment):
    """No model call: the task is the stated change, the rules and the current best code."""

    def convert(self, hypothesis: TimingHypothesis, trace: Trace) -> FactorExperiment:
        scen: TimingScenario = trace.scen
        description = T(".prompts:task_description").r(
            hypothesis=hypothesis.hypothesis, economic_mechanism=hypothesis.economic_mechanism,
            mechanism_justification=hypothesis.mechanism_justification,
            implementation_notes=hypothesis.implementation_notes or "none", interface=scen.interface,
            best_code=current_best(trace, scen)["code"],
        )
        task = FactorTask(factor_name="position", factor_description=description,
                          factor_formulation=hypothesis.formula, variables={})
        return FactorExperiment([task], hypothesis=hypothesis)
