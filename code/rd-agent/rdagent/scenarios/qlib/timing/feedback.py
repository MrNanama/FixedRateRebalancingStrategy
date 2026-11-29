"""Accept a change if it improves the rule after costs and a reviewer finds the rule still grounded in economics."""

import json

from rdagent.core.experiment import Experiment
from rdagent.core.proposal import Experiment2Feedback, HypothesisFeedback, Trace
from rdagent.log import rdagent_logger as logger
from rdagent.oai.llm_utils import APIBackend
from rdagent.scenarios.qlib.timing.proposal import current_best
from rdagent.scenarios.qlib.timing.scenario import TimingScenario
from rdagent.utils.agent.tpl import T

REVIEW_TAG = "timing_review"  # model calls under this tag use the reviewing model
NOTES = ("economic_idea", "change_type", "concerns", "reasons")


def read_review(text: str) -> dict:
    """The reviewer's reply. Only a literal true counts as yes; an unreadable reply approves nothing."""
    try:
        reply = json.loads(text)
        assert isinstance(reply, dict)
    except (json.JSONDecodeError, AssertionError):
        reply = {"reasons": "The review could not be read"}
    grounded = reply.get("economically_grounded")
    return {"economically_grounded": grounded if isinstance(grounded, bool) else None,
            **{name: str(reply.get(name, "")) for name in NOTES}}


def decide(improvement: dict, review: dict) -> tuple[bool, dict]:
    gates = {
        "improves_after_costs": improvement["improves"],
        "economically_grounded": review["economically_grounded"] is True,
    }
    return all(gates.values()), gates


class TimingFeedback(Experiment2Feedback):
    def review(self, exp: Experiment, best_code: str) -> dict:
        scen: TimingScenario = self.scen
        hypothesis = exp.hypothesis
        system = T(".prompts:critic_system").r(background=scen.background, source_data=scen.get_source_data_desc())
        user = T(".prompts:critic_user").r(
            best_code=best_code, hypothesis=hypothesis.hypothesis, economic_mechanism=hypothesis.economic_mechanism,
            mechanism_justification=hypothesis.mechanism_justification, formula=hypothesis.formula,
            new_code=exp.result["code"],
        )
        with logger.tag(REVIEW_TAG):
            reply = APIBackend().build_messages_and_create_chat_completion(
                user_prompt=user, system_prompt=system, json_mode=True
            )
        return read_review(reply)

    def generate_feedback(self, exp: Experiment, trace: Trace, exception: Exception | None = None) -> HypothesisFeedback:
        best = current_best(trace, self.scen)
        review = self.review(exp, best["code"])  # always asked: its view of the rule matters even if it did not improve
        decision, gates = decide(exp.result["improvement"], review)
        failed = [name for name, passed in gates.items() if not passed]
        reason = (("Accepted: all checks passed." if decision else f"Rejected: failed {', '.join(failed)}.")
                  + f" Reviewer ({review['change_type']}): {review['reasons']}")
        feedback = HypothesisFeedback(reason=reason, decision=decision,
                                      observations=json.dumps(exp.result["metrics"]))
        feedback.gates, feedback.review = gates, review
        return feedback
