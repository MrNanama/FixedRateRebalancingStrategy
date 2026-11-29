"""A hard spending limit for model calls, counted from the usage the provider reports (reasoning tokens included).

Before each call the worst case (all input tokens plus the full output allowance) is added to what has been
spent; if that could pass the limit the call is not made. The total is kept in a file across runs.
"""

import json
import time
from pathlib import Path

import litellm

MAX_OUTPUT_TOKENS = 16000


class BudgetExceeded(BaseException):
    """Not an Exception on purpose: retry loops must not swallow it."""


class SpendGuard:
    def __init__(self, ledger: Path, cap: float, completion=None, embedding=None) -> None:
        self.ledger, self.cap = Path(ledger), cap
        self._completion = completion or litellm.completion
        self._embedding = embedding or litellm.embedding

    def entries(self) -> list[dict]:
        if not self.ledger.exists():
            return []
        return [json.loads(line) for line in self.ledger.read_text().splitlines() if line.strip()]

    def spent(self) -> float:
        return sum(entry["cost"] for entry in self.entries())

    def _record(self, **entry) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as handle:
            handle.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}) + "\n")

    def completion(self, *args, **kwargs):
        model = kwargs["model"]
        price = litellm.model_cost.get(model)
        if not price or not price.get("input_cost_per_token"):
            raise BudgetExceeded(f"No price is known for {model}, so the spending limit cannot be enforced")
        kwargs["stream"] = False  # the usage report comes with a complete response
        # the output allowance, reasoning included; current reasoning models reject the older name "max_tokens"
        limit = kwargs.pop("max_tokens", None) or MAX_OUTPUT_TOKENS
        kwargs["max_completion_tokens"] = limit
        if kwargs.get("reasoning_effort"):
            kwargs["allowed_openai_params"] = ["reasoning_effort"]
        tokens_in = litellm.token_counter(model=model, messages=kwargs["messages"])
        worst = 1.1 * tokens_in * price["input_cost_per_token"] + limit * price["output_cost_per_token"]
        spent = self.spent()
        if spent + worst > self.cap:
            raise BudgetExceeded(f"Spent ${spent:.2f} of ${self.cap:.2f}; the next call could cost up to ${worst:.2f}")
        response = self._completion(*args, **kwargs)
        usage = response.usage
        cost = (usage.prompt_tokens * price["input_cost_per_token"]
                + usage.completion_tokens * price["output_cost_per_token"])  # no discount assumed for cached input
        self._record(model=model, input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens, cost=cost)
        return response

    def embedding(self, *args, **kwargs):
        if self.spent() >= self.cap:
            raise BudgetExceeded(f"The ${self.cap:.2f} limit has been reached")
        response = self._embedding(*args, **kwargs)
        model = kwargs["model"]
        price = (litellm.model_cost.get(model) or {}).get("input_cost_per_token", 1e-6)
        tokens = getattr(response.usage, "prompt_tokens", 0) or 0
        self._record(model=model, input_tokens=tokens, output_tokens=0, cost=tokens * price)
        return response

    def install(self) -> None:
        from rdagent.oai.backend import litellm as backend

        backend.completion = self.completion
        backend.embedding = self.embedding
