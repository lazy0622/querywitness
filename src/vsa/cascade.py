"""Route uncertain SQL answers from the small model to the large model."""

import json
import math
from dataclasses import dataclass

from .baseline import Generation, ModelError, Usage


def _confidence(choice):
    text = (choice.message.content or "").strip().lower()
    logprobs = getattr(choice, "logprobs", None)
    tokens = getattr(logprobs, "content", None)
    if tokens:
        generated = tokens[0]
        values = {}
        for item in [generated, *(getattr(generated, "top_logprobs", None) or [])]:
            label = item.token.strip().lower()
            if label in {"yes", "no"} and item.logprob is not None and math.isfinite(item.logprob):
                values[label] = max(values.get(label, -math.inf), item.logprob)
        if values.keys() == {"yes", "no"}:
            offset = max(values.values())
            yes = math.exp(values["yes"] - offset)
            return yes / (yes + math.exp(values["no"] - offset))
        if "yes" in values:
            return math.exp(min(0, values["yes"]))
        if "no" in values:
            return 1 - math.exp(min(0, values["no"]))
    return float(text == "yes")


INSTRUCTION = ("Does this SQLite query answer the question correctly? "
               "Consider the requested columns, filters, grain and returned rows.")


def _state(question, sql, execution):
    return {"question": question, "sql": sql, "execution": execution}


class Judge:
    def __init__(self, model):
        self.model = model
        self.usage = Usage()

    def is_confident(self, question, sql, exec_result) -> float:
        messages = [
            {
                "role": "system",
                "content": f"{INSTRUCTION} Answer yes or no.",
            },
            {
                "role": "user",
                "content": json.dumps(
                    _state(question, sql, exec_result),
                    ensure_ascii=False, default=str,
                ),
            },
        ]
        options = {
            "max_tokens": 1,
            "extra_body": {
                "structured_outputs": {"choice": ["yes", "no"]},
                "chat_template_kwargs": {"enable_thinking": False},
            },
        }
        try:
            reply = self.model.complete(messages, logprobs=True, top_logprobs=2, **options)
        except ModelError as exc:
            if not exc.logprobs_unsupported:
                raise
            reply = self.model.complete(messages, **options)
        self.usage.add(reply.usage)
        return _confidence(reply.choice)


class JevStyleJudge:
    """Adapt the local Jev-Style true/false readout to the routing interface."""

    def __init__(self, model):
        self.model = model
        self.usage = Usage()

    def is_confident(self, question, sql, exec_result) -> float:
        try:
            result = self.model.decide(_state(question, sql, exec_result), INSTRUCTION)
            probability = float(result["probabilities"]["true"])
            prompt_tokens = int(result["input_tokens"])
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise ModelError(f"Jev-Style judgment failed: {exc}") from exc
        if not 0 <= probability <= 1 or prompt_tokens <= 0:
            raise ModelError("Jev-Style returned an invalid probability or token count")
        self.usage.prompt_tokens += prompt_tokens
        return probability


@dataclass
class Route:
    small: Generation
    large: Generation | None
    reason: str
    probability: float | None
    judge_usage: Usage

    @property
    def final(self):
        return self.large if self.large is not None else self.small


def rule_reason(small):
    result = small.execution or {}
    if small.step_limit:
        return "step_limit"
    if small.error or "error" in result or not small.sql or not result:
        return "execution_error"
    if result.get("row_count") == 0:
        return "empty_result"
    if small.guard_hits:
        return "guard_hit"
    return None


def decide(small, judge, question, threshold):
    result = small.execution or {}
    probability = None
    reason = rule_reason(small)
    if reason is None:
        try:
            probability = judge.is_confident(question, small.sql, result)
        except ModelError:
            reason = "judge_error"
        else:
            if probability < threshold:
                reason = "low_confidence"

    return reason or "confident", probability


def run(small, generate_large, judge, question, threshold):
    reason, probability = decide(small, judge, question, threshold)
    large = generate_large() if reason != "confident" else None
    return Route(small, large, reason, probability, judge.usage)

