"""Single-call baseline using the published, fully rendered BIRD prompt."""

import os
import re
from dataclasses import dataclass, field
from time import perf_counter
from urllib.parse import urlsplit

import openai


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, other):
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens


@dataclass
class Reply:
    choice: object
    usage: Usage
    elapsed_s: float


class ModelError(RuntimeError):
    def __init__(self, message, *, logprobs_unsupported=False, timed_out=False):
        super().__init__(message)
        self.logprobs_unsupported = logprobs_unsupported
        self.timed_out = timed_out


@dataclass
class Model:
    client: object
    name: str
    extra_body: dict = field(default_factory=dict)

    def complete(self, messages, *, temperature=0, **options):
        extra_body = {**self.extra_body, **options.pop("extra_body", {})}
        if extra_body:
            options["extra_body"] = extra_body
        start = perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.name, messages=messages, temperature=temperature, **options
            )
        except openai.OpenAIError as exc:
            # API bodies and URLs can contain credentials supplied by a provider.
            status = getattr(exc, "status_code", None)
            detail = f" (HTTP {status})" if status else ""
            unsupported = (
                options.get("logprobs") and status in {400, 422, 501}
                and "logprob" in str(exc).lower()
            )
            raise ModelError(
                f"{type(exc).__name__}{detail}", logprobs_unsupported=unsupported,
                timed_out=isinstance(exc, openai.APITimeoutError),
            ) from None
        if not response.choices:
            raise ModelError("Model returned no choices")
        usage = getattr(response, "usage", None)
        return Reply(
            response.choices[0],
            Usage(
                getattr(usage, "prompt_tokens", 0) or 0,
                getattr(usage, "completion_tokens", 0) or 0,
            ),
            perf_counter() - start,
        )


@dataclass(frozen=True)
class ModelConfig:
    name: str = "qwen3.6-35b-a3b"
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = "VLLM_API_KEY"
    provider: str = "vllm"
    prompt_per_million: float | None = None
    completion_per_million: float | None = None

    def __post_init__(self):
        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("base_url must be an HTTP(S) endpoint without credentials or query")
        if self.provider not in {"vllm", "deepseek", "openai"}:
            raise ValueError("provider must be vllm, deepseek, or openai")
        for value in (self.prompt_per_million, self.completion_per_million):
            if value is not None and not (0 <= value < float("inf")):
                raise ValueError("Model prices must be finite and nonnegative")

    def connect(self):
        key = os.environ.get(self.api_key_env)
        if not key and not (
            self.provider == "vllm"
            and urlsplit(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError(f"Set the {self.api_key_env} environment variable")
        extra_body = {
            "vllm": {"chat_template_kwargs": {"enable_thinking": False}},
            "deepseek": {"thinking": {"type": "disabled"}},
        }.get(self.provider, {})
        client = openai.OpenAI(api_key=key or "EMPTY", base_url=self.base_url, timeout=120)
        return Model(client, self.name, extra_body)

    def cost(self, usage):
        if self.prompt_per_million is None or self.completion_per_million is None:
            return None
        return (
            usage.prompt_tokens * self.prompt_per_million
            + usage.completion_tokens * self.completion_per_million
        ) / 1_000_000


@dataclass
class Generation:
    sql: str = ""
    usage: Usage = field(default_factory=Usage)
    steps: int = 0
    error: str | None = None
    execution: dict | None = None
    guard_hits: int = 0
    step_limit: bool = False
    trace: list = field(default_factory=list)
    forced_submit: bool = False
    submit_feedback: bool = False
    timed_out: bool = False


def extract_sql(content):
    content = (content or "").strip()
    fenced = re.search(r"```(?:sql|sqlite)?[ \t]*\r?\n(.*?)```", content, re.I | re.S)
    return fenced.group(1).strip() if fenced else content


def generate(model, prompt):
    # Use only the published prompt field (BIRD baseline_inference/README.md).
    try:
        reply = model.complete([{"role": "user", "content": prompt}])
    except ModelError as exc:
        return Generation(steps=1, error=str(exc))
    sql = extract_sql(reply.choice.message.content)
    return Generation(sql, reply.usage, steps=1, error=None if sql else "No SQL returned")
