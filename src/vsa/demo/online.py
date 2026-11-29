"""Run the final five-sample agent configuration against local SQLite."""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import openai

from .. import agent, baseline, cascade
from ..data import QUERY_TIMEOUT, RESULT_TOO_LARGE, Question, ResultTooLarge, db_path
from ..evaluate import DEFAULT_TEMPERATURE, SAMPLING, VLLM_SAMPLING
from ..glossary import GlossaryError, match_glossary
from .core import (
    ROOT, SAMPLE_COUNT, decision, execute, outcome_events, preview_fields, sample_record, timeline, vote,
)

RESULT_LIMITS = (10_000, 8 * 1024 * 1024)
FLOAT_DIGITS = 6
OPTIONS = agent.AgentOptions(
    schema_skeleton=True, inspect_columns=True, force_submit="named",
    submit_feedback=True, prefer_answer_fallback=True, query_limits=RESULT_LIMITS, preserve_timeout=True,
)


class AskError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def data_dir():
    return Path(os.environ.get("VSA_DATA_DIR") or ROOT / "data")


def online_databases(root):
    databases = root / "databases"
    if not databases.is_dir():
        return []
    names = []
    for item in sorted(databases.iterdir()):
        try:
            db_path(root, item.name)
        except (ValueError, FileNotFoundError):
            continue
        names.append(item.name)
    return names


def get_path(root, db_id):
    try:
        return db_path(root, db_id)
    except (ValueError, FileNotFoundError):
        raise AskError("database", "数据库不存在或尚未准备。") from None


def model_config():
    url = os.environ.get("VSA_VLLM_BASE_URL")
    if not url:
        raise AskError("unavailable", "在线模式不可用。请设置 VSA_VLLM_BASE_URL。")
    try:
        return baseline.ModelConfig(base_url=url)
    except ValueError:
        raise AskError("unavailable", "在线模式不可用。请检查 vLLM 地址。") from None


@contextmanager
def connect(config):
    try:
        model = config.connect()
    except (ValueError, openai.OpenAIError):
        raise AskError("unavailable", "在线模式不可用。请检查 vLLM 地址和认证配置。") from None
    with model.client:
        model.client = model.client.with_options(timeout=60, max_retries=0)
        try:
            model.client.models.list(timeout=2)
        except openai.OpenAIError:
            raise AskError("unavailable", "在线模式不可用。暂时无法连接 vLLM。") from None
        yield model


def vote_key(rows):
    """Business databases only: ignore float noise, and treat a single all-NULL aggregate row as empty.

    BIRD databases keep the evaluated grouping (plain row sets) unchanged.
    """
    rows = [tuple(round(cell, FLOAT_DIGITS) if isinstance(cell, float) else cell for cell in row) for row in rows]
    if len(rows) == 1 and all(cell is None for cell in rows[0]):
        return frozenset()
    return frozenset(rows)


def run_sample(model, question, path, seed, number, business=False):
    started = perf_counter()
    generation = agent.generate(
        model, question, path, sampling={
            "temperature": DEFAULT_TEMPERATURE, **SAMPLING, "extra_body": VLLM_SAMPLING,
            "seed": seed + number - 1,
        }, agent_options=OPTIONS,
    )
    elapsed = perf_counter() - started
    rows = None
    execution_error = (generation.execution or {}).get("error")
    timed_out = generation.timed_out or execution_error == QUERY_TIMEOUT
    too_large = execution_error == RESULT_TOO_LARGE
    if generation.sql and not generation.step_limit and not generation.error:
        try:
            rows = execute(path, generation.sql, limits=RESULT_LIMITS)
            rows = vote_key(rows) if business else frozenset(rows)
        except TimeoutError:
            timed_out = True
        except ResultTooLarge:
            too_large = True
        except (sqlite3.Error, ValueError):
            pass
    sample = sample_record({
        "predicted_sql": generation.sql or None, "vote_valid": rows is not None,
        "step_limit": generation.step_limit, "forced_submit": generation.forced_submit,
        "guard_hits": generation.guard_hits, "elapsed_s": elapsed, **asdict(generation.usage),
    }, number)
    sample["timed_out"] = timed_out
    if timed_out:
        sample["invalid_reason"] = "执行超时"
    elif too_large:
        sample["invalid_reason"] = RESULT_TOO_LARGE
    return generation, sample, rows, timed_out


def ask_events(stack, question, db_id, root, *, path_for=get_path, configure=model_config,
               connector=connect, config_first=False, raw_steps=False):
    try:
        context = match_glossary(db_id, question)
    except GlossaryError as exc:
        raise AskError("glossary", f"口径配置异常。{exc}") from None
    config = configure() if context is None and config_first else None
    path = path_for(root, db_id)
    model = None
    if context is None or not context.blocked:
        model = stack.enter_context(connector(config if config is not None else configure()))
    return online_events(model, question, db_id, path, context, raw_steps=raw_steps)


def collect_case(events, *, keep_timeline=False):
    case = {}
    for name, payload in events:
        if name == "sample_done":
            case.setdefault("samples", []).append(payload)
        elif name == "step":
            if keep_timeline:
                case.setdefault("timeline", []).append(payload)
        elif name != "metric_context":
            case.update(payload)
    if "samples" in case:
        case["samples"].sort(key=lambda sample: sample["sample"])
    return case


def online_events(model, question_text, db_id, path, context=None, *, raw_steps=False):
    trace_id = uuid4().hex
    started = perf_counter()
    metric_fields = {}
    if context is not None:
        metric_fields["metric_context"] = asdict(context)
        yield "metric_context", metric_fields["metric_context"]
        if context.blocked:
            reasons = []
            if context.status == "conflict":
                terms = "、".join(f"『{term}』" for term in context.conflicts)
                candidates = "和".join(f"「{item['name']}（{item['category']}）」" for item in context.candidates)
                reasons.append(f"{terms}同时对应{candidates}，已暂停查库，请先确认口径。")
            if context.out_of_range:
                asked = "、".join(context.out_of_range)
                reasons.append(f"所问时间“{asked}”超出当前数据范围（{context.coverage['start']} 至 "
                               f"{context.coverage['end']}），数据可能尚未同步，已暂停查库。")
            yield from outcome_events({
                "trace_id": trace_id, "question": question_text, "db_id": db_id, "sql": None,
                "elapsed_s": perf_counter() - started, **preview_fields(None), **metric_fields,
                "decision": "needs_review",
                "reasons": reasons,
                "consistency": {"support": 0, "valid": 0, "total": 0},
            })
            return
    seed = int(trace_id[:15], 16)
    question = Question(0, db_id, question_text, context.evidence if context else "", "", "")
    recorded = []
    with ThreadPoolExecutor(max_workers=SAMPLE_COUNT) as pool:
        futures = [pool.submit(run_sample, model, question, path, seed, i, context is not None)
                   for i in range(1, SAMPLE_COUNT + 1)]
        for future in as_completed(futures):
            generation, sample, rows, timed_out = future.result()
            recorded.append((generation, sample, rows, timed_out))
            for step in timeline(generation.trace, sample["sample"]):
                if not raw_steps:
                    step["arguments"] = step["arguments"][:480]
                    step["result"] = json.dumps(step["result"], ensure_ascii=False)[:560]
                yield "step", step
            yield "sample_done", sample
    recorded.sort(key=lambda item: item[1]["sample"])
    generations, samples, results, timeouts = zip(*recorded)
    voting = vote(samples, results)
    selected = voting["selected_sample"] - 1
    generation = generations[selected]
    if not voting["consistency"]["valid"]:
        if all(timeouts):
            model_timeout = any(item.timed_out and item.execution is None for item in generations)
            raise AskError("timeout", "查询执行超时。" if model_timeout else "SQLite 查询执行超时。")
        if all(any(step.get("error") for step in gen.trace) for gen in generations):
            raise AskError("unavailable", "在线模式不可用。vLLM 生成请求失败。")
    for group in voting["groups"]:
        group.update(preview_fields(generations[group["samples"][0] - 1].execution))
    reason = cascade.rule_reason(generation)
    if results[selected] is None:
        if timeouts[selected]:
            reason = "timeout"
        elif samples[selected].get("invalid_reason") == RESULT_TOO_LARGE:
            reason = "result_too_large"
        elif reason != "step_limit":
            reason = "execution_error"
    elif not results[selected] and reason in (None, "guard_hit"):
        reason = "empty_result"
    guard_hits = sum(sample["guard_hits"] for sample in samples)
    preview = None if reason == "result_too_large" else generation.execution
    final = {
        "trace_id": trace_id, "question": question_text, "db_id": db_id,
        "sql": generation.sql or None, "guard_hits": guard_hits,
        **{key: sum(sample[key] for sample in samples) for key in ("prompt_tokens", "completion_tokens")},
        "elapsed_s": perf_counter() - started,
        **preview_fields(preview), **voting, **metric_fields,
        **decision(voting["consistency"], reason, guard_hits),
    }
    yield from outcome_events(final)
