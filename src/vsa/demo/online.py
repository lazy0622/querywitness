"""Run the final five-sample agent configuration against local SQLite."""

import asyncio
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from threading import Event
from time import perf_counter
from uuid import uuid4

import openai
from anyio import CancelScope

from .. import agent, baseline, cascade
from ..data import QUERY_TIMEOUT, RESULT_TOO_LARGE, Question, ResultTooLarge, db_path
from ..evaluate import DEFAULT_TEMPERATURE, SAMPLING, VLLM_SAMPLING, _vote
from ..glossary import MAX_METRICS, GlossaryError, match_glossary
from ..steplimit_offline import _earliest_lock
from .core import (
    ROOT, SAMPLE_COUNT, decision, execute, outcome_events, preview_fields, required_support, sample_record, timeline, vote,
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


class SampleCancelled(Exception):
    pass


class CancellableModel:
    def __init__(self, model, stop):
        self.model = model
        self.stop = stop

    def complete(self, *args, **kwargs):
        check_cancelled(self.stop)
        reply = self.model.complete(*args, **kwargs)
        check_cancelled(self.stop)
        return reply


def check_cancelled(stop):
    if stop is not None and stop.is_set():
        raise SampleCancelled


def run_sample(model, question, path, seed, number, business=False, *, stop=None):
    check_cancelled(stop)
    if stop is not None:
        model = CancellableModel(model, stop)
    started = perf_counter()
    generation = agent.generate(
        model, question, path, sampling={
            "temperature": DEFAULT_TEMPERATURE, **SAMPLING, "extra_body": VLLM_SAMPLING,
            "seed": seed + number - 1,
        }, agent_options=OPTIONS,
    )
    check_cancelled(stop)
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
    check_cancelled(stop)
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


def context_for(db_id, question):
    try:
        return match_glossary(db_id, question)
    except GlossaryError as exc:
        raise AskError("glossary", f"口径配置异常。{exc}") from None


def prepare_ask(stack, db_id, root, context, *, path_for, configure, connector, config_first=False):
    config = configure() if context is None and config_first else None
    path = path_for(root, db_id)
    model = None
    if context is None or not context.blocked:
        model = stack.enter_context(connector(config if config is not None else configure()))
    return model, path


def ask_events(stack, question, db_id, root, *, path_for=get_path, configure=model_config,
               connector=connect, config_first=False, raw_steps=False):
    context = context_for(db_id, question)
    model, path = prepare_ask(stack, db_id, root, context, path_for=path_for, configure=configure,
                              connector=connector, config_first=config_first)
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


def context_payload(context, *, include_suggestions=False):
    payload = asdict(context)
    if context.over_limit:
        payload["metric_limit"] = MAX_METRICS
    if include_suggestions and context.suggestions:
        payload["suggestions"] = context.suggestions
    return payload


def opening_events(question_text, db_id, trace_id, started, context, *, include_suggestions=False):
    metric_fields = {}
    if context is not None:
        metric_fields["metric_context"] = context_payload(context, include_suggestions=include_suggestions)
        yield "metric_context", metric_fields["metric_context"]
        if context.blocked:
            reasons = []
            if context.over_limit:
                reasons.append(f"一次最多支持 {MAX_METRICS} 个指标，请拆成多个问题")
            elif context.status == "conflict":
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


def sample_events(record, raw_steps=False):
    generation, sample, _, _ = record
    for step in timeline(generation.trace, sample["sample"]):
        if not raw_steps:
            step["arguments"] = step["arguments"][:480]
            step["result"] = json.dumps(step["result"], ensure_ascii=False)[:560]
        yield "step", step
    yield "sample_done", sample


def closing_events(recorded, question_text, db_id, trace_id, started, fields, *, stable_reasons=False):
    recorded.sort(key=lambda item: item[1]["sample"])
    generations, samples, results, timeouts = zip(*recorded)
    voting = vote(samples, results)
    positions = {sample["sample"]: i for i, sample in enumerate(samples)}
    selected = positions[voting["selected_sample"]]
    generation = generations[selected]
    if not voting["consistency"]["valid"]:
        if all(timeouts):
            model_timeout = any(item.timed_out and item.execution is None for item in generations)
            raise AskError("timeout", "查询执行超时。" if model_timeout else "SQLite 查询执行超时。")
        if all(any(step.get("error") for step in gen.trace) for gen in generations):
            raise AskError("unavailable", "在线模式不可用。vLLM 生成请求失败。")
    for group in voting["groups"]:
        group.update(preview_fields(generations[positions[group["samples"][0]]].execution))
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
    # Routing always uses the planned sample count. The vote event reports observed samples.
    routing = voting["consistency"] | {"total": SAMPLE_COUNT}
    final = {
        "trace_id": trace_id, "question": question_text, "db_id": db_id,
        "sql": generation.sql or None, "guard_hits": guard_hits,
        **{key: sum(sample[key] for sample in samples) for key in ("prompt_tokens", "completion_tokens")},
        "elapsed_s": perf_counter() - started,
        **preview_fields(preview), **voting, **fields,
        **decision(routing, reason, guard_hits, stable_reasons=stable_reasons),
    }
    yield from outcome_events(final)


def online_events(model, question_text, db_id, path, context=None, *, raw_steps=False):
    """Synchronous online path used by the MCP tool."""
    trace_id = uuid4().hex
    started = perf_counter()
    yield from opening_events(question_text, db_id, trace_id, started, context)
    if context is not None and context.blocked:
        return
    seed = int(trace_id[:15], 16)
    question = Question(0, db_id, question_text, context.evidence if context else "", "", "")
    recorded = []
    with ThreadPoolExecutor(max_workers=SAMPLE_COUNT) as pool:
        futures = [pool.submit(run_sample, model, question, path, seed, i, context is not None)
                   for i in range(1, SAMPLE_COUNT + 1)]
        for future in as_completed(futures):
            result = future.result()
            recorded.append(result)
            yield from sample_events(result, raw_steps)
    fields = {"metric_context": context_payload(context)} if context else {}
    yield from closing_events(recorded, question_text, db_id, trace_id, started, fields)


def winner_locked(completed, total=SAMPLE_COUNT):
    """Apply the offline lock while preserving Run C's sample-number tie break."""
    numbers = sorted(completed)
    results = [completed[number] for number in numbers]
    selected, support = _vote(results)
    if not support:
        return False
    pending = set(range(1, total + 1)).difference(numbers)
    # An unfinished lower-numbered sample could still become the winning representative.
    if pending and min(pending) < numbers[selected]:
        return False
    return _earliest_lock(results + [None] * len(pending)) <= len(results)


def decision_locked(completed, total=SAMPLE_COUNT):
    if not winner_locked(completed, total):
        return False
    _, support = _vote([completed[number] for number in sorted(completed)])
    remaining = total - len(completed)
    required = required_support(total)
    return support >= required or support + remaining < required


def early_stop_enabled():
    return os.environ.get("VSA_EARLY_STOP", "").lower() in {"1", "true", "yes", "on"}


async def online_async_events(pool, model, question_text, db_id, path, context, audit, *,
                              extra_evidence="", include_suggestions=False):
    trace_id, started = audit.trace_id, audit.started
    for event in opening_events(question_text, db_id, trace_id, started, context,
                                include_suggestions=include_suggestions):
        yield event
    if context is not None and context.blocked:
        return
    evidence = "\n".join(item for item in (context.evidence if context else "", extra_evidence) if item)
    question = Question(0, db_id, question_text, evidence, "", "")
    seed = int(trace_id[:15], 16)
    early_stop = early_stop_enabled()
    recorded = []
    completed = {}
    queue = asyncio.Queue()
    futures = []
    stop = Event()

    def schedule(number):
        future = pool.submit(run_sample, model, question, path, seed, number, context is not None, stop=stop)
        wrapped = asyncio.wrap_future(future)
        wrapped.add_done_callback(queue.put_nowait)
        futures.append((future, wrapped))

    try:
        initial = SAMPLE_COUNT // 2 + 1 if early_stop else SAMPLE_COUNT
        for number in range(1, initial + 1):
            schedule(number)
        while len(recorded) < SAMPLE_COUNT:
            future = await queue.get()
            result = future.result()
            number = result[1]["sample"]
            recorded.append(result)
            completed[number] = result[2]
            audit.samples = len(recorded)
            for event in sample_events(result):
                yield event
            if len(recorded) == len(futures) and early_stop:
                if decision_locked(completed):
                    audit.early_stop_saved = SAMPLE_COUNT - len(recorded)
                    break
                if len(futures) < SAMPLE_COUNT:
                    schedule(len(futures) + 1)
    finally:
        stop.set()
        for future, _ in futures:
            future.cancel()
        # Keep the connection alive until in-progress workers observe cancellation.
        with CancelScope(shield=True):
            await asyncio.gather(*(wrapped for _, wrapped in futures), return_exceptions=True)
    fields = {"metric_context": context_payload(context, include_suggestions=include_suggestions)} if context else {}
    if early_stop:
        fields["early_stop_saved"] = audit.early_stop_saved
    # Early-stop comparisons use reasons determined by the threshold and selected sample.
    for event in closing_events(recorded, question_text, db_id, trace_id, started, fields,
                                stable_reasons=early_stop):
        yield event
