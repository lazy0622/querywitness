"""Shared result, routing, and event format for the demo."""

import json
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path
from time import monotonic

from ..agent import TOOL_TIMEOUT
from ..data import query
from ..evaluate import _vote

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
SAMPLE_COUNT = 5
THRESHOLD = 0.80
RULE_REASONS = {
    "step_limit": "选中样本达到步数上限",
    "execution_error": "选中样本执行失败",
    "result_too_large": "选中样本结果过大",
    "timeout": "选中样本执行超时",
    "empty_result": "选中样本的查询结果为空",
    "guard_hit": "选中样本触发 JOIN 扇出守卫",
}


def load_bundle(docs=DOCS):
    return json.loads((docs / "data" / "cases.json").read_text(encoding="utf-8"))


def load_business_bundle(docs=DOCS):
    try:
        raw = (docs / "data" / "business_cases.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        raw = ""
    bundle = json.loads(raw) if raw.strip() else None
    return bundle or {"cases": []}


def find_case(bundle, question, db_id):
    return next((case for case in bundle["cases"]
                 if case["db_id"] == db_id and case["question"] == question.strip()), None)


def execute(path, sql, *, preview=False, limits=None):
    return query(path, sql, deadline=monotonic() + TOOL_TIMEOUT, preview=preview, limits=limits)


def timeline(trace, sample):
    """Match actual tool returns to calls in step order."""
    for step in trace:
        replies = {reply["tool_call_id"]: json.loads(reply["content"])
                   for reply in step.get("replies", []) if reply["role"] == "tool"}
        calls = step.get("assistant", {}).get("tool_calls", [])
        for call in calls:
            result = replies.get(call["id"])
            if result is None:
                continue
            function = call["function"]
            yield {
                "sample": sample, "step": step["step"], "tool": function["name"],
                "arguments": function["arguments"], "result": clip(result),
                "guard_hit": bool(result.get("guard_warning")),
                "forced_submit": step.get("forced_submit", False),
            }
        if step.get("error"):
            yield {"sample": sample, "step": step["step"], "tool": "model_error",
                   "arguments": "", "result": step["error"], "guard_hit": False,
                   "forced_submit": step.get("forced_submit", False)}


def clip(result):
    # Keep returned schema and counts without publishing unrelated raw database records.
    result = {key: value for key, value in result.items() if key not in {"rows", "values"}}
    if isinstance(result.get("columns"), list):
        result["columns"] = [
            {key: value for key, value in column.items() if key not in {"samples", "values"}}
            if isinstance(column, dict) else column
            for column in result["columns"]
        ]
    return result


def sample_record(record, number):
    return {
        "sample": number, "sql": record["predicted_sql"], "valid": record["vote_valid"],
        "step_limit": record["step_limit"], "guard_hits": record["guard_hits"],
        "forced_submit": bool(record.get("forced_submit")),
        "prompt_tokens": record["prompt_tokens"], "completion_tokens": record["completion_tokens"],
        "elapsed_s": record["elapsed_s"],
    }


def vote(samples, results):
    selected, support = _vote(results)
    selected_number = samples[selected]["sample"]
    by_number = {sample["sample"]: sample for sample in samples}
    groups = {}
    members = defaultdict(list)
    for sample, rows in zip(samples, results):
        if rows is not None:
            group = groups.setdefault(frozenset(rows), len(groups) + 1)
            members[group].append(sample["sample"])
        else:
            group = None
        sample.update(group_id=group, support=0, empty=rows is not None and not rows)
    for sample in samples:
        sample["support"] = len(members.get(sample["group_id"], ()))
    return {
        "selected_sample": selected_number,
        "groups": [
            {"id": group, "samples": numbers, "support": len(numbers),
             "winner": selected_number in numbers, "empty": by_number[numbers[0]]["empty"]}
            for group, numbers in members.items()
        ],
        "consistency": {"support": support, "valid": sum(rows is not None for rows in results),
                        "total": len(samples)},
    }


def required_support(total):
    return ceil(THRESHOLD * total)


def decision(consistency, rule_reason, guard_hits, *, stable_reasons=False):
    support, valid, total = (consistency[key] for key in ("support", "valid", "total"))
    required = required_support(total)
    reasons = [RULE_REASONS[rule_reason]] if rule_reason else []
    if support < required:
        if stable_reasons:
            reasons.append(f"胜出组支持票未达到放行所需的 {required} 票")
        else:
            reasons.append(f"{total} 次采样中，胜出组有 {support} 次结果一致")
            if valid < required:
                reasons.append(f"有效样本不足（{valid}/{total}）")
    outcome = "needs_review" if reasons else "answer"
    if not reasons:
        if stable_reasons:
            reasons.append(f"胜出组支持票达到放行所需的 {required} 票")
        else:
            reasons.append(f"{support}/{total} 次采样得出同一执行结果，达到 0.80 阈值")
    if not stable_reasons and guard_hits and rule_reason != "guard_hit":
        reasons.append(f"采样过程中记录了 {guard_hits} 次 JOIN 扇出提醒")
    return {"decision": outcome, "reasons": reasons}


def preview_fields(preview):
    preview = preview or {}
    return {
        "columns": preview.get("columns", []),
        "rows": [
            tuple(str(cell) if isinstance(cell, float) and not isfinite(cell) else cell for cell in row)
            for row in preview.get("rows", [])
        ],
        "row_count": preview.get("row_count"),
    }


def outcome_events(case):
    if "selected_sample" not in case:
        yield "decision", {key: case[key] for key in ("decision", "reasons")}
        yield "done", case
        return
    yield "vote", {key: case[key] for key in ("selected_sample", "groups", "consistency")}
    yield "decision", {key: case[key] for key in ("decision", "reasons")}
    yield "done", {key: value for key, value in case.items()
                   if key not in {"timeline", "samples", "groups", "consistency", "decision", "reasons"}}


def replay_events(case):
    if "metric_context" in case:
        yield "metric_context", case["metric_context"]
    # The run records order within each trace and sample indices, without shared time stamps.
    for step in case.get("timeline", []):
        yield "step", step
    for sample in case.get("samples", []):
        yield "sample_done", sample
    yield from outcome_events(case)
