"""Compare completed step-limit runs and replay votes without model calls."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import monotonic

from .cascade_offline import THRESHOLDS, _at_threshold, _auc, _same_questions, load_run, paired
from .data import db_path, query
from .evaluate import _score, _vote


def _earliest_lock(results):
    """Return the first prefix that guarantees the full vote winner, including ties."""
    groups = {}
    for index, result in enumerate(results):
        if result is not None:
            groups.setdefault(result, []).append(index)
        if not groups:
            continue
        winner = max(groups, key=lambda group: len(groups[group]))
        winning_members = groups[winner]
        remaining = len(results) - index - 1
        if len(winning_members) >= remaining and all(
            len(winning_members) > len(members) + remaining
            or (len(winning_members) == len(members) + remaining and winning_members[0] < members[0])
            for group, members in groups.items() if group != winner
        ):
            return index + 1
    return len(results)


def _metric_rows(rows):
    return _score(rows) | {
        "by_difficulty": {
            level: _score([row for row in rows if row["difficulty"] == level])
            for level in sorted({row["difficulty"] for row in rows})
        },
        "step_limits": sum(row["step_limit"] for row in rows),
        **{
            label: {
                "count": sum(bool(row.get(label)) for row in rows),
                "correct": sum(bool(row.get(label)) and row["correct"] for row in rows),
            }
            for label in ("forced_submit", "submit_feedback")
        },
        **{
            f"mean_{key}": mean(row[key] for row in rows)
            for key in ("steps", "prompt_tokens", "completion_tokens", "elapsed_s")
        },
    }


def _tool_parse_issues(row):
    issues = 0
    for step in row["trace"]:
        assistant = step.get("assistant", {})
        calls = assistant.get("tool_calls", [])
        if not calls and "<tool_call" in (assistant.get("content") or ""):
            issues += 1
        for call in calls:
            try:
                json.loads(call["function"]["arguments"])
            except (TypeError, ValueError):
                issues += 1
        for message in step.get("replies", []):
            if message["role"] != "tool":
                continue
            error = json.loads(message["content"]).get("error", "")
            if error.startswith(("Tool arguments", "inspect_columns expects", "columns must be",
                                 "Each column requires")):
                issues += 1
    return issues


def _replay(voted, greedy, data_dir):
    strategies = {name: [] for name in ("five_samples", "greedy_plus_four", "early_stop")}
    used = []
    full_tokens = {"prompt_tokens": 0, "completion_tokens": 0}
    saved_tokens = dict.fromkeys(full_tokens, 0)
    choice_matches = 0
    for question_id, row in sorted(voted.items()):
        anchor = greedy[question_id]
        path = db_path(data_dir, row["db_id"])

        def result(record, valid):
            return (frozenset(query(path, record["predicted_sql"], deadline=monotonic() + 30))
                    if valid else None)

        samples = row["samples"]
        if len(samples) != 5:
            raise ValueError("The replay requires exactly five Run C samples per question")
        results = [result(sample, sample["vote_valid"]) for sample in samples]
        anchor_result = result(anchor, anchor["predicted_sql"] and not anchor["step_limit"] and not anchor["error"])
        index, group = _vote(results)
        stop = _earliest_lock(results)
        early_index, _ = _vote(results[:stop])
        if (index + 1, group) != (row["selected_sample"], row["vote_group_size"]):
            raise ValueError(f"Replayed five-sample vote differs on question {question_id}")
        if early_index != index:
            raise ValueError(f"Early lock changed the winning sample on question {question_id}")
        choice_matches += 1
        used.append(stop)
        for key in full_tokens:
            full_tokens[key] += sum(sample[key] for sample in samples)
            saved_tokens[key] += sum(sample[key] for sample in samples[stop:])
        for name, records, execution in (
            ("five_samples", samples, results),
            ("greedy_plus_four", [anchor, *samples[:4]], [anchor_result, *results[:4]]),
            ("early_stop", samples[:stop], results[:stop]),
        ):
            selected, size = _vote(execution)
            chosen = records[selected]
            strategies[name].append({
                **{key: row[key] for key in ("id", "db_id", "difficulty")},
                "correct": chosen["correct"], "forced_submit": bool(chosen.get("forced_submit")),
                "consistency": size / len(records), "rule_reason": row["rule_reason"] if name == "five_samples" else None,
                "valid_samples": sum(candidate is not None for candidate in execution),
            })

    return strategies, {
        "matching_winners": choice_matches, "samples_used": sum(used),
        "samples_saved": 5 * len(used) - sum(used), "sample_fraction_saved": 1 - mean(used) / 5,
        "stop_histogram": {step: used.count(step) for step in range(1, 6)},
        "tokens_saved": saved_tokens,
        "token_fraction_saved": {key: saved_tokens[key] / full_tokens[key] for key in full_tokens},
        "total_token_fraction_saved": sum(saved_tokens.values()) / sum(full_tokens.values()),
    }


def report(runs, data_dir):
    old = load_run(runs / "local-agent-v2-guard")
    old_vote = load_run(runs / "local-agent-v2-guard-sc5")
    old_pilot = load_run(runs / "local-agent-v2-guard-sc5-pilot100")
    pilot = load_run(runs / "steplimit-pilot100")
    run_a = load_run(runs / "steplimit-a")
    run_b = load_run(runs / "steplimit-b")
    run_c = load_run(runs / "steplimit-c")
    _same_questions(old_pilot, pilot)
    for run in (old_vote, run_a, run_b, run_c):
        _same_questions(old, run)
    splits = {
        "all": old.keys(),
        "old_step_limit": {i for i, row in old.items() if row["step_limit"]},
        "old_finished": {i for i, row in old.items() if not row["step_limit"]},
        "held_out": old.keys() - pilot.keys(),
    }
    comparisons = {}
    for label, first, second in (
        ("a_vs_old", old, run_a), ("b_vs_old", old, run_b), ("b_vs_a", run_a, run_b),
        ("c_vs_old_vote", old_vote, run_c), ("c_vs_b", run_b, run_c),
    ):
        comparisons[label] = {}
        for split, ids in splits.items():
            before = {i: first[i] for i in ids}
            after = {i: second[i] for i in ids}
            comparisons[label][split] = paired(before, after) | {
                "before": _score(list(before.values())), "after": _score(list(after.values())),
            }

    metrics = {}
    for name, run in (
        ("old", old), ("old_vote", old_vote), ("old_pilot", old_pilot), ("pilot", pilot),
        ("a", run_a), ("b", run_b), ("c", run_c),
    ):
        rows = list(run.values())
        metrics[name] = _metric_rows(rows)
        if "samples" in rows[0]:
            samples = [sample | {"difficulty": row["difficulty"]} for row in rows for sample in row["samples"]]
            metrics[name]["samples"] = _metric_rows(samples) | {
                "valid": sum(sample["vote_valid"] for sample in samples),
                "empty": sum(row["empty_samples"] for row in rows),
                "mean_serial_elapsed_s_per_question": mean(row["serial_elapsed_s_estimate"] for row in rows),
                "tool_parse_issues": sum(_tool_parse_issues(sample) for sample in samples),
                "model_error_events": sum("error" in step for sample in samples for step in sample["trace"]),
            }

    strategies, savings = _replay(run_c, run_b, data_dir)
    votes = {}
    for name, rows in strategies.items():
        votes[name] = _score(rows) | {
            "by_difficulty": {
                level: _score([row for row in rows if row["difficulty"] == level])
                for level in sorted({row["difficulty"] for row in rows})
            },
            "valid_samples": sum(row["valid_samples"] for row in rows),
            "mean_valid_samples": mean(row["valid_samples"] for row in rows),
            "consistency_auc": _auc([row | {"probability": row["consistency"]} for row in rows]),
        }
    routing = {}
    for label, force_escalation in (("keep_forced_submit", False), ("escalate_forced_submit", True)):
        rows = [
            row | {
                "probability": None if row["rule_reason"] or (force_escalation and row["forced_submit"])
                else row["consistency"],
            }
            for row in strategies["five_samples"]
        ]
        routing[label] = {"auc": _auc(rows), "curve": [_at_threshold(rows, t) for t in THRESHOLDS]}
    return {"metrics": metrics, "mcnemar": comparisons, "votes": votes, "early_stop": savings, "routing": routing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(report(args.runs, args.data_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
