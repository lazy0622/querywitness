"""Replay saved predictions through the routing policy and score against stored EX."""

import argparse
import json
import math
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from threading import Event, Thread
from time import perf_counter

from . import baseline, cascade
from .data import json_lines, load_questions
from .evaluate import _percentile, _score, summarize
from .jevstyle import JevStyleProcess

RULES = {"step_limit", "execution_error", "empty_result", "guard_hit"}
THRESHOLDS = (0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0)


def load_run(path):
    rows = list(json_lines(path / "predictions.jsonl"))
    mapped = {row["id"]: row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError(f"Duplicate question IDs in {path}")
    return mapped


def _same_questions(first, second):
    if first.keys() != second.keys() or any(
        (row["db_id"], row["difficulty"]) != (second[i]["db_id"], second[i]["difficulty"])
        for i, row in first.items()
    ):
        raise ValueError("Prediction files cover different questions")


def paired(first, second):
    """Two-sided exact McNemar test on discordant EX pairs."""
    _same_questions(first, second)
    gains = [i for i in sorted(first) if not first[i]["correct"] and second[i]["correct"]]
    losses = [i for i in sorted(first) if first[i]["correct"] and not second[i]["correct"]]
    n = len(gains) + len(losses)
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(len(gains), len(losses)) + 1)) / 2**n)
    return {"gains": len(gains), "losses": len(losses), "p_exact_two_sided": p,
            "gained_ids": gains, "lost_ids": losses}


def _saved_generation(row):
    sql = row["predicted_sql"] or ""
    generation = baseline.Generation(sql=sql, step_limit=row["step_limit"], guard_hits=row["guard_hits"])
    if generation.step_limit or not sql:
        return generation
    for step in reversed(row["trace"]):
        replies = {message.get("tool_call_id"): message for message in step.get("replies", [])}
        for call in (step.get("assistant") or {}).get("tool_calls", []):
            function = call["function"]
            if function["name"] != "submit_sql" or call["id"] not in replies:
                continue
            try:
                args = json.loads(function["arguments"])
            except ValueError:
                continue
            if args != {"sql": sql}:
                continue
            execution = json.loads(replies[call["id"]]["content"])
            generation.execution = {
                key: value for key, value in execution.items()
                if key not in {"remaining_steps", "step_instruction", "cache_notice"}
            }
            generation.error = execution.get("error")
            return generation
    raise ValueError(f"No matching submit_sql observation for question {row['id']}")


def _auc(rows):
    # Mann–Whitney interpretation with half credit for ties. The positive class is correct EX.
    positive = [row["probability"] for row in rows if row["correct"] and row["probability"] is not None]
    negative = [row["probability"] for row in rows if not row["correct"] and row["probability"] is not None]
    pairs = len(positive) * len(negative)
    return {
        "auc": sum((a > b) + 0.5 * (a == b) for a in positive for b in negative) / pairs if pairs else None,
        "correct": len(positive), "incorrect": len(negative),
    }


def _at_threshold(rows, threshold):
    kept = [row for row in rows if row["probability"] is not None and row["probability"] >= threshold]
    escalated = len(rows) - len(kept)
    kept_correct = sum(row["correct"] for row in kept)
    escalated_incorrect = sum(not row["correct"] for row in rows) - (len(kept) - kept_correct)
    return {
        "threshold": threshold, "escalated": escalated, "escalation_rate": escalated / len(rows),
        "kept": len(kept), "kept_correct": kept_correct, "kept_ex": kept_correct / len(kept) if kept else None,
        "escalated_incorrect": escalated_incorrect,
        "escalated_incorrect_rate": escalated_incorrect / escalated if escalated else None,
        "max_large_call_savings": len(kept) / len(rows),
    }


def _at_budget(rows, kept):
    groups = {}
    for row in rows:
        probability = row["probability"]
        if probability is not None:
            groups.setdefault(probability, []).append(row["correct"])
    remaining, expected_correct = kept, 0
    for score in sorted(groups, reverse=True):
        group = groups[score]
        retained = min(remaining, len(group))
        expected_correct += retained * mean(group)
        remaining -= retained
        if remaining == 0:
            return expected_correct / kept
    raise ValueError("Keep budget exceeds the number of scored questions")


def _load_decisions(path, reference):
    decisions = json.loads(path.read_text(encoding="utf-8"))["cascade"]["decisions"]
    mapped = {row["id"]: row for row in decisions}
    if len(mapped) != len(decisions) or mapped.keys() != reference.keys() or any(
        row["correct"] != reference[i]["correct"] for i, row in mapped.items()
    ):
        raise ValueError(f"Historical decisions do not align with greedy predictions: {path}")
    return mapped


def self_consistency_report(voted, greedy, qwen, jevstyle):
    if not voted or not voted.keys() <= greedy.keys():
        raise ValueError("The sampled run must cover a nonempty subset of the greedy run")
    ids = sorted(voted)
    greedy_subset = {i: greedy[i] for i in ids}
    _same_questions(greedy_subset, voted)
    samples = len(voted[ids[0]]["samples"])
    if samples < 2 or any(len(row["samples"]) != samples for row in voted.values()):
        raise ValueError("The run must contain the same number of samples for every question")

    def report_ex(group):
        solo = [sample for i in group for sample in voted[i]["samples"]]
        return {
            "greedy": _score([greedy[i] for i in group]),
            "sample_mean_ex_percent": _score(solo)["ex_percent"],
            "sample_ex_by_index_percent": [
                _score([voted[i]["samples"][j] for i in group])["ex_percent"] for j in range(samples)
            ],
            "vote": _score([voted[i] for i in group]),
        }

    signals = {
        "consistency": [{"correct": voted[i]["correct"], "probability": voted[i]["consistency"]} for i in ids],
        "qwen_logprob": [qwen[i] for i in ids],
        "jevstyle": [jevstyle[i] for i in ids],
        "rules_and_consistency": [
            {"correct": voted[i]["correct"], "probability": None if voted[i]["rule_reason"] else voted[i]["consistency"]}
            for i in ids
        ],
    }
    common = [j for j in range(len(ids)) if all(rows[j]["probability"] is not None for rows in signals.values())]
    routing = {
        name: {
            "auc": _auc(rows),
            "auc_on_common_questions": _auc([rows[j] for j in common]),
            "curve": [_at_threshold(rows, threshold) for threshold in THRESHOLDS],
        } for name, rows in signals.items()
    }
    shared_kept = min(sum(row["probability"] is not None for row in rows) for rows in signals.values())
    budgets = {point["kept"] for signal in routing.values() for point in signal["curve"]}
    matched = [
        {"escalated": len(ids) - kept, "escalation_rate": 1 - kept / len(ids), "kept": kept,
         "expected_kept_ex": {name: _at_budget(rows, kept) for name, rows in signals.items()}}
        for kept in sorted(budgets, reverse=True) if 0 < kept <= shared_kept
    ]
    cost = {}
    for label, vote_key, greedy_key in (
        ("prompt_tokens", "prompt_tokens", "prompt_tokens"),
        ("completion_tokens", "completion_tokens", "completion_tokens"),
        ("parallel_latency_s", "elapsed_s", "elapsed_s"),
        ("serial_latency_s_estimate", "serial_elapsed_s_estimate", "elapsed_s"),
    ):
        reference = mean(greedy[i][greedy_key] for i in ids)
        value = mean(voted[i][vote_key] for i in ids)
        cost[label] = {"greedy": reference, "vote": value, "multiple": value / reference if reference else None}
    ex = report_ex(ids)
    auc = routing["consistency"]["auc"]["auc"]
    beats_sample_mean = ex["vote"]["ex_percent"] > ex["sample_mean_ex_percent"]
    auc_at_least_065 = auc is not None and auc >= 0.65
    return {
        "samples": samples, "ex": ex,
        "by_difficulty": {level: report_ex([i for i in ids if voted[i]["difficulty"] == level])
                          for level in sorted({row["difficulty"] for row in voted.values()})},
        "mcnemar": paired(greedy_subset, voted), "cost_means_per_question": cost,
        "valid_samples": sum(row["valid_samples"] for row in voted.values()),
        "empty_samples": sum(row["empty_samples"] for row in voted.values()),
        "routing": routing, "common_scored_questions": len(common), "matched_escalation": matched,
        "pilot_gate": {"vote_beats_sample_mean": beats_sample_mean, "consistency_auc_at_least_065": auc_at_least_065,
                       "passed": beats_sample_mean or auc_at_least_065},
    }


@contextmanager
def _sample_gpu0(enabled):
    report = {}
    if not enabled or not shutil.which("nvidia-smi"):
        yield report
        return
    stopping = Event()
    samples = []

    def snap():
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"], text=True, timeout=5,
            )
            samples.append(int(output.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    def collect():
        while not stopping.wait(1):
            snap()

    snap()
    sampler = Thread(target=collect)
    sampler.start()
    try:
        yield report
    finally:
        stopping.set()
        sampler.join()
        snap()
        if samples:
            report.update(peak_device_used_mib=max(samples), start_device_used_mib=samples[0],
                          end_device_used_mib=samples[-1], samples=len(samples))


def replay(rows, questions, model, workers, threshold=0.8, *, judge_factory=None):
    if not rows or rows.keys() != questions.keys():
        raise ValueError("Predictions must cover the full question set")
    if any((row["db_id"], row["difficulty"]) != (questions[i].db_id, questions[i].difficulty)
           for i, row in rows.items()):
        raise ValueError("Predictions disagree with question metadata")
    generations = {i: _saved_generation(row) for i, row in rows.items()}

    if judge_factory is None:
        judge_factory = lambda: cascade.Judge(model)

    def route(question_id):
        judge = judge_factory()
        started = perf_counter()
        reason, probability = cascade.decide(
            generations[question_id], judge, questions[question_id].question, threshold,
        )
        return {
            "id": question_id, "correct": rows[question_id]["correct"], "reason": reason,
            "route": "rule" if reason in RULES else "keep" if reason == "confident" else "judge",
            "probability": probability, "judge_usage": asdict(judge.usage),
            "judge_elapsed_s": perf_counter() - started if reason not in RULES else None,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        decisions = list(pool.map(route, sorted(rows)))
    usage = {key: sum(row["judge_usage"][key] for row in decisions) for key in asdict(baseline.Usage())}
    reasons = Counter(row["reason"] for row in decisions)
    timings = sorted(row["judge_elapsed_s"] for row in decisions if row["judge_elapsed_s"] is not None)
    judged = len(timings)
    latency = {
        "mean": mean(timings), "p50": _percentile(timings, 0.5), "p95": _percentile(timings, 0.95),
    } if timings else None
    return {
        "count": len(decisions), "routes": dict(Counter(row["route"] for row in decisions)), "reasons": dict(reasons),
        "default": _at_threshold(decisions, threshold), "judge_auc": _auc(decisions),
        "curve": [_at_threshold(decisions, value) for value in THRESHOLDS],
        "judge_usage": usage, "judged": judged, "judge_latency_s": latency, "workers": workers,
        "judge_prompt_tokens_mean": usage["prompt_tokens"] / judged if judged else None,
        "decisions": decisions,
    }


def historical(runs):
    names = {
        "baseline": "local-baseline",
        "v1 无守卫": "local-agent-noguard",
        "v2 无守卫": "local-agent-v2-noguard",
        "v2 有守卫": "local-agent-v2-guard",
    }
    rows = {name: load_run(runs / folder) for name, folder in names.items()}
    for row_set in rows.values():
        _same_questions(rows["baseline"], row_set)
    comparisons = {
        "v2 无守卫 → v2 有守卫": paired(rows["v2 无守卫"], rows["v2 有守卫"]),
        "baseline → v2 无守卫": paired(rows["baseline"], rows["v2 无守卫"]),
    }
    totals = {}
    for name, run in rows.items():
        totals[name] = summarize(list(run.values()), cascade_enabled=False)
        totals[name]["step_limits"] = sum(row["step_limit"] for row in run.values())
    return {"runs": totals, "mcnemar": comparisons}, rows["v2 有守卫"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--backend", choices=["qwen_logprob", "jevstyle"], default="qwen_logprob")
    parser.add_argument("--jev-python", type=Path)
    parser.add_argument("--jev-model-dir", type=Path)
    parser.add_argument("--jev-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--historical-only", action="store_true")
    parser.add_argument("--self-consistency-run", type=Path, help="Compare saved samples and judges without inference")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.self_consistency_run:
        rows = load_run(args.runs / "local-agent-v2-guard")
        qwen = _load_decisions(args.runs / "cascade_offline_20261127" / "summary.json", rows)
        jevstyle = _load_decisions(args.runs / "cascade_jevstyle_20261127" / "summary.json", rows)
        voted = load_run(args.self_consistency_run)
        meta = json.loads((args.self_consistency_run / "run_meta.json").read_text(encoding="utf-8"))
        if sorted(voted) != meta.get("question_ids"):
            parser.error("Finish the sampled run before comparing it")
        result = {"sampling": meta["sampling"], "subset_seed": meta["subset_seed"]} | self_consistency_report(
            voted, rows, qwen, jevstyle,
        )
    else:
        result, rows = historical(args.runs)
    if not args.self_consistency_run and not args.historical_only:
        questions = {question.id: question for question in load_questions(args.data_dir)}
        if args.backend == "jevstyle" and (args.jev_python is None or args.jev_model_dir is None):
            parser.error("jevstyle requires --jev-python and --jev-model-dir")
        with _sample_gpu0(args.backend == "qwen_logprob" or args.jev_device == "cuda") as gpu:
            if args.backend == "qwen_logprob":
                result["cascade"] = replay(rows, questions, baseline.ModelConfig().connect(), args.workers)
            else:
                with JevStyleProcess(args.jev_python, args.jev_model_dir, args.jev_device) as model:
                    result["cascade"] = replay(rows, questions, None, args.workers, judge_factory=lambda: cascade.JevStyleJudge(model))
        result["cascade"].update(backend=args.backend, gpu0=gpu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".part")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps({key: value for key, value in result.items() if key != "cascade"}
                     | ({"cascade": {k: v for k, v in result["cascade"].items() if k != "decisions"}}
                        if "cascade" in result else {}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
