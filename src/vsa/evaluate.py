"""Evaluate BIRD Mini-Dev SQLite predictions with strict execution accuracy."""

import argparse
import hashlib
import json
import os
import random
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from time import monotonic, perf_counter

import yaml

from . import agent, baseline, cascade
from .data import db_path, load_prompts, load_questions, query


DEFAULT_TEMPERATURE = 0.7
SAMPLING = {"top_p": 0.8, "presence_penalty": 1.5}
VLLM_SAMPLING = {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}


@dataclass(frozen=True)
class Settings:
    model: baseline.ModelConfig = field(default_factory=baseline.ModelConfig)
    large: baseline.ModelConfig | None = None
    threshold: float = 0.8


def load_settings(path):
    if path is None:
        return Settings()
    with path.open(encoding="utf-8") as source:
        config = yaml.safe_load(source) or {}
    model = baseline.ModelConfig(**config.get("model", {}))
    options = config.get("cascade", {})
    if not options.get("enabled", False):
        return Settings(model)
    if model.provider != "vllm":
        raise ValueError("Cascade requires a vLLM small model for constrained judgment")
    if "large" not in options:
        raise ValueError("Set cascade.large to enable the cascade")
    threshold = float(options.get("threshold", 0.8))
    if not 0 <= threshold <= 1:
        raise ValueError("Cascade threshold must be between 0 and 1")
    return Settings(model, baseline.ModelConfig(**options["large"]), threshold)


def execution_accuracy(path, predicted_sql, gold_sql):
    _, correct, error = _execution_results(path, predicted_sql, gold_sql)
    return correct, error


def _execution_results(path, predicted_sql, gold_sql):
    if not predicted_sql:
        return None, False, "No predicted SQL"
    deadline = monotonic() + 30
    try:
        predicted = query(path, predicted_sql, deadline=deadline)
    except (sqlite3.Error, ValueError, TimeoutError) as exc:
        return None, False, f"Prediction: {exc}"
    try:
        gold = query(path, gold_sql, deadline=deadline)
    except (sqlite3.Error, ValueError, TimeoutError) as exc:
        return predicted, False, f"Gold: {exc}"
    # bird-bench/mini_dev evaluation/evaluation_ex.py, calculate_ex.
    return predicted, set(predicted) == set(gold), None


def _generation_record(generation, path, question, config, *, scored=None, agent_options=None):
    correct, error = scored if scored is not None else execution_accuracy(path, generation.sql, question.gold_sql)
    record = {
        "predicted_sql": generation.sql or None,
        "correct": correct,
        "error": error if error and generation.sql else generation.error or error,
        **asdict(generation.usage),
        "estimated_cost": config.cost(generation.usage),
        "steps": generation.steps,
        "step_limit": generation.step_limit,
        "guard_hit": bool(generation.guard_hits),
        "guard_hits": generation.guard_hits,
        "trace": generation.trace,
    }
    if agent_options and agent_options.force_submit:
        record["forced_submit"] = generation.forced_submit
    if agent_options and agent_options.submit_feedback:
        record["submit_feedback"] = generation.submit_feedback
    return record


def _vote(results):
    groups = {}
    for index, rows in enumerate(results):
        if rows is not None:
            groups.setdefault(frozenset(rows), []).append(index)
    # Groups and their members are in sample order. max keeps the first tied group.
    winner = max(groups.values(), key=len, default=[])
    return (winner[0] if winner else 0), len(winner)


def _evaluate_samples(question, path, config, model, samples, sampling, pool, agent_options):
    def generate(index):
        seed = int(_sha256(_canonical([question.id, index]))[:15], 16)
        started = perf_counter()
        generation = agent.generate(model, question, path, sampling=dict(sampling, seed=seed),
                                    agent_options=agent_options)
        return generation, perf_counter() - started

    started = perf_counter()
    generations = list(pool.map(generate, range(samples)))
    elapsed = perf_counter() - started
    records, results = [], []
    for generation, sample_elapsed in generations:
        rows, correct, error = _execution_results(path, generation.sql, question.gold_sql)
        valid = rows is not None and not generation.step_limit and not generation.error
        row_set = frozenset(rows) if rows is not None else None
        results.append(row_set if valid else None)
        record = _generation_record(generation, path, question, config, scored=(correct, error),
                                    agent_options=agent_options)
        record.update(
            elapsed_s=sample_elapsed, vote_valid=valid,
            execution_summary={"row_count": len(rows), "distinct_row_count": len(row_set)}
            if rows is not None else None,
        )
        records.append(record)
    selected, group_size = _vote(results)
    final = records[selected]
    rule_reason = cascade.rule_reason(generations[selected][0])
    if rule_reason != "step_limit" and results[selected] is None:
        rule_reason = "execution_error"
    return final | {
        "id": question.id, "db_id": question.db_id, "difficulty": question.difficulty,
        "elapsed_s": elapsed, "serial_elapsed_s_estimate": sum(row["elapsed_s"] for row in records),
        "prompt_tokens": sum(row["prompt_tokens"] for row in records),
        "completion_tokens": sum(row["completion_tokens"] for row in records),
        "estimated_cost": _total_cost(records),
        "steps": sum(row["steps"] for row in records),
        "guard_hit": any(row["guard_hit"] for row in records),
        "guard_hits": sum(row["guard_hits"] for row in records),
        "samples": records, "selected_sample": selected + 1,
        "vote_group_size": group_size, "consistency": group_size / samples,
        "valid_samples": sum(rows is not None for rows in results),
        "empty_samples": sum(rows is not None and not rows for rows in results),
        "rule_reason": rule_reason,
    }


def _evaluate_question(question, path, prompt, method, guard_on, settings, model, large, agent_options):
    started = perf_counter()

    def generate(client):
        if method == "baseline":
            return baseline.generate(client, prompt)
        return agent.generate(client, question, path, guard_on, agent_options=agent_options)

    small = generate(model)
    if large is not None:
        if method == "baseline" and small.sql:
            small.execution = agent.preview(path, small.sql, guard_on=False)
        route = cascade.run(
            small, lambda: generate(large), cascade.Judge(model), question.question, settings.threshold
        )
    elapsed = perf_counter() - started
    small_record = _generation_record(small, path, question, settings.model, agent_options=agent_options)
    row = {"id": question.id, "db_id": question.db_id, "difficulty": question.difficulty, "elapsed_s": elapsed}
    if large is None:
        return row | small_record

    large_record = (
        _generation_record(route.large, path, question, settings.large, agent_options=agent_options)
        if route.large else None
    )
    final = large_record if large_record is not None else small_record
    usage = baseline.Usage()
    for source in (small, route.large):
        if source is not None:
            usage.add(source.usage)
    usage.add(route.judge_usage)
    row.update(final)
    row.update(asdict(usage))
    row.update({
        "steps": small_record["steps"] + (large_record["steps"] if large_record else 0),
        "guard_hits": small_record["guard_hits"] + (large_record["guard_hits"] if large_record else 0),
        "route": "escalated" if large_record else "small",
        "route_reason": route.reason,
        "judge_probability": route.probability,
        "judge": {**asdict(route.judge_usage), "estimated_cost": settings.model.cost(route.judge_usage)},
        "small": small_record,
        "large": large_record,
    })
    row["guard_hit"] = bool(row["guard_hits"])
    row["estimated_cost"] = _total_cost(
        [small_record, row["judge"]] + ([large_record] if large_record else [])
    )
    return row


def _total_cost(records):
    costs = [row["estimated_cost"] for row in records]
    return sum(costs) if costs and all(cost is not None for cost in costs) else None


def _score(rows):
    correct = sum(row["correct"] for row in rows)
    count = len(rows)
    return {"count": count, "correct": correct, "ex_percent": 100 * correct / count if count else None}


def _totals(rows):
    score = _score(rows)
    prompt = sum(row["prompt_tokens"] for row in rows)
    completion = sum(row["completion_tokens"] for row in rows)
    cost = _total_cost(rows)
    correct = score["correct"]
    return score | {
        "prompt_tokens": prompt, "completion_tokens": completion, "estimated_cost": cost,
        "tokens_per_correct": (prompt + completion) / correct if correct else None,
        "cost_per_correct": cost / correct if correct and cost is not None else None,
    }


def _percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    index = int(position)
    upper = min(index + 1, len(sorted_values) - 1)
    return sorted_values[index] + (sorted_values[upper] - sorted_values[index]) * (position - index)


def summarize(rows, cascade_enabled):
    scores = _totals(rows)
    by_difficulty = defaultdict(list)
    for row in rows:
        by_difficulty[row["difficulty"]].append(row)
    count = scores["count"]
    elapsed = sorted(row["elapsed_s"] for row in rows)
    summary = scores | {
        "by_difficulty": {level: _score(group) for level, group in sorted(by_difficulty.items())},
        "latency_s": {
            "mean": mean(elapsed) if elapsed else None,
            "p50": _percentile(elapsed, 0.50) if elapsed else None,
            "p95": _percentile(elapsed, 0.95) if elapsed else None,
        },
        "average_prompt_tokens": scores["prompt_tokens"] / count if count else None,
        "average_completion_tokens": scores["completion_tokens"] / count if count else None,
        "guard_hit_questions": sum(row["guard_hit"] for row in rows),
        "guard_hits": sum(row["guard_hits"] for row in rows),
    }
    if cascade_enabled:
        large_rows = [row["large"] for row in rows if row["large"] is not None]
        summary["escalation_count"] = len(large_rows)
        summary["escalation_rate"] = len(large_rows) / count if count else None
        summary["comparison"] = {
            "small_only": _totals([row["small"] for row in rows]),
            "large_only": _totals(large_rows) if count and len(large_rows) == count else None,
            "large_on_escalated_questions": _totals(large_rows),
            "cascade": scores,
        }
    return summary


def _sha256(value):
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")


def _metadata(questions, prompts, method, guard_on, settings):
    sources = sorted(Path(__file__).parent.glob("*.py"))
    code = {file.name: _sha256(file.read_bytes()) for file in sources}
    return {
        "method": method, "guard": "on" if guard_on else "off",
        "model": settings.model.name, "base_url": settings.model.base_url,
        "model_config": asdict(settings.model),
        "cascade": {
            "enabled": settings.large is not None, "threshold": settings.threshold,
            "large_model": asdict(settings.large) if settings.large else None,
        },
        "question_set_sha256": _sha256(_canonical([asdict(question) for question in questions])),
        "baseline_prompts_sha256": (
            _sha256(_canonical({question.id: prompts[question.id] for question in questions}))
            if method == "baseline" else None
        ),
        "question_count": len(questions),
        "code_version": _sha256(_canonical(code)),
    }


@contextmanager
def _run_lock(path):
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Run is already open: {path.parent}") from exc
        yield


def _write_json(path, content):
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


def _resume(stream, requested):
    stream.seek(0)
    done = {}
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            return done
        if not line.endswith(b"\n"):
            stream.seek(start)
            stream.truncate()
            return done
        row = json.loads(line)
        question_id = row["id"]
        if question_id not in requested or question_id in done:
            raise ValueError(f"Unexpected or duplicate prediction ID: {question_id}")
        done[question_id] = row


def _reuse_samples(source, meta, questions):
    saved = json.loads((source / "run_meta.json").read_text(encoding="utf-8"))
    ids = saved.get("question_ids")
    if not ids or ids != sorted(set(ids)) or not set(ids) <= {question.id for question in questions}:
        raise ValueError("Reuse source must contain a subset of the requested questions")
    selected_ids = set(ids)
    selected = [question for question in questions if question.id in selected_ids]
    expected = meta | {
        "question_ids": ids, "question_count": len(ids), "subset_seed": saved.get("subset_seed"),
        "database_sha256": {q.db_id: meta["database_sha256"][q.db_id] for q in selected},
        "question_set_sha256": _sha256(_canonical([asdict(question) for question in selected])),
    }
    if saved != expected:
        raise ValueError("Reuse source metadata differs from the requested run")
    lines = (source / "predictions.jsonl").read_bytes()
    if not lines.endswith(b"\n"):
        raise ValueError("Reuse source has an incomplete prediction line")
    rows = [json.loads(line) for line in lines.splitlines()]
    if sorted(row["id"] for row in rows) != ids or any(len(row["samples"]) != meta["samples"] for row in rows):
        raise ValueError("Reuse source must contain all of its sampled predictions")
    return rows


def evaluate(*, questions, prompts, data_dir, output, method, guard_on, workers,
             settings, model_factory=None, samples=1, temperature=DEFAULT_TEMPERATURE,
             subset_seed=None, reuse_from=None, agent_options=agent.AgentOptions()):
    guard_on = guard_on and method == "agent"
    if samples < 1:
        raise ValueError("--samples must be positive")
    if samples > 1 and (not guard_on or settings.large is not None):
        raise ValueError("Multiple samples require --method agent --guard on with online cascade disabled")
    if samples > 1 and not 0 < temperature <= 2:
        raise ValueError("Sampling temperature must be in (0, 2]")
    if reuse_from is not None and (samples == 1 or reuse_from.resolve() == output.resolve()):
        raise ValueError("--reuse-from requires a different directory and multiple samples")
    meta = _metadata(questions, prompts, method, guard_on, settings)
    enabled_options = {name: value for name, value in asdict(agent_options).items() if value}
    if enabled_options:
        if method != "agent":
            raise ValueError("Agent feature switches require --method agent")
        meta["agent_options"] = enabled_options
    sampling = {"temperature": temperature, **SAMPLING}
    if settings.model.provider == "vllm":
        sampling["extra_body"] = VLLM_SAMPLING
    if samples > 1:
        meta.update(samples=samples, sampling=sampling, workers=workers, subset_seed=subset_seed,
                    question_ids=sorted(question.id for question in questions))
    elif subset_seed is not None:
        meta.update(subset_seed=subset_seed, question_ids=sorted(question.id for question in questions))
    paths = {db_id: db_path(data_dir, db_id) for db_id in {question.db_id for question in questions}}
    if samples > 1:
        meta["database_sha256"] = {db_id: _file_sha256(path) for db_id, path in paths.items()}
    reusable = _reuse_samples(reuse_from, meta, questions) if reuse_from is not None else []
    output.mkdir(parents=True, exist_ok=True)
    meta_path = output / "run_meta.json"
    prediction_path = output / "predictions.jsonl"
    with _run_lock(output / "run.lock"):
        if meta_path.exists():
            if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
                raise ValueError("Existing run metadata differs. Choose a new output directory.")
        elif prediction_path.exists() and prediction_path.stat().st_size:
            raise ValueError("Existing predictions are missing run metadata")
        else:
            _write_json(meta_path, meta)
        with prediction_path.open("a+b") as stream:
            done = _resume(stream, {question.id for question in questions})

            def save(row):
                stream.write(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n")
                stream.flush()
                done[row["id"]] = row

            for row in reusable:
                if row["id"] not in done:
                    save(row)
            pending = [question for question in questions if question.id not in done]
            if pending:
                connect = model_factory if model_factory is not None else lambda config: config.connect()
                model = connect(settings.model)
                large = connect(settings.large) if settings.large is not None else None
                with ThreadPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(
                    max_workers=workers * samples,
                ) as sample_pool:
                    if samples > 1:
                        futures = [pool.submit(_evaluate_samples, question, paths[question.db_id],
                                               settings.model, model, samples, sampling, sample_pool, agent_options)
                                   for question in pending]
                    else:
                        futures = [pool.submit(_evaluate_question, question, paths[question.db_id],
                                               prompts.get(question.id), method, guard_on, settings, model, large,
                                               agent_options)
                                   for question in pending]
                    for future in as_completed(futures):
                        save(future.result())
        summary = summarize([done[q.id] for q in questions], settings.large is not None)
        _write_json(output / "summary.json", summary)
    return summary


def main(argv=None, *, model_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["baseline", "agent"], required=True)
    parser.add_argument("--guard", choices=["on", "off"], default="on")
    parser.add_argument("--schema-skeleton", action="store_true")
    parser.add_argument("--inspect-columns", action="store_true")
    parser.add_argument("--force-submit", nargs="?", choices=["named", "tool-only"], const="named")
    parser.add_argument("--submit-feedback", action="store_true")
    parser.add_argument("--prefer-answer-fallback", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subset-seed", type=int, help="Randomly select --limit questions with this seed")
    parser.add_argument("--ids", nargs="+", help="Question IDs separated by spaces or commas")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature for N > 1")
    parser.add_argument("--reuse-from", type=Path, help="Copy completed samples from a compatible subset run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.workers < 1 or (args.limit is not None and args.limit < 1):
            raise ValueError("--workers and --limit must be positive")
        if args.subset_seed is not None and (args.limit is None or args.ids):
            raise ValueError("--subset-seed requires --limit without --ids")
        questions = load_questions(args.data_dir)
        if args.ids:
            ids = {int(value) for token in args.ids for value in token.split(",")}
            if ids - {question.id for question in questions}:
                raise ValueError("--ids contains an unknown question ID")
            questions = [question for question in questions if question.id in ids]
        if args.subset_seed is not None:
            questions = sorted(random.Random(args.subset_seed).sample(questions, args.limit), key=lambda q: q.id)
        else:
            questions = questions[:args.limit]
        prompts = load_prompts(args.data_dir) if args.method == "baseline" else {}
        summary = evaluate(
            questions=questions, prompts=prompts, data_dir=args.data_dir, output=args.output,
            method=args.method, guard_on=args.guard == "on", workers=args.workers,
            settings=load_settings(args.config), model_factory=model_factory,
            samples=args.samples, temperature=args.temperature, subset_seed=args.subset_seed, reuse_from=args.reuse_from,
            agent_options=agent.AgentOptions(
                args.schema_skeleton, args.inspect_columns, args.force_submit,
                args.submit_feedback, args.prefer_answer_fallback,
            ),
        )
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

