"""Export selected Run C recordings using the local BIRD SQLite snapshot."""

import argparse
import json
import re
import tempfile
from pathlib import Path

from vsa.data import db_path, json_lines, load_questions
from vsa.demo.core import (
    DOCS, ROOT, THRESHOLD, decision, execute, preview_fields, sample_record, timeline, vote,
)

CASE_LABELS = {
    72: "投票纠正单次错误",
    10: "全票一致且正确",
    51: "低一致转人工复核",
    53: "JOIN 扇出守卫（防重复计数）",
    59: "反例：全票一致仍错误",
    36: "步数上限后的修复",
}
SIZE_LIMIT = 2_000_000
SENSITIVE = re.compile(
    r"""(?:[a-z]:[\\/]+|/(?:home|root|mnt|data|workspace|tmp|Users|srv|opt)/)[^\s"'<>;,)]*"""
    r"""|\b(?:https?|ssh)://[^\s"'<>]+"""
    r"""|\b[\w.+%-]+@[\w.-]+\.[a-z]{2,}\b"""
    r"""|\b(?:sk-[\w-]{8,}|(?:hf_|ghp_|github_pat_)[\w-]{8,}|AKIA[A-Z0-9]{16})\b"""
    r"""|\b(?:Bearer\s+|(?:api[_ -]?key|access[_ -]?token|secret|password|user(?:name)?)\s*[:=]\s*)"""
    r"""(?:"[^"\r\n]+"|'[^'\r\n]+'|[\w.+/@-]{3,})""",
    re.IGNORECASE,
)


def redact(text, limit):
    text = SENSITIVE.sub("[已脱敏]", text)
    return text if len(text) <= limit else text[:limit] + "…"


def public_step(step):
    return step | {
        "arguments": redact(step["arguments"], 480),
        "result": redact(json.dumps(step["result"], ensure_ascii=False), 560),
    }


def scan_bundle(bundle, raw):
    if len(raw) > SIZE_LIMIT or b"SQLite format 3\x00" in raw:
        raise ValueError("The replay bundle must be under 2 MB and contain no database files")

    def scan(value):
        if isinstance(value, str) and SENSITIVE.search(value):
            raise ValueError("The replay bundle contains a path, user identifier, or credential")
        if isinstance(value, dict):
            for key, item in value.items():
                scan(key)
                scan(item)
        if isinstance(value, (list, tuple)):
            for item in value:
                scan(item)

    scan(bundle)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def predictions(runs, name):
    return {row["id"]: row for row in json_lines(runs / name / "predictions.jsonl")}


def verify(bundle, voted, greedy, old):
    if [case["id"] for case in bundle["cases"]] != list(CASE_LABELS):
        raise ValueError("Unexpected cases or case order in the replay bundle")
    for case in bundle["cases"]:
        number = case["id"]
        source = voted[number]
        expected = (source["predicted_sql"], source["vote_group_size"], source["valid_samples"],
                    source["selected_sample"], source["correct"])
        observed = (case["sql"], case["consistency"]["support"], case["consistency"]["valid"],
                    case["selected_sample"], case["correct"])
        samples = case["samples"]
        if observed != expected or len(samples) != len(source["samples"]) or any(
            (sample["sql"], sample["valid"]) != (record["predicted_sql"], record["vote_valid"])
            for sample, record in zip(samples, source["samples"])
        ):
            raise ValueError(f"Case {number} differs from the Run C predictions")
    if not (
        voted[72]["correct"] and not greedy[72]["correct"] and voted[72]["vote_group_size"] == 4
        and voted[10]["correct"] and voted[10]["vote_group_size"] == 5
        and not voted[51]["correct"] and not greedy[51]["correct"] and voted[51]["vote_group_size"] == 2
        and voted[53]["guard_hits"] and voted[53]["rule_reason"] == "guard_hit"
        and voted[59]["vote_group_size"] == 5 and not voted[59]["correct"]
        and old[36]["step_limit"] and not old[36]["correct"] and voted[36]["correct"]
        and not voted[36]["step_limit"]
        and any(call["tool"] == "submit_sql" for call in bundle["cases"][-1]["timeline"])
    ):
        raise ValueError("The selected recordings no longer illustrate the stated cases")


def export_case(question, row, data_dir):
    path = db_path(data_dir, question.db_id)
    samples = [sample_record(sample, i) for i, sample in enumerate(row["samples"], start=1)]
    results = [execute(path, sample["sql"]) if sample["valid"] else None for sample in samples]
    voting = vote(samples, results)
    if voting["consistency"]["support"] / len(samples) != row["consistency"]:
        raise ValueError(f"Recomputed vote differs for question {question.id}")
    for group in voting["groups"]:
        sql = samples[group["samples"][0] - 1]["sql"]
        group.update(preview_fields(execute(path, sql, preview=True)))
    chosen = next((group for group in voting["groups"] if group["winner"]), None)
    if chosen is None and row["predicted_sql"]:
        chosen = execute(path, row["predicted_sql"], preview=True)
    return {
        "id": question.id, "trace_id": f"run-c-{question.id}",
        "label": CASE_LABELS[question.id], "question": question.question,
        "evidence": question.evidence, "db_id": question.db_id, "difficulty": question.difficulty,
        "sql": row["predicted_sql"], "correct": row["correct"], "samples": samples,
        "timeline": [public_step(step) for step in timeline(row["trace"], row["selected_sample"])],
        **{key: row[key] for key in ("guard_hits", "prompt_tokens", "completion_tokens", "elapsed_s")},
        **preview_fields(chosen), **voting,
        **decision(voting["consistency"], row["rule_reason"], row["guard_hits"]),
    }


def metrics(runs):
    report = read_json(runs / "steplimit-pipeline" / "report.json")
    route = next(item for item in report["routing"]["keep_forced_submit"]["curve"]
                 if item["threshold"] == THRESHOLD)
    baseline = read_json(runs / "local-baseline" / "summary.json")
    saved = report["early_stop"]
    return {
        "count": report["metrics"]["c"]["count"], "baseline_ex": baseline["ex_percent"],
        "old_greedy_ex": report["metrics"]["old"]["ex_percent"],
        "greedy_ex": report["metrics"]["b"]["ex_percent"],
        "vote_ex": report["metrics"]["c"]["ex_percent"],
        "auc": round(report["votes"]["five_samples"]["consistency_auc"]["auc"], 4),
        "threshold": THRESHOLD, "review_rate": round(100 * route["escalation_rate"], 2),
        "retained_ex": round(100 * route["kept_ex"], 2),
        "sample_savings": round(100 * saved["sample_fraction_saved"], 2),
        "token_savings": round(100 * saved["total_token_fraction_saved"], 2),
        "matching_winners": saved["matching_winners"],
        "sources": ["docs/results/README.md"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=DOCS / "data" / "cases.json")
    parser.add_argument("--check", action="store_true", help="Compare the existing bundle with the predictions")
    args = parser.parse_args()
    voted, greedy, old = (predictions(args.runs, name) for name in
                          ("steplimit-c", "steplimit-b", "local-agent-v2-guard"))
    if args.check:
        raw = args.output.read_bytes()
        bundle = json.loads(raw)
        verify(bundle, voted, greedy, old)
        scan_bundle(bundle, raw)
        if bundle["metrics"] != metrics(args.runs):
            raise ValueError("The replay metrics differ from the source reports")
        print(f"Verified {len(bundle['cases'])} cases and Run C metrics")
        return
    questions = {question.id: question for question in load_questions(args.data_dir)}
    metadata = read_json(args.runs / "steplimit-c" / "run_meta.json")
    bundle = {
        "dataset": "BIRD Mini-Dev 500", "model": metadata["model"], "recorded_on": "2026-11-28",
        "benchmark_databases": sorted({question.db_id for question in questions.values()}),
        "cases": [export_case(questions[i], voted[i], args.data_dir) for i in CASE_LABELS],
        "metrics": metrics(args.runs),
    }
    verify(bundle, voted, greedy, old)
    raw = (json.dumps(bundle, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n").encode("utf-8")
    scan_bundle(bundle, raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as output:
        temp_path = Path(output.name)
        try:
            output.write(raw)
            output.close()
            temp_path.replace(args.output)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"Exported {len(bundle['cases'])} cases ({len(raw):,} bytes) to {args.output}")


if __name__ == "__main__":
    main()
