"""Count guard warnings on official gold SQL or on the predictions of a run."""

import argparse
import json
from pathlib import Path

from .data import db_path, json_lines, load_questions
from .guard import review


def scan(root, run=None, sample_limit=10):
    questions = {question.id: question for question in load_questions(root)}
    if run is None:
        entries = [(question.id, question.gold_sql) for question in questions.values()]
    else:
        entries = [(row["id"], row.get("predicted_sql")) for row in json_lines(run / "predictions.jsonl")]
    scanned = hits = 0
    samples = []
    paths = {}
    for question_id, sql in entries:
        if not sql or not sql.strip():
            continue
        question = questions[question_id]
        if question.db_id not in paths:
            paths[question.db_id] = db_path(root, question.db_id)
        warning = review(sql, paths[question.db_id])
        scanned += 1
        if warning:
            hits += 1
            if len(samples) < sample_limit:
                samples.append({"id": question_id, "db_id": question.db_id, "sql": sql, "warning": warning})
    return {
        "source": "gold" if run is None else str(run),
        "total": len(entries), "scanned": scanned, "missing_sql": len(entries) - scanned,
        "hits": hits, "hit_rate": hits / scanned if scanned else None, "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, help="Run directory to scan instead of gold SQL")
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(scan(args.data_dir, args.runs, args.samples), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

