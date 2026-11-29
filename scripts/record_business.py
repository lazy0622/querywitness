"""Record QueryWitness online events for the synthetic business questions."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from export_demo import public_step, scan_bundle
from vsa.demo.core import DOCS, ROOT, SAMPLE_COUNT
from vsa.glossary import match_glossary
from vsa.demo.online import AskError, ask_events, collect_case, data_dir, model_config

DB_ID = "cn_ecommerce"
QUESTIONS = ROOT / "scripts" / "business_questions.json"
OUTPUT = DOCS / "data" / "business_cases.json"
CONFLICT_ID = "business-3"
RANGE_ID = "business-7"
BLOCKED_IDS = {CONFLICT_ID, RANGE_ID}  # stopped by the glossary precheck, before any model call
CONFLICT_FIELDS = {"samples", "timeline", "groups", "selected_sample", "guard_hits",
                   "prompt_tokens", "completion_tokens"}


def business_questions():
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


def json_bytes(body):
    return (json.dumps(body, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n").encode("utf-8")


def write_json(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(raw)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def blocked(context):
    return context["status"] == "conflict" or bool(context.get("out_of_range"))


def public_case(case):
    if blocked(case["metric_context"]):
        return case
    return case | {"timeline": [
        public_step(step) for step in case.get("timeline", []) if step["sample"] == case["selected_sample"]
    ]}


def verify(bundle, raw, questions):
    scan_bundle(bundle, raw)
    cases = bundle["cases"]
    expected = [item for item in questions if not bundle["fixture"] or item["id"] in BLOCKED_IDS]
    if [{key: case[key] for key in ("id", "label", "question")} for case in cases] != expected:
        raise ValueError("Unexpected business cases or case order")
    for case in cases:
        context = case["metric_context"]
        if context != asdict(match_glossary(DB_ID, case["question"])):
            raise ValueError(f"{case['id']}: metric context differs from the current glossary matcher")
        if case["db_id"] != DB_ID or context["status"] not in {"matched", "conflict", "none"}:
            raise ValueError("Invalid business database or metric context")
        if case["id"] in BLOCKED_IDS:
            expected_block = (context["status"] == "conflict" if case["id"] == CONFLICT_ID
                              else bool(context.get("out_of_range")))
            if (not expected_block or case["decision"] != "needs_review"
                    or case["consistency"] != {"support": 0, "valid": 0, "total": 0}
                    or case["sql"] is not None or case["columns"] or case["rows"]
                    or CONFLICT_FIELDS.intersection(case)):
                raise ValueError("A glossary precheck must stop before sampling")
        elif (blocked(context) or len(case["samples"]) != SAMPLE_COUNT
              or case["consistency"]["total"] != SAMPLE_COUNT
              or len(case["rows"]) > 20 or any(len(group["rows"]) > 20 for group in case["groups"])
              or any(step["sample"] != case["selected_sample"] for step in case["timeline"])):
            raise ValueError("Unexpected samples or result preview in a business case")


def fixture_config():
    raise ValueError("Fixture questions must stop at the glossary precheck before connecting")


def record(questions, root, runs, output, *, fixture=False):
    recorded_on = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    cases = []
    for item in questions:
        if fixture and item["id"] not in BLOCKED_IDS:
            continue
        with ExitStack() as stack:
            case = collect_case(ask_events(stack, item["question"], DB_ID, root, raw_steps=True,
                                           configure=fixture_config if fixture else model_config),
                                keep_timeline=True) | item
        if not fixture:
            write_json(runs / f"business-{recorded_on}" / f"{item['id']}.json", json_bytes(case))
        cases.append(public_case(case))
    bundle = {"dataset": "合成中文电商", "recorded_on": recorded_on, "fixture": fixture, "cases": cases}
    raw = json_bytes(bundle)
    verify(bundle, raw, questions)
    write_json(output, raw)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check the existing public replay bundle")
    mode.add_argument("--fixture", action="store_true", help="Record only the questions stopped by the glossary precheck")
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    questions = business_questions()
    try:
        if args.check:
            raw = args.output.read_bytes()
            scan_bundle({}, raw)
            bundle = json.loads(raw)
            verify(bundle, raw, questions)
        else:
            bundle = record(questions, args.data_dir, args.runs, args.output, fixture=args.fixture)
    except (AskError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{'Verified' if args.check else 'Exported'} {len(bundle['cases'])} business cases")


if __name__ == "__main__":
    main()
