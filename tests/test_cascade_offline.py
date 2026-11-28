import json
from types import SimpleNamespace

import pytest

from vsa import baseline, cascade, cascade_offline
from vsa.data import Question


def _prediction(i, *, correct=False, execution=None, step_limit=False):
    sql = f"SELECT {i}"
    trace = [{"assistant": {"tool_calls": [{"id": "submit", "function": {
        "name": "submit_sql", "arguments": json.dumps({"sql": sql}),
    }}]}, "replies": [{"tool_call_id": "submit", "content": json.dumps({
        "row_count": 1, "remaining_steps": 2, "cache_notice": "Already checked",
    } | (execution or {}))}]}]
    return {"id": i, "db_id": "db", "difficulty": "simple", "correct": correct, "predicted_sql": sql,
            "guard_hits": 0, "step_limit": step_limit, "trace": trace}


def test_replay_uses_saved_observations_and_scores_thresholds():
    rows = {i: _prediction(i, correct=i in (0, 2), step_limit=i == 2) for i in range(4)}
    rows[3] = _prediction(3, execution={"row_count": 0})
    questions = {i: Question(i, "db", f"q{i}", "", "GOLD SQL", "simple") for i in rows}
    calls = []

    def complete(messages, **kwargs):
        request = json.loads(messages[1]["content"])
        assert request["execution"] == {"row_count": 1}
        assert "GOLD SQL" not in json.dumps(messages)
        calls.append(request["question"])
        value = "yes" if request["question"] == "q0" else "no"
        return baseline.Reply(SimpleNamespace(message=SimpleNamespace(content=value)), baseline.Usage(11, 1), 0)

    result = cascade_offline.replay(rows, questions, SimpleNamespace(complete=complete), workers=1)
    assert calls == ["q0", "q1"]
    assert result["routes"] == {"keep": 1, "judge": 1, "rule": 2}
    assert result["judge_auc"] == {"auc": 1.0, "correct": 1, "incorrect": 1}
    assert result["default"]["escalation_rate"] == 0.75
    assert result["default"]["kept_ex"] == 1
    assert result["default"]["escalated_incorrect_rate"] == pytest.approx(2 / 3)
    assert result["curve"][0]["kept_ex"] == 0.5
    assert result["judge_usage"] == {"prompt_tokens": 22, "completion_tokens": 2}
    assert result["judge_latency_s"]["p95"] >= 0


def test_optional_backend_sees_same_state_and_uses_true_probability():
    rows = {i: _prediction(i, correct=i == 0, step_limit=i == 2) for i in range(3)}
    questions = {i: Question(i, "db", f"q{i}", "", "GOLD SQL", "simple") for i in rows}
    seen = []

    def decide(state, instruction):
        assert state == {"question": f"q{len(seen)}", "sql": f"SELECT {len(seen)}", "execution": {"row_count": 1}}
        assert "answer the question correctly?" in instruction
        seen.append(state)
        return {"probabilities": {"true": 0.95 if len(seen) == 1 else 0.1}, "input_tokens": 42}

    model = SimpleNamespace(decide=decide)
    result = cascade_offline.replay(rows, questions, None, workers=1,
                                    judge_factory=lambda: cascade.JevStyleJudge(model))
    assert len(seen) == 2
    assert result["routes"] == {"keep": 1, "judge": 1, "rule": 1}
    assert result["judge_auc"]["auc"] == 1
    assert result["judge_usage"] == {"prompt_tokens": 84, "completion_tokens": 0}


@pytest.mark.parametrize("response", [{"probabilities": {"true": float("nan")}, "input_tokens": 3}, {}])
def test_invalid_jevstyle_response_escalates(response):
    judge = cascade.JevStyleJudge(SimpleNamespace(decide=lambda *args: response))
    small = baseline.Generation("SELECT 1", execution={"row_count": 1})
    assert cascade.decide(small, judge, "question", 0.8) == ("judge_error", None)



def test_exact_mcnemar_uses_aligned_discordant_pairs():
    before = {i: _prediction(i, correct=i == 4) for i in range(5)}
    after = {i: _prediction(i, correct=True) for i in reversed(before)}
    result = cascade_offline.paired(before, after)
    assert result["gained_ids"] == [0, 1, 2, 3] and result["lost_ids"] == []
    assert result["p_exact_two_sided"] == 0.125
    with pytest.raises(ValueError, match="different questions"):
        cascade_offline.paired(before, {4: after[4]})


def test_self_consistency_report_aligns_subset_and_matches_escalation_budgets():
    greedy = {i: _prediction(i, correct=i in (0, 3)) | {
        "prompt_tokens": 10, "completion_tokens": 5, "elapsed_s": 2,
    } for i in range(4)}
    voted = {
        i: greedy[i] | {
            "correct": i in (0, 1), "consistency": (1, 0.5, 0.5)[i], "rule_reason": None,
            "samples": [{"correct": i == 0}, {"correct": i == 1}], "valid_samples": 2, "empty_samples": 0,
            "prompt_tokens": 20, "completion_tokens": 10, "elapsed_s": 3, "serial_elapsed_s_estimate": 5,
        } for i in range(3)
    }
    voted[2]["rule_reason"] = "empty_result"
    qwen = {i: {"probability": (0.9, 0.8, None, 1)[i], "correct": row["correct"]} for i, row in greedy.items()}
    jevstyle = {i: {"probability": (0.6, 0.9, None, 1)[i], "correct": row["correct"]} for i, row in greedy.items()}
    result = cascade_offline.self_consistency_report(voted, greedy, qwen, jevstyle)
    assert result["ex"]["greedy"]["count"] == 3
    assert result["ex"]["sample_mean_ex_percent"] == pytest.approx(100 / 3)
    assert result["ex"]["vote"]["ex_percent"] == pytest.approx(200 / 3)
    assert result["pilot_gate"]["passed"] and result["mcnemar"]["gains"] == 1
    assert result["routing"]["consistency"]["auc"]["auc"] == 0.75
    assert result["routing"]["qwen_logprob"]["auc"]["auc"] == 1
    assert result["routing"]["jevstyle"]["auc"]["auc"] == 0
    assert result["routing"]["rules_and_consistency"]["curve"][0]["escalated"] == 1
    at_two = result["matched_escalation"][0]
    assert at_two["kept"] == 2 and at_two["expected_kept_ex"]["consistency"] == 0.75
    assert at_two["expected_kept_ex"]["rules_and_consistency"] == 1.0
    assert result["cost_means_per_question"]["serial_latency_s_estimate"]["multiple"] == 2.5
