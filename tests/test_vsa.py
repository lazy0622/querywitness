import json
import math
import sqlite3
from contextlib import closing
from time import monotonic
from types import SimpleNamespace as NS

import pytest

from vsa import agent, baseline, cascade, evaluate, guard, steplimit_offline
from vsa.data import Question, query

MANY_JOIN = "FROM parent p JOIN child c ON c.parent_id = p.id"


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "databases/example/example.sqlite"
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE parent(id INTEGER PRIMARY KEY, amount INTEGER);
            CREATE TABLE child(id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parent(id), name TEXT);
            CREATE TABLE profile(parent_id INTEGER UNIQUE REFERENCES parent);
            INSERT INTO parent VALUES (1, 100), (2, 300);
            INSERT INTO child VALUES (1, 1, 'first'), (2, 1, 'first'), (3, 2, 'last');
            INSERT INTO profile VALUES (1), (2);
        """)
    return path


@pytest.fixture
def question():
    return Question(0, "example", "What is the total amount?", "", "SELECT SUM(amount) FROM parent", "simple")


def _completion(content=None, tool_calls=None, logprobs=None):
    message = NS(content=content, tool_calls=tool_calls)
    return NS(
        choices=[NS(message=message, logprobs=logprobs)],
        usage=NS(prompt_tokens=10, completion_tokens=5),
    )


def _call(name, **kwargs):
    call = NS(id=f"call_{name}", function=NS(name=name, arguments=json.dumps(kwargs)))
    return _completion(tool_calls=[call])


def _fake(*responses):
    requests = []
    responses = iter(responses)

    def create(**kwargs):
        requests.append(json.loads(json.dumps(kwargs)))
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    client = NS(chat=NS(completions=NS(create=create)))
    return baseline.Model(client, "fake"), requests


def test_schema_skeleton_is_metadata_only_and_folds_consecutive_columns(database, question):
    with closing(sqlite3.connect(database)) as conn:
        conn.execute(
            'CREATE TABLE "wide table"("odd"" name" TEXT, p1 INTEGER, p2 INTEGER, p3 INTEGER, '
            'p4 TEXT, p5 INTEGER REFERENCES parent, a INTEGER, b INTEGER, PRIMARY KEY (b, a))'
        )
    model, requests = _fake(_call("submit_sql", sql=question.gold_sql))
    agent.generate(model, question, database, agent_options=agent.AgentOptions(schema_skeleton=True))
    schema = requests[0]["messages"][1]["content"].split("columns):\n")[1]
    assert len(schema.splitlines()) == 4
    assert '"wide table": "odd"" name" TEXT, p1..3 INTEGER, "p4" TEXT, "p5" INTEGER' in schema
    assert '"a" INTEGER PK2, "b" INTEGER PK1' in schema
    assert '"p5" -> "parent"."id"' in schema
    assert '"profile": "parent_id" INTEGER; FK "parent_id" -> "parent"."id"' in schema
    assert "first" not in schema and "last" not in schema


def test_inspect_columns_matches_literal_keyword_and_reports_flags(database, question):
    long_value = "x" * 90
    with closing(sqlite3.connect(database)) as conn:
        conn.executemany("INSERT INTO child VALUES (?, 1, ?)", [
            (4, None), (5, ""), (6, "x%_"), (7, long_value), (8, "x%_"),
            *((index + 10, f"v{index}") for index in range(20)),
        ])
        conn.commit()
    columns = [{"table": "CHILD", "column": "NAME", "keyword": "%_"},
               {"table": "child", "column": "name"}, {"table": "parent", "column": "id"}]
    model, requests = _fake(_call("inspect_columns", columns=columns),
                            _call("inspect_columns", columns=columns), _call("submit_sql", sql=question.gold_sql))
    result = agent.generate(model, question, database, agent_options=agent.AgentOptions(inspect_columns=True))
    assert requests[0]["tools"][-1] == agent.INSPECT_TOOL
    first, second, third = json.loads(result.trace[0]["replies"][0]["content"])["columns"]
    assert first == {"table": "child", "column": "name", "has_null": True, "has_empty_string": True,
                     "values": ["x%_"]}
    assert len(second["values"]) == len(set(second["values"])) == 10
    assert "x" * agent.SAMPLE_VALUE_LIMIT + "…" in second["values"]
    assert third["values"] == [1, 2] and not third["has_null"] and not third["has_empty_string"]
    assert "cache_notice" in json.loads(result.trace[1]["replies"][0]["content"])


@pytest.mark.parametrize("columns", [[], [{}], [{"table": "child", "column": "name", "keyword": 1}],
                                     [{"table": "child", "column": "name"}] * 11])
def test_inspect_columns_rejects_unsupported_arguments(database, question, columns):
    model, _ = _fake(_call("inspect_columns", columns=columns), _call("submit_sql", sql=question.gold_sql))
    generation = agent.generate(model, question, database, agent_options=agent.AgentOptions(inspect_columns=True))
    assert "error" in json.loads(generation.trace[0]["replies"][0]["content"])
    assert generation.sql == question.gold_sql


@pytest.mark.parametrize("mode", ["named", "tool-only"])
def test_forced_submit_limits_the_last_tool_request(database, question, mode):
    model, requests = _fake(*[_call("list_tables")] * 7, _call("submit_sql", sql=question.gold_sql))
    generation = agent.generate(model, question, database,
                                agent_options=agent.AgentOptions(force_submit=mode, inspect_columns=True))
    assert generation.steps == 8 and generation.forced_submit and not generation.step_limit
    assert all(len(request["tools"]) == 6 and "tool_choice" not in request for request in requests[:-1])
    assert requests[-1]["tools"] == [agent.SUBMIT_TOOL]
    if mode == "named":
        assert requests[-1]["tool_choice"] == {"type": "function", "function": {"name": "submit_sql"}}
    else:
        assert "tool_choice" not in requests[-1]
    assert generation.trace[-1]["forced_submit"] and generation.sql == question.gold_sql


@pytest.mark.parametrize("sql,result_key", [
    ("SELECT missing", "error"),
    ("SELECT id FROM parent WHERE id = 42", "row_count"),
    (f"SELECT SUM(p.amount) {MANY_JOIN}", "guard_warning"),
])
def test_bad_untested_submit_feedback_occurs_once(database, question, sql, result_key):
    model, requests = _fake(_call("submit_sql", sql=sql), _call("submit_sql", sql=sql))
    generation = agent.generate(model, question, database, agent_options=agent.AgentOptions(submit_feedback=True))
    assert generation.steps == 2 and generation.submit_feedback
    returned = json.loads(requests[1]["messages"][-1]["content"])
    assert result_key in returned and "submit_feedback" in returned
    assert "submit_feedback" not in json.loads(generation.trace[-1]["replies"][0]["content"])
    assert generation.sql == sql


@pytest.mark.parametrize("model_timeout", [False, True])
def test_final_timeout_is_preserved_only_when_enabled(database, question, monkeypatch, model_timeout):
    from vsa.data import QUERY_TIMEOUT

    last_sql = "SELECT 2"
    original = agent.query

    def execute(path, sql, **options):
        if sql == last_sql:
            raise TimeoutError(QUERY_TIMEOUT)
        return original(path, sql, **options)

    monkeypatch.setattr(agent, "query", execute)
    final = (baseline.ModelError("APITimeoutError", timed_out=True) if model_timeout
             else _call("submit_sql", sql=last_sql))
    calls = [_call("run_sql", sql=question.gold_sql), *[_call("list_tables")] * 6, final]
    for preserve in (False, True):
        model, _ = _fake(*calls)
        generation = agent.generate(model, question, database, agent_options=agent.AgentOptions(
            force_submit="named", preserve_timeout=preserve,
        ))
        assert generation.forced_submit and generation.steps == 8
        assert generation.timed_out is preserve
        assert generation.step_limit is not preserve
        if preserve:
            assert generation.error == ("APITimeoutError" if model_timeout else QUERY_TIMEOUT)
        else:
            assert generation.sql == question.gold_sql and generation.error is None


def test_bad_tested_submit_retains_original_completion(database, question):
    sql = "SELECT missing"
    model, _ = _fake(_call("run_sql", sql=sql), _call("submit_sql", sql=sql))
    generation = agent.generate(model, question, database, agent_options=agent.AgentOptions(submit_feedback=True))
    assert generation.steps == 2 and not generation.submit_feedback and generation.error


@pytest.mark.parametrize("last,expected", [
    ("SELECT * FROM parent", "gold"),
    ("SELECT p.* FROM parent p", "gold"),
    ("SELECT id FROM parent LIMIT 1", "gold"),
    ("SELECT COUNT(*) FROM (SELECT * FROM parent LIMIT 1)", "last"),
    ("SELECT id FROM parent ORDER BY id", "last"),
])
def test_preferred_fallback_keeps_recent_answer_like_query(database, question, last, expected):
    model, _ = _fake(_call("run_sql", sql=question.gold_sql), _call("run_sql", sql=last),
                     *[_call("list_tables")] * 5, _call("submit_sql", sql="SELECT missing"))
    generation = agent.generate(
        model, question, database, agent_options=agent.AgentOptions(force_submit="named", prefer_answer_fallback=True),
    )
    assert generation.forced_submit and generation.step_limit
    assert generation.sql == (question.gold_sql if expected == "gold" else last)


def test_preferred_fallback_uses_legacy_candidate_if_needed(database, question):
    sql = "SELECT * FROM parent"
    model, _ = _fake(*[_call("run_sql", sql=sql)] * 8)
    generation = agent.generate(model, question, database,
                                agent_options=agent.AgentOptions(prefer_answer_fallback=True))
    assert generation.step_limit and generation.sql == sql
    assert not agent._looks_exploratory("SELECT id FROM parent ORDER BY id LIMIT 2", "What are the top two IDs?")


def test_default_agent_request_and_output_remain_legacy(database, question, tmp_path):
    model, requests = _fake(_call("submit_sql", sql=question.gold_sql))
    options = _sample_options(database, [question], tmp_path / "off")
    evaluate.evaluate(**options, model_factory=lambda _: model)
    assert requests == [{
        "model": "fake", "messages": [{"role": "system", "content": agent.SYSTEM},
                                     {"role": "user", "content": f"Question: {question.question}\nEvidence: "}],
        "temperature": 0, "tools": agent.TOOLS,
    }]
    row, = _predictions(options["output"])
    assert row.keys() == {
        "id", "db_id", "difficulty", "elapsed_s", "predicted_sql", "correct", "error", "prompt_tokens",
        "completion_tokens", "estimated_cost", "steps", "step_limit", "guard_hit", "guard_hits", "trace",
    }
    assert "agent_options" not in json.loads((options["output"] / "run_meta.json").read_text())


@pytest.mark.parametrize("values,stop", [
    (["x", "x", "x", "y", "z"], 3),
    (["a", "b", "b", "c", "b"], 5),
    (["a", "a", "b", "c", "b"], 4),
    ([None, None, None, "a", None], 4),
    ([None] * 5, 5),
])
def test_offline_early_lock_preserves_first_tied_group(values, stop):
    results = [None if value is None else frozenset([value]) for value in values]
    assert steplimit_offline._earliest_lock(results) == stop
    assert evaluate._vote(results[:stop])[0] == evaluate._vote(results)[0]


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO parent VALUES (3, 200)",
        "UPDATE parent SET amount = 0",
        "SELECT 1; SELECT 2",
        "SELECT 1; DELETE FROM parent",
        "WITH c AS (SELECT 1) DELETE FROM parent",
        "PRAGMA user_version",
        "SELECT load_extension('unavailable')",
    ],
)
def test_readonly_rejects_disallowed_sql(database, sql):
    with pytest.raises((ValueError, sqlite3.Error)):
        query(database, sql, deadline=monotonic() + 1)


def test_query_timeout_and_preview(database):
    with pytest.raises(TimeoutError, match="timed out"):
        query(
            database,
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT max(x) FROM n",
            deadline=monotonic() + 0.02,
        )
    result = query(
        database, "-- initial comment\nWITH RECURSIVE n(x) AS (SELECT 1 UNION ALL "
        "SELECT x+1 FROM n WHERE x<25) SELECT x FROM n; -- final comment",
        deadline=monotonic() + 1, preview=True,
    )
    assert result == {"columns": ["x"], "rows": [(i,) for i in range(1, 21)], "row_count": 25}


@pytest.mark.parametrize(
    ("prediction", "gold", "correct"),
    [
        ("SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 1", "SELECT 2 UNION ALL SELECT 1", True),
        ("SELECT 1, 2", "SELECT 2, 1", False),
        ("SELECT 1.0, NULL", "SELECT 1, NULL", True),
        ("SELECT '1'", "SELECT 1", False),
        ("SELECT 1.00001", "SELECT 1.0", False),
        ("SELECT 1 WHERE 0", "SELECT 2, 3 WHERE 0", True),
        ("SELECT 1 UNION ALL SELECT 2", "SELECT 1", False),
        ("SELECT id FROM parent JOIN child USING(id)", "SELECT id FROM parent", True),
    ],
)
def test_ex_matches_official_row_sets(database, prediction, gold, correct):
    assert evaluate.execution_accuracy(database, prediction, gold) == (correct, None)


def test_ex_a_query_error_is_incorrect(database):
    correct, error = evaluate.execution_accuracy(database, "SELECT missing FROM parent", "SELECT 1")
    assert not correct and "no such column" in error


@pytest.mark.parametrize(
    "sql",
    [
        f"SELECT SUM(p.amount) {MANY_JOIN}",
        f"SELECT SUM(DISTINCT amount) {MANY_JOIN}",
        f"SELECT COUNT(p.id) {MANY_JOIN}",
        "SELECT SUM(p.amount) FROM child c, parent p WHERE p.id = c.parent_id",
        f"SELECT SUM(CASE WHEN c.name = 'first' THEN p.amount ELSE 0 END) {MANY_JOIN}",
    ],
)
def test_guard_flags_parent_measures(database, sql):
    result = guard.review(sql, database)
    assert result["code"] == "FANOUT_SUM_COUNT"
    assert (result["parent"], result["child"]) == ("parent", "child")


@pytest.mark.parametrize(
    "sql",
    [
        "WITH c AS (SELECT parent_id, count(*) FROM child GROUP BY parent_id) "
        "SELECT SUM(p.amount) FROM parent p JOIN c ON c.parent_id = p.id",
        "SELECT SUM(p.amount) FROM parent p JOIN profile c ON c.parent_id = p.id",
        f"SELECT COUNT(DISTINCT p.id) {MANY_JOIN}",
        f"SELECT AVG(p.amount) {MANY_JOIN}",
        f"SELECT SUM(CASE WHEN p.amount > 0 THEN c.id ELSE 0 END) {MANY_JOIN}",
        "SELECT SUM(p.amount) FROM parent p JOIN child c ON c.id = p.id",
        "SELECT SUM(p.amount) FROM parent p WHERE EXISTS (SELECT 1 FROM child WHERE parent_id = p.id)",
    ],
)
def test_guard_ignores_other_aggregates(database, sql):
    assert guard.review(sql, database) is None


def test_guard_checks_composite_foreign_keys(database):
    with closing(sqlite3.connect(database)) as conn:
        conn.executescript("""
            CREATE TABLE multi(a INT, b INT, amount INT, PRIMARY KEY (a,b));
            CREATE TABLE detail(c INT, d INT, FOREIGN KEY (c,d) REFERENCES multi);
        """)
    incomplete = "SELECT SUM(m.amount) FROM multi m JOIN detail d ON m.a=d.c"
    assert guard.review(incomplete, database) is None
    assert guard.review(incomplete + " AND m.b=d.d", database)["code"] == "FANOUT_SUM_COUNT"


def test_agent_inspects_repairs_and_submits(database, question):
    model, requests = _fake(
        _call("list_tables"),
        _call("describe_table", table="child"),
        _call("search_values", table="child", column="name", keyword="irs"),
        _call("run_sql", sql="SELECT missing FROM parent"),
        _call("run_sql", sql="SELECT * FROM parent WHERE 0"),
        _call("run_sql", sql=f"SELECT SUM(p.amount) {MANY_JOIN}"),
        _call("run_sql", sql=question.gold_sql),
        _call("submit_sql", sql=question.gold_sql),
    )

    result = agent.generate(model, question, database)
    replies = [json.loads(step["replies"][0]["content"]) for step in result.trace]
    assert replies[0] == {"tables": ["child", "parent", "profile"], "remaining_steps": 7}
    assert replies[1]["columns"][-1]["samples"] == ["first", "last"]
    assert replies[1]["foreign_keys"][0]["target_column"] == "id"
    assert replies[2] == {"values": ["first"], "remaining_steps": 5}
    assert replies[3] == {"error": "no such column: missing", "remaining_steps": 4}
    assert replies[4]["row_count"] == 0 and replies[4]["rows"] == []
    assert replies[5]["guard_warning"]["code"] == "FANOUT_SUM_COUNT"
    assert [reply["remaining_steps"] for reply in replies] == list(range(7, -1, -1))
    assert "must call submit_sql" in replies[5]["step_instruction"]
    assert "final step" in replies[6]["step_instruction"]
    assert json.loads(requests[6]["messages"][-1]["content"]) == replies[5]
    assert result.sql == question.gold_sql and result.error is None
    assert result.steps == 8 and not result.step_limit
    assert result.usage == baseline.Usage(80, 40)
    assert result.guard_hits == 1


def test_describe_table_resolves_implicit_foreign_key(database):
    result = agent._execute_tool(database, "describe_table", {"table": "profile"}, guard_on=False)
    assert result["foreign_keys"][0]["target_column"] == "id"


def test_describe_table_caps_long_samples_and_keeps_schema(database):
    long_name = "x" * 500
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("INSERT INTO child VALUES (4, 1, ?)", (long_name,))
    result = agent._execute_tool(database, "describe_table", {"table": "child"}, guard_on=False)
    assert [column["name"] for column in result["columns"]] == ["id", "parent_id", "name"]
    assert result["columns"][0]["primary_key_position"] == 1
    assert result["foreign_keys"][0]["column"] == "parent_id"
    name = result["columns"][-1]
    assert name["type"] == "TEXT"
    assert name["samples"] == ["first", "last", long_name[:agent.SAMPLE_VALUE_LIMIT] + "…"]


def test_guard_can_be_disabled(database):
    result = agent.preview(database, f"SELECT SUM(p.amount) {MANY_JOIN}", guard_on=False)
    assert result == {"columns": ["SUM(p.amount)"], "rows": [(500,)], "row_count": 1}


@pytest.mark.parametrize("selected", ["", "SELECT 99"])
def test_agent_steps_stop_at_limit(database, question, selected):
    if selected:
        calls = [_call("run_sql", sql="SELECT broken")] * 7
        calls.insert(1, _call("run_sql", sql=selected))
    else:
        calls = [_call("list_tables")] * 8
    model, requests = _fake(*calls)
    result = agent.generate(model, question, database, guard_on=False)
    assert result.step_limit and result.steps == len(requests) == 8
    assert result.sql == selected
    assert (result.error is None) == bool(selected)


@pytest.mark.parametrize(("sqls", "expected", "error"), [
    (["SELECT 1", "SELECT 2", "SELECT 3 WHERE 0", "SELECT broken"], "SELECT 2", None),
    (["SELECT broken", "SELECT 1 WHERE 0"], "SELECT 1 WHERE 0", None),
    (["SELECT 1 WHERE 0", "SELECT broken"], "SELECT broken", "no such column: broken"),
])
def test_agent_limit_prefers_latest_nonempty_then_latest_attempt(database, question, sqls, expected, error):
    calls = [_call("list_tables")] * (agent.MAX_STEPS - len(sqls))
    calls.extend(_call("run_sql", sql=sql) for sql in sqls)
    model, _ = _fake(*calls)
    result = agent.generate(model, question, database, guard_on=False)
    assert result.step_limit and result.sql == expected and result.error == error


def test_agent_cache_reuses_checked_arguments_and_guard_result(database, question, monkeypatch):
    executed = []
    original = agent._execute_tool

    def execute(path, name, args, guard_on):
        executed.append(name)
        return original(path, name, args, guard_on)

    monkeypatch.setattr(agent, "_execute_tool", execute)
    warned = f"SELECT SUM(p.amount) {MANY_JOIN}"
    model, _ = _fake(
        _call("search_values", table="child", column="name", keyword="irs"),
        _call("search_values", keyword="irs", column="name", table="child"),
        _call("run_sql", sql="SELECT broken"),
        _call("run_sql", sql="SELECT broken"),
        _call("run_sql", sql=warned),
        _call("run_sql", sql=warned),
        _call("run_sql", sql="SELECT 1"),
        _call("submit_sql", sql=warned),
    )
    result = agent.generate(model, question, database)
    replies = [json.loads(step["replies"][0]["content"]) for step in result.trace]
    assert executed == ["search_values", "run_sql", "run_sql", "run_sql"]
    for first, repeat, field in [(0, 1, "values"), (2, 3, "error"), (4, 5, "guard_warning")]:
        assert "cache_notice" not in replies[first]
        assert "Already checked" in replies[repeat]["cache_notice"]
        assert replies[first][field] == replies[repeat][field]
    assert result.sql == warned and result.guard_hits == 1


def test_baseline_sends_only_official_prompt():
    model, requests = _fake(_completion("\x60\x60\x60sql\nSELECT 1\n\x60\x60\x60"))
    fixed = "official prompt\n"
    result = baseline.generate(model, fixed)
    assert result.sql == "SELECT 1"
    assert requests == [{"model": "fake", "messages": [{"role": "user", "content": fixed}], "temperature": 0}]


@pytest.mark.parametrize(
    ("generation", "reason"),
    [
        (baseline.Generation(error="bad SQL"), "execution_error"),
        (baseline.Generation("SELECT 1 WHERE 0", execution={"row_count": 0}), "empty_result"),
        (baseline.Generation("SELECT 1", execution={"row_count": 1}, guard_hits=1), "guard_hit"),
        (baseline.Generation("SELECT 1", execution={"row_count": 1}, step_limit=True), "step_limit"),
    ],
)
def test_cascade_rule_skips_judge(generation, reason):
    model, requests = _fake()
    large = baseline.Generation("SELECT 2")
    result = cascade.run(generation, lambda: large, cascade.Judge(model), "question", 0.8)
    assert result.final is large and result.reason == reason
    assert result.probability is None and not requests and result.judge_usage == baseline.Usage()


@pytest.mark.parametrize("probability", [0.2, 0.95])
def test_cascade_uses_constrained_probability(probability):
    small = baseline.Generation("SELECT 1", execution={"row_count": 1})
    large = baseline.Generation("SELECT 2")
    logs = NS(content=[NS(
        token=" yes", logprob=math.log(probability),
        top_logprobs=[NS(token="no", logprob=math.log(1 - probability))],
    )])
    model, requests = _fake(_completion("yes", logprobs=logs))
    result = cascade.run(small, lambda: large, cascade.Judge(model), "question", 0.8)
    assert result.final is (large if probability < 0.8 else small)
    assert result.probability == pytest.approx(probability)
    assert result.judge_usage == baseline.Usage(10, 5)
    assert requests[0]["max_tokens"] == 1
    assert requests[0]["extra_body"]["structured_outputs"] == {"choice": ["yes", "no"]}


@pytest.mark.parametrize(("response", "probability"), [("yes", 1), ("no", 0)])
@pytest.mark.parametrize("unsupported", [True, False])
def test_judge_handles_missing_logprobs(response, probability, unsupported):
    replies = [_completion(response)]
    if unsupported:
        replies.insert(0, baseline.ModelError("unsupported", logprobs_unsupported=True))
    model, requests = _fake(*replies)
    result = cascade.Judge(model).is_confident("question", "SELECT 1", {"row_count": 1})
    assert result == probability
    assert len(requests) == (2 if unsupported else 1)
    assert ("logprobs" not in requests[-1]) == unsupported


def test_evaluate_resume_skips_completed_ids_and_replaces_incomplete_line(database, question, tmp_path):
    questions = [question, Question(1, question.db_id, question.question, "", question.gold_sql, "moderate")]
    prompts = {0: "prompt 0", 1: "prompt 1"}
    output = tmp_path / "run"
    options = dict(
        questions=questions, prompts=prompts, data_dir=database.parents[2], output=output,
        method="baseline", guard_on=True, workers=1, settings=evaluate.Settings(),
    )
    first, requests = _fake(_completion(question.gold_sql), baseline.ModelError("provider unavailable"))
    summary = evaluate.evaluate(**options, model_factory=lambda _: first)
    assert summary["count"] == 2 and len(requests) == 2
    path = output / "predictions.jsonl"
    line, _, _ = path.read_bytes().split(b"\n")
    path.write_bytes(line + b'\n{"id":')
    second, requests = _fake(_completion(question.gold_sql))
    summary = evaluate.evaluate(**options, model_factory=lambda _: second)
    assert [request["messages"][0]["content"] for request in requests] == ["prompt 1"]
    assert summary["ex_percent"] == 100
    assert [json.loads(line)["id"] for line in path.read_bytes().splitlines()] == [0, 1]
    assert evaluate.evaluate(**options, model_factory=lambda _: pytest.fail("Already done")) == summary
    meta = json.loads((output / "run_meta.json").read_bytes())
    assert len(meta["question_set_sha256"]) == len(meta["code_version"]) == 64
    assert meta["guard"] == "off"


def test_evaluate_cascade_costs_and_comparison(database, question, tmp_path):
    questions = [
        question, Question(1, question.db_id, question.question, "", question.gold_sql, "simple"),
    ]
    small_config = baseline.ModelConfig(prompt_per_million=1, completion_per_million=2)
    large_config = baseline.ModelConfig(name="large", prompt_per_million=3, completion_per_million=4)
    small, _ = _fake(_completion(question.gold_sql), _completion("yes"), _completion("SELECT missing"))
    large, _ = _fake(_completion(question.gold_sql))
    output = tmp_path / "run"
    summary = evaluate.evaluate(
        questions=questions, prompts={0: "prompt 0", 1: "prompt 1"},
        data_dir=database.parents[2], output=output, method="baseline", guard_on=False,
        workers=1, settings=evaluate.Settings(small_config, large_config),
        model_factory=lambda cfg: small if cfg is small_config else large,
    )
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_bytes().splitlines()]
    assert [row["route"] for row in rows] == ["small", "escalated"]
    assert [row["judge_probability"] for row in rows] == [1, None]
    assert summary["escalation_rate"] == 0.5
    assert summary["ex_percent"] == 100
    assert summary["estimated_cost"] == pytest.approx(0.00011)
    assert summary["tokens_per_correct"] == 30
    assert summary["cost_per_correct"] == pytest.approx(0.000055)
    assert summary["comparison"]["small_only"]["ex_percent"] == 50
    assert summary["comparison"]["large_only"] is None
    assert summary["comparison"]["large_on_escalated_questions"]["count"] == 1


def _sample_model(questions_and_sql):
    responses = {}
    for question, sqls in questions_and_sql:
        for index, sql in enumerate(sqls):
            seed = int(evaluate._sha256(evaluate._canonical([question.id, index]))[:15], 16)
            responses[seed] = _call("submit_sql", sql=sql)
    requests = []

    def create(**request):
        requests.append(request)
        return responses[request["seed"]]

    return baseline.Model(NS(chat=NS(completions=NS(create=create))), "fake"), requests


def _sample_options(database, questions, output):
    return dict(questions=questions, prompts={}, data_dir=database.parents[2], output=output,
                method="agent", guard_on=True, workers=1, settings=evaluate.Settings())


def _predictions(output):
    return [json.loads(line) for line in (output / "predictions.jsonl").read_bytes().splitlines()]


def test_sample_vote_uses_full_ex_row_sets_and_excludes_errors(database, question, tmp_path):
    sqls = [
        "SELECT id, amount FROM parent",
        "SELECT id, amount FROM parent UNION ALL SELECT id, amount FROM parent ORDER BY id DESC",
        "SELECT amount, id FROM parent", "SELECT missing", "SELECT id FROM parent WHERE 0",
    ]
    question = Question(question.id, question.db_id, question.question, "", sqls[0], question.difficulty)
    model, requests = _sample_model([(question, sqls)])
    options = _sample_options(database, [question], tmp_path / "sc5")
    summary = evaluate.evaluate(**options, samples=5, model_factory=lambda _: model)
    row, = _predictions(options["output"])
    assert summary["ex_percent"] == 100 and summary["average_prompt_tokens"] == 50
    assert row["predicted_sql"] == sqls[0] and row["selected_sample"] == 1
    assert (row["vote_group_size"], row["valid_samples"], row["empty_samples"]) == (2, 4, 1)
    assert row["consistency"] == 0.4 and row["rule_reason"] is None
    assert [sample["correct"] for sample in row["samples"]] == [True, True, False, False, False]
    assert row["samples"][1]["execution_summary"] == {"row_count": 4, "distinct_row_count": 2}
    assert not row["samples"][3]["vote_valid"] and row["samples"][3]["error"].startswith("Prediction:")
    assert len({request["seed"] for request in requests}) == 5
    assert all(request["temperature"] == 0.7 and request["top_p"] == 0.8 for request in requests)
    assert all(request["extra_body"]["top_k"] == 20 for request in requests)
    assert row["serial_elapsed_s_estimate"] == sum(sample["elapsed_s"] for sample in row["samples"])


@pytest.mark.parametrize("results, expected", [
    ([None, [], [(1,)], [(1,)], []], (1, 2)),
    ([None, [(1, 2)], [(2, 1)]], (1, 1)),
    ([None, None], (0, 0)),
])
def test_vote_ties_empty_results_and_all_invalid(results, expected):
    assert evaluate._vote(results) == expected


def test_sample_limit_exclusion_and_first_sample_fallback(database, question, tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "MAX_STEPS", 1)
    opts = _sample_options(database, [question], tmp_path / "run")
    responses = {
        int(evaluate._sha256(evaluate._canonical([question.id, index]))[:15], 16): response
        for index, response in enumerate([_call("run_sql", sql=question.gold_sql), _call("submit_sql", sql="SELECT missing")])
    }
    model = baseline.Model(NS(chat=NS(completions=NS(create=lambda **kw: responses[kw["seed"]]))), "fake")
    evaluate.evaluate(**opts, samples=2, model_factory=lambda _: model)
    row, = _predictions(opts["output"])
    assert row["selected_sample"] == 1 and row["predicted_sql"] == question.gold_sql and row["correct"]
    assert row["rule_reason"] == "step_limit" and row["valid_samples"] == 0 and row["consistency"] == 0


def test_samples_one_keeps_legacy_requests_and_format(database, question, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "load_questions", lambda _: [question])
    for name, extra_args in [("default", []), ("explicit", ["--samples", "1", "--temperature", "1.4"])]:
        model, requests = _fake(_call("submit_sql", sql=question.gold_sql))
        evaluate.main(["--method", "agent", "--data-dir", str(database.parents[2]),
                       "--output", str(tmp_path / name), *extra_args], model_factory=lambda _: model)
        assert requests[0]["temperature"] == 0 and "seed" not in requests[0]
    explicit, = _predictions(tmp_path / "explicit")
    default, = _predictions(tmp_path / "default")
    assert explicit.keys() == default.keys()
    assert "samples" not in explicit and "consistency" not in explicit
    assert (tmp_path / "default/run_meta.json").read_bytes() == (tmp_path / "explicit/run_meta.json").read_bytes()


def test_sample_run_resumes_and_reuses_compatible_subset(database, question, tmp_path, monkeypatch):
    second = Question(1, question.db_id, question.question, "", question.gold_sql, question.difficulty)
    pilot, full = tmp_path / "pilot", tmp_path / "full"
    questions = [question, second]
    monkeypatch.setattr(evaluate, "load_questions", lambda _: questions)
    model, requests = _sample_model([(q, [q.gold_sql] * 2) for q in questions])
    evaluate.main(["--method", "agent", "--samples", "2", "--limit", "1", "--subset-seed", "42",
                   "--data-dir", str(database.parents[2]), "--output", str(pilot)], model_factory=lambda _: model)
    stored, = _predictions(pilot)
    meta = json.loads((pilot / "run_meta.json").read_text())
    assert meta["subset_seed"] == 42 and meta["question_ids"] == [stored["id"]] and len(requests) == 2
    options = _sample_options(database, questions, full)
    pending = questions[1 - stored["id"]]
    second_model, requests = _sample_model([(pending, [pending.gold_sql] * 2)])
    with pytest.raises(ValueError, match="metadata differs"):
        evaluate.evaluate(**options, samples=2, temperature=1.1, reuse_from=pilot)
    evaluate.evaluate(**options, samples=2, reuse_from=pilot, model_factory=lambda _: second_model)
    assert _predictions(full)[0] == stored and len(requests) == 2
    prediction = full / "predictions.jsonl"
    completed, _, _ = prediction.read_bytes().split(b"\n")
    prediction.write_bytes(completed + b'\n{"id":')
    evaluate.evaluate(**options, samples=2, model_factory=lambda _: second_model)
    assert _predictions(full)[0] == stored and len(requests) == 4
    assert len(_predictions(full)) == 2
    evaluate.evaluate(**options, samples=2, model_factory=lambda _: pytest.fail("Already done"))

