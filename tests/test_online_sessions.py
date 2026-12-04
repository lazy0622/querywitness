import asyncio
import json
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from itertools import permutations
from threading import Event, Lock
from time import monotonic, perf_counter, sleep
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vsa import baseline, glossary
from vsa.data import db_path, query
from vsa.demo import app, online, session
from vsa.demo import store as store_module
from vsa.demo.core import ROOT, decision, sample_record
from vsa.demo.store import Audit, ConfirmationConflict, Store, schema_fingerprint, state_store
from vsa.evaluate import _vote
from vsa.retrieval import Document, Retriever
from vsa.steplimit_offline import _earliest_lock

DB = "cn_ecommerce"
TEST_REVIEWER = "demo-reviewer-fixture"
REVIEW_HEADERS = {"X-Reviewer-Token": TEST_REVIEWER}


@pytest.fixture
def local_app(tmp_path, monkeypatch):
    path = tmp_path / "databases" / DB / f"{DB}.sqlite"
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE figures (month INTEGER, amount INTEGER, channel TEXT)")
        conn.executemany(
            "INSERT INTO figures VALUES (?, ?, ?)",
            [(i, i, "web") for i in range(6, 11)],
        )
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VSA_STATE_DB", str(tmp_path / "state.sqlite"))
    monkeypatch.delenv("VSA_EARLY_STOP", raising=False)
    monkeypatch.setenv("VSA_REVIEWER_TOKEN", TEST_REVIEWER)
    monkeypatch.setattr(app, "model_config", lambda: None)
    monkeypatch.setattr(session, "LocalEmbedder", lambda **kwargs: session.LexicalEmbedder())
    return app.create_app(), path


def frames(response):
    assert response.status_code == 200, response.text
    return [(event[7:], json.loads(data[6:])) for event, data in
            (frame.splitlines() for frame in response.text.strip().split("\n\n"))]


def event_names(events):
    return [name for name, _ in events]


def test_session_and_approval_walkthrough(local_app, monkeypatch):
    application, path = local_app
    calls = []
    lock = Lock()

    class Model:
        def complete(self, messages, **options):
            prompt = messages[1]["content"]
            first = prompt.splitlines()[0]
            with lock:
                calls.append(prompt)
            if "样本分歧" in first:
                sql = f"SELECT amount FROM figures ORDER BY amount LIMIT 1 OFFSET {options['seed'] % 5}"
            else:
                month = 9 if "9 月" in first else 10
                sql = f"SELECT channel, SUM(amount) FROM figures WHERE month={month} GROUP BY channel"
            tool = SimpleNamespace(id="submit", function=SimpleNamespace(
                name="submit_sql", arguments=json.dumps({"sql": sql}),
            ))
            return baseline.Reply(SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool])),
                                  baseline.Usage(), 0.0)

    monkeypatch.setattr(app, "connect", lambda config: nullcontext(Model()))
    with TestClient(application) as client:
        sid = client.post("/api/sessions").json()["session_id"]
        print("create: session_id returned")
        endpoint = f"/api/sessions/{sid}/ask"

        def ask(question, **extras):
            return client.post(endpoint, json={"question": question, "db_id": DB, **extras})

        def result(response):
            events = frames(response)
            assert event_names(events) == ["metric_context"] + ["step", "sample_done"] * 5 + [
                "vote", "decision", "done",
            ]
            assert events[0][1] == events[-1][1]["metric_context"]
            return events[-1][1], events[-2][1]["decision"]

        question = "10 月各渠道的销售额"
        events = frames(ask(question))
        assert event_names(events) == ["metric_context", "decision", "done"]
        assert events[0][1]["status"] == "conflict"
        assert {candidate["id"] for candidate in events[0][1]["candidates"]} == {"gmv", "net_sales"}
        assert events[-1][1]["consistency"]["total"] == 0
        assert not calls
        print("conflict: metric_context(conflict), decision, done; 0 samples")
        assert ask(question, metric_id="invalid").status_code == 422
        assert not calls

        resumed, decision = result(ask(question, metric_id="net_sales"))
        assert decision == "answer" and len(calls) == 5
        assert [metric["id"] for metric in resumed["metric_context"]["matched"]] == ["net_sales"]
        assert "[财务口径]" in resumed["evidence"] and "[运营口径]" not in resumed["evidence"]
        assert resumed["evidence"] in calls[-1]
        print("select net_sales: metric_context(matched), 5 step/sample_done pairs, vote, decision(answer), done")
        assert ask(question, metric_id="gmv").status_code == 422

        next_turn, decision = result(ask("那 9 月呢"))
        assert "month=9" in next_turn["sql"] and decision == "answer"
        assert next_turn["metric_context"]["matched"] == resumed["metric_context"]["matched"]
        assert "沿用上一轮非时间条件：各渠道的销售额" in next_turn["evidence"]
        assert "上一轮：10 月各渠道的销售额｜选定口径：净销售额" in next_turn["evidence"]
        print("September follow-up: matched net_sales, channel conditions carried, 5 samples, decision(answer)")

        review, decision = result(ask("请核对财务净销售额的样本分歧"))
        review_id = review["review_id"]
        fingerprint = schema_fingerprint(path)
        version = review["metric_context"]["version"]
        assert decision == "needs_review" and not state_store().memories(DB, version, fingerprint)
        print("review: 5 samples, vote, decision(needs_review), done(review_id)")
        response = client.post(f"/api/reviews/{review_id}/approve", headers=REVIEW_HEADERS)
        assert response.json()["status"] == "approved"
        assert client.post(f"/api/reviews/{review_id}/approve", headers=REVIEW_HEADERS).status_code == 409
        assert client.post(f"/api/reviews/{review_id}/reject", headers=REVIEW_HEADERS).status_code == 409
        memory, = state_store().memories(DB, version, fingerprint)
        assert memory["sql"] == review["sql"] and memory["metric_ids"] == {"net_sales"}
        print("approve: approved; repeat approve and reject return 409")

        count = len(calls)
        similar = "再核对财务净销售额的样本分歧"
        remembered, decision = result(ask(similar))
        assert len(calls) - count == 5
        assert remembered["evidence"].endswith("相似的已审核 SQL：\n" + review["sql"])
        assert all(remembered["evidence"] in prompt for prompt in calls[count:])
        assert "上一轮：" not in remembered["evidence"]
        rejected_id = remembered["review_id"]
        assert client.post(f"/api/reviews/{rejected_id}/reject", headers=REVIEW_HEADERS).json()["status"] == "rejected"
        assert client.post(f"/api/reviews/{rejected_id}/approve", headers=REVIEW_HEADERS).status_code == 409
        assert len(state_store().memories(DB, version, fingerprint)) == 1
        print("similar question: approved SQL in actual model evidence; 5 samples, decision(needs_review)")

        original = glossary.load_glossary
        with monkeypatch.context() as patch:
            patch.setattr(glossary, "load_glossary", lambda db_id: original(db_id) | {"version": "updated"})
            stale, _ = result(ask(similar))
            assert "相似的已审核 SQL" not in stale["evidence"]
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("ALTER TABLE figures ADD COLUMN notes TEXT")
        assert schema_fingerprint(path) != fingerprint
        stale, _ = result(ask(similar))
        assert "相似的已审核 SQL" not in stale["evidence"]

        assert client.post(endpoint, json={"db_id": DB}).status_code == 422
        audit = client.get("/api/audit", params={"limit": 20}, headers=REVIEW_HEADERS).json()
        assert audit[0]["error"] == "validation"
        assert audit[1]["samples"] == 5 and audit[1]["trace_id"] == stale["trace_id"]
        assert any(row["error"] == "metric_id" for row in audit)
        assert len(audit) == len({row["trace_id"] for row in audit})
        summary = client.get("/api/metrics/summary", headers=REVIEW_HEADERS).json()
        assert summary["requests"] == len(audit) and summary["avg_elapsed_s"] > 0
        assert summary["avg_samples"] == pytest.approx(sum(row["samples"] for row in audit) / len(audit))
        assert sum(summary["decision_shares"].values()) == pytest.approx(1)
        assert summary["early_stop_saved"] == 0
        with state_store().connection() as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert conn.execute("SELECT count(*) FROM turns").fetchone()[0] == 7


def save_review(store, session_id, question, context, fingerprint, *, sql="SELECT 1"):
    audit = Audit(session_id, DB, decision="needs_review")
    payload = online.context_payload(context) if context else None
    return store.finish_turn(audit, question, payload, question, {"sql": sql}, fingerprint)


def test_reviewer_token_protects_all_four_routes(local_app, monkeypatch, caplog):
    application, path = local_app
    store = state_store()
    fingerprint = schema_fingerprint(path)
    sid = store.new_session()
    context = glossary.match_glossary(DB, "净销售额")
    pending = save_review(store, sid, "净销售额", context, fingerprint)
    rejected = save_review(store, sid, "净销售额", context, fingerprint)
    routes = [
        ("POST", f"/api/reviews/{pending}/approve"),
        ("POST", f"/api/reviews/{rejected}/reject"),
        ("GET", "/api/audit"),
        ("GET", "/api/metrics/summary"),
    ]
    with TestClient(application) as client:
        status = client.get("/api/cases")
        assert status.json()["reviewer_enabled"] is True
        assert TEST_REVIEWER not in status.text
        for method, route in routes:
            for headers in ({}, {"X-Reviewer-Token": "wrong"}):
                response = client.request(method, route, headers=headers)
                assert response.status_code == 403 and "需要有效" in response.json()["detail"]
                assert TEST_REVIEWER not in response.text
        assert not store.memories(DB, context.version, fingerprint)
        with monkeypatch.context() as disabled:
            disabled.delenv("VSA_REVIEWER_TOKEN")
            assert client.get("/api/cases").json()["reviewer_enabled"] is False
            for method, route in routes:
                response = client.request(method, route, headers=REVIEW_HEADERS)
                assert response.status_code == 403 and "未配置" in response.json()["detail"]
            response = client.post(f"/api/sessions/{sid}/ask", json={"question": "销售额", "db_id": DB})
            assert dict(frames(response))["metric_context"]["status"] == "conflict"
        for method, route in routes:
            assert client.request(method, route, headers=REVIEW_HEADERS).status_code == 200
    assert len(store.memories(DB, context.version, fingerprint)) == 1
    assert TEST_REVIEWER not in json.dumps(store.audit(100)) + caplog.text


@pytest.mark.parametrize("question, pending", [
    ("10 月各渠道销售额和支付订单数", False),
    ("10 月各渠道销售额和营收和支付订单数", True),
])
def test_confirmation_preserves_other_metrics_and_conflicts(local_app, monkeypatch, question, pending):
    application, _ = local_app
    calls = []

    def generate(model, question, path, **kwargs):
        calls.append(question.evidence)
        return baseline.Generation("SELECT 1", execution=online.execute(path, "SELECT 1", preview=True))

    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    monkeypatch.setattr(online.agent, "generate", generate)
    with TestClient(application) as client:
        sid = client.post("/api/sessions").json()["session_id"]
        endpoint = f"/api/sessions/{sid}/ask"
        body = {"question": question, "db_id": DB}
        initial = dict(frames(client.post(endpoint, json=body)))
        assert initial["metric_context"]["status"] == "conflict"
        result = dict(frames(client.post(endpoint, json=body | {"metric_id": "net_sales"})))
        if pending:
            assert result["metric_context"]["conflicts"] == ["营收"]
            assert result["decision"]["decision"] == "needs_review"
            assert not calls
            result = dict(frames(client.post(endpoint, json=body | {"metric_id": "gmv"})))
    expected = {"net_sales", "paid_orders", "gmv"} if pending else {"net_sales", "paid_orders"}
    assert {metric["id"] for metric in result["metric_context"]["matched"]} == expected
    assert "净销售额" in result["done"]["evidence"] and "支付订单数" in result["done"]["evidence"]
    assert result["decision"]["decision"] == "answer"
    assert len(calls) == 5 and all(result["done"]["evidence"] == evidence for evidence in calls)


def test_too_many_metrics_pause_before_model_for_session_and_legacy(local_app, monkeypatch):
    application, _ = local_app
    model = []
    monkeypatch.setattr(app, "model_config", lambda: model.append("configured"))
    question = "10 月支付订单数和成功退款额和客单价和在售商品数和销售额"

    def assert_paused(response):
        events = frames(response)
        assert event_names(events) == ["metric_context", "decision", "done"]
        result = dict(events)
        assert result["metric_context"]["metric_limit"] == glossary.MAX_METRICS == 4
        assert len(result["metric_context"]["matched"]) == 5
        assert "净销售额" in result["metric_context"]["evidence"]
        assert result["decision"] == {
            "decision": "needs_review", "reasons": ["一次最多支持 4 个指标，请拆成多个问题"],
        }
        assert result["done"]["consistency"] == {"support": 0, "valid": 0, "total": 0}
        assert result["done"]["sql"] is None

    with TestClient(application) as client:
        sid = client.post("/api/sessions").json()["session_id"]
        endpoint = f"/api/sessions/{sid}/ask"
        body = {"question": question, "db_id": DB}
        initial = dict(frames(client.post(endpoint, json=body)))
        context = initial["metric_context"]
        assert context["status"] == "conflict" and "metric_limit" not in context
        assert len(context["matched"]) == glossary.MAX_METRICS
        assert_paused(client.post(endpoint, json=body | {"metric_id": "net_sales"}))
        direct = question.removesuffix("销售额") + "净销售额"
        assert_paused(client.post("/api/ask?online=true", json=body | {"question": direct}))
    assert not model
    assert all(audit["samples"] == 0 for audit in state_store().audit(10))


@pytest.mark.parametrize("question", ["那 9 月呢", "换成第三季度", "9 月的呢？"])
def test_time_only_followup_carries_effective_conditions_and_rules(question):
    first = "10 月按渠道统计净销售额，只看测试账号，地区为华东"
    prior = session.prepare_question(first, DB, None, [])
    history = [
        {"db_id": DB, "question": first, "conditions": prior.conditions,
         "metric_context": online.context_payload(prior.context)},
        {"db_id": DB, "question": "10 月净销售额，剔除测试账号，地区为华北",
         "conditions": "净销售额，剔除测试账号，地区为华北", "metric_context": None},
    ]
    resumed = session.prepare_question(question, DB, None, history)
    assert resumed.question == question
    assert resumed.context.matched == prior.context.matched
    assert resumed.conditions == prior.conditions
    assert resumed.context.rules == prior.context.rules == []
    assert "只看测试账号，地区为华东" in resumed.history_evidence
    assert f"上一轮：{first}｜选定口径：净销售额" in resumed.history_evidence
    assert "剔除测试账号" not in resumed.history_evidence and "华北" not in resumed.history_evidence


@pytest.mark.parametrize("question", [
    "这次改成剔除测试账号", "这次仅统计非测试账号", "渠道不限", "只看直播",
    "那 9 月直播呢", "按渠道从高到低呢", "2026年9月各地区如何",
    "那 9 月和 10 月呢", "看看", "那 13 月呢",
])
def test_other_followups_are_new_questions_without_history(local_app, monkeypatch, question):
    application, _ = local_app
    received = []

    def generate(model, question, path, **kwargs):
        received.append(question.evidence)
        return baseline.Generation("SELECT 1", execution=online.execute(path, "SELECT 1", preview=True))

    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    monkeypatch.setattr(online.agent, "generate", generate)
    with TestClient(application) as client:
        sid = client.post("/api/sessions").json()["session_id"]
        endpoint = f"/api/sessions/{sid}/ask"
        prior = "10 月按渠道统计净销售额，只看测试账号，渠道为直播，地区为华东"
        frames(client.post(endpoint, json={"question": prior, "db_id": DB}))
        result = dict(frames(client.post(endpoint, json={"question": question, "db_id": DB})))
    assert result["metric_context"]["status"] == "none"
    evidence = result["done"]["evidence"]
    assert "上一轮" not in evidence and "净销售额" not in evidence
    assert "只看测试账号" not in evidence and "渠道为直播" not in evidence and "地区为华东" not in evidence
    assert received[-5:] == [evidence] * 5
    assert state_store().history(sid)[0]["conditions"] == session.non_time_conditions(question)


def test_memory_requires_compatible_metrics_and_matching_question(local_app):
    _, path = local_app
    store = state_store()
    sid = store.new_session()
    fingerprint = schema_fingerprint(path)
    question = "9 月净销售额"
    net_sales = glossary.match_glossary(DB, question)
    review = save_review(store, sid, question, net_sales, fingerprint)
    store.change_review(review, "approved")

    def recalled(question, context=None):
        return session.memory_evidence(store, DB, context or glossary.match_glossary(DB, question),
                                       fingerprint, question, conditions=question)

    assert not recalled("今日商品销量")
    assert not recalled("9 月支付 GMV")
    assert not recalled("全年净销售额按省份和商品类别汇总")
    assert "SELECT 1" in recalled("再查 9 月净销售额")
    ambiguous = "9 月销售额"
    finance = glossary.match_glossary(DB, ambiguous, confirmations={"销售额": "net_sales"})
    operations = glossary.match_glossary(DB, ambiguous, confirmations={"销售额": "gmv"})
    review = save_review(store, sid, ambiguous, finance, fingerprint)
    store.change_review(review, "approved")
    assert not recalled(ambiguous, operations)
    assert "SELECT 1" in recalled(ambiguous, finance)

    no_metric = "查看数据库里各地区的记录"
    context = glossary.match_glossary(DB, no_metric)
    review = save_review(store, sid, no_metric, context, fingerprint)
    store.change_review(review, "approved")
    assert "SELECT 1" in recalled(no_metric)


@pytest.mark.parametrize("question, vector", [
    pytest.param("今日商品销量", [1.0, 0.0], id="weak-bm25-strong-cosine"),
    pytest.param("再查 9 月净销售额", [0.0, 1.0], id="strong-bm25-weak-cosine"),
])
def test_memory_needs_both_raw_score_thresholds(monkeypatch, question, vector):
    saved = "9 月净销售额"
    context = glossary.match_glossary(DB, saved)
    memory = {"review_id": "saved", "question": saved, "sql": "SELECT 1", "metric_ids": {"net_sales"},
              "conditions_fingerprint": session.conditions_fingerprint(saved, context.rules)}
    store = SimpleNamespace(memories=lambda *args: [memory])
    model = SimpleNamespace(embed=lambda texts: [[1.0, 0.0] if text == saved else vector for text in texts])
    monkeypatch.setattr(session, "LocalEmbedder", lambda **kwargs: model)
    assert session.memory_evidence(store, DB, context, "", question, conditions=saved) == ""


def test_approval_deduplicates_normalized_question_and_metric_set(local_app):
    _, path = local_app
    store = state_store()
    sid = store.new_session()
    fingerprint = schema_fingerprint(path)
    question = "9 月销售额"
    finance = glossary.match_glossary(DB, question, confirmations={"销售额": "net_sales"})
    operations = glossary.match_glossary(DB, question, confirmations={"销售额": "gmv"})
    for text, context, sql in (
        (question, finance, "SELECT 1"),
        ("９月销售额", finance, "SELECT 2"),
        (question, operations, "SELECT 3"),
    ):
        store.change_review(save_review(store, sid, text, context, fingerprint, sql=sql), "approved")

    saved = store.memories(DB, finance.version, fingerprint)
    assert {row["metric_ids"]: row["sql"] for row in saved} == {
        frozenset({"net_sales"}): "SELECT 2", frozenset({"gmv"}): "SELECT 3",
    }
    with store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 2
        assert conn.execute("SELECT count(*) FROM reviews WHERE status='approved'").fetchone()[0] == 3


@pytest.mark.parametrize("count", [1, 10, 50])
def test_memory_bm25_gate_is_stable_across_corpus_sizes(local_app, count):
    _, path = local_app
    store = state_store()
    sid = store.new_session()
    fingerprint = schema_fingerprint(path)
    question = "9 月净销售额"
    metric = glossary.match_glossary(DB, question)
    for number in range(count):
        text = question if number == 0 else f"{2000 + number}年9月净销售额"
        store.change_review(save_review(store, sid, text, metric, fingerprint, sql=f"SELECT {number}"), "approved")
    rows = store.memories(DB, metric.version, fingerprint)
    assert len(rows) == count
    assert {row["conditions_fingerprint"] for row in rows} == {
        session.conditions_fingerprint(question, metric.rules),
    }
    index = Retriever()
    index.add(Document(row["review_id"], DB, "memory", row["question"], {}) for row in rows)
    if count > 1:
        assert index.search(question, mode="bm25", k=1)[0].score < session.MEMORY_BM25_MIN
    assert session.memory_evidence(store, DB, metric, fingerprint, question, conditions=question).endswith("SELECT 0")
    # Keep the metric compatible here to exercise the similarity floor directly.
    assert not session.memory_evidence(store, DB, metric, fingerprint, "今日商品销量", conditions=question)


def test_followup_memories_keep_opposite_effective_filters(local_app, monkeypatch):
    application, path = local_app

    def generate(model, question, path, **kwargs):
        value = int("只看测试账号" in question.evidence)
        sql = (f"SELECT amount FROM (SELECT amount, {value} AS is_internal_test FROM figures) "
               f"WHERE is_internal_test = {value}")
        return baseline.Generation(sql, execution=online.execute(path, sql, preview=True), guard_hits=1)

    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    monkeypatch.setattr(online.agent, "generate", generate)

    with TestClient(application) as client:
        def ask(sid, question):
            response = client.post(f"/api/sessions/{sid}/ask", json={"question": question, "db_id": DB})
            return dict(frames(response))["done"]

        sessions = []
        for condition in ("只看测试账号", "剔除测试账号"):
            sid = client.post("/api/sessions").json()["session_id"]
            ask(sid, f"10 月按渠道统计净销售额，{condition}")
            carried = ask(sid, "9 月呢")
            assert condition in carried["evidence"]
            approved = client.post(f"/api/reviews/{carried['review_id']}/approve", headers=REVIEW_HEADERS)
            assert approved.status_code == 200
            sessions.append(sid)

        remembered = ask(sessions[0], "9 月呢")
        assert remembered["evidence"].split("相似的已审核 SQL：\n")[-1].endswith("is_internal_test = 1")
        assert "相似的已审核 SQL" in remembered["evidence"]
        assert "is_internal_test = 0" not in remembered["evidence"]
        other = ask(sessions[1], "9 月呢")
        assert other["evidence"].split("相似的已审核 SQL：\n")[-1].endswith("is_internal_test = 0")
        assert "相似的已审核 SQL" in other["evidence"]
        assert "is_internal_test = 1" not in other["evidence"]

    rows = state_store().memories(DB, remembered["metric_context"]["version"], schema_fingerprint(path))
    assert len(rows) == 2 and {row["question"] for row in rows} == {"9 月呢"}
    assert len({row["conditions_fingerprint"] for row in rows}) == 2


def test_memory_fingerprint_includes_global_rules(local_app):
    _, path = local_app
    store = state_store()
    sid = store.new_session()
    fingerprint = schema_fingerprint(path)
    question = "9 月净销售额"
    with_rules = glossary.match_glossary(DB, question)
    without_rules = glossary.match_glossary(DB, question, rule_conditions="只看测试账号")
    for context, sql in ((with_rules, "SELECT 1"), (without_rules, "SELECT 2")):
        store.change_review(save_review(store, sid, question, context, fingerprint, sql=sql), "approved")

    assert len(store.memories(DB, with_rules.version, fingerprint)) == 2
    evidence = session.memory_evidence(store, DB, with_rules, fingerprint, question, conditions=question)
    assert evidence.endswith("SELECT 1") and "SELECT 2" not in evidence


def test_confirmation_lease_takeover_in_same_app_while_sampler_is_active(local_app, monkeypatch):
    application, _ = local_app
    clock = [1_000.0]
    monkeypatch.setattr(store_module, "time", lambda: clock[0])
    monkeypatch.setenv("VSA_MAX_INFLIGHT", "10")
    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    first_started, second_started, release_first, release_second = (Event() for _ in range(4))

    def generate(model, question, path, **kwargs):
        finance = "[财务口径]" in question.evidence
        (first_started if finance else second_started).set()
        assert (release_first if finance else release_second).wait(15)
        return baseline.Generation("SELECT 1", execution=online.execute(path, "SELECT 1", preview=True))

    monkeypatch.setattr(online.agent, "generate", generate)
    with TestClient(application) as client, ThreadPoolExecutor(max_workers=2) as requests:
        sid = client.post("/api/sessions").json()["session_id"]
        endpoint = f"/api/sessions/{sid}/ask"
        body = {"question": "销售额", "db_id": DB}
        assert dict(frames(client.post(endpoint, json=body)))["metric_context"]["status"] == "conflict"
        old = requests.submit(client.post, endpoint, json=body | {"metric_id": "net_sales"})
        try:
            assert first_started.wait(5)
            clock[0] += store_module.CONFIRMATION_LEASE_SECONDS - 1
            retry = requests.submit(client.post, endpoint, json=body | {"metric_id": "gmv"})
            assert retry.result(timeout=3).status_code == 409
            assert not old.done() and not second_started.is_set()

            clock[0] += 1
            retry = requests.submit(client.post, endpoint, json=body | {"metric_id": "gmv"})
            assert second_started.wait(5) and not old.done()
            release_first.set()
            failed = dict(frames(old.result(timeout=5)))
            assert "error" in failed and "done" not in failed
            assert len(state_store().history(sid)) == 1

            release_second.set()
            completed = dict(frames(retry.result(timeout=5)))
            assert completed["decision"]["decision"] == "answer"
            assert completed["metric_context"]["matched"][0]["id"] == "gmv"
        finally:
            release_first.set()
            release_second.set()
    history = state_store().history(sid)
    assert len(history) == 2 and history[0]["metric_context"]["matched"][0]["id"] == "gmv"


def test_expired_confirmation_can_be_retried_by_another_app(local_app, monkeypatch):
    application, _ = local_app
    clock = [1_000.0]
    monkeypatch.setattr(store_module, "time", lambda: clock[0])
    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))

    def generate(model, question, path, **kwargs):
        return baseline.Generation("SELECT 1", execution=online.execute(path, "SELECT 1", preview=True))

    monkeypatch.setattr(online.agent, "generate", generate)
    body = {"question": "销售额", "db_id": DB}
    with TestClient(application) as client:
        sid = client.post("/api/sessions").json()["session_id"]
        endpoint = f"/api/sessions/{sid}/ask"
        assert dict(frames(client.post(endpoint, json=body)))["metric_context"]["status"] == "conflict"
    store = state_store()
    turn = store.history(sid)[0]["id"]
    abandoned = Audit(sid, DB, decision="answer")
    store.claim_confirmation(sid, turn, abandoned.trace_id)

    with TestClient(app.create_app()) as other:
        clock[0] += store_module.CONFIRMATION_LEASE_SECONDS - 1
        confirmation = body | {"metric_id": "net_sales"}
        assert other.post(endpoint, json=confirmation).status_code == 409
        clock[0] += 1
        original = store.finish_turn

        def check_owner(audit, *args, **kwargs):
            with pytest.raises(ConfirmationConflict):
                original(abandoned, body["question"], None, "", {}, "", confirmation_turn_id=turn)
            store.release_confirmation(abandoned.trace_id)
            return original(audit, *args, **kwargs)

        monkeypatch.setattr(store, "finish_turn", check_owner)
        result = dict(frames(other.post(endpoint, json=confirmation)))
        assert result["metric_context"]["matched"][0]["id"] == "net_sales"
        assert result["decision"]["decision"] == "answer"
    assert len(store.history(sid)) == 2


def test_confirmation_lease_migrates_existing_reservations(tmp_path):
    path = tmp_path / "state.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("""CREATE TABLE pending_confirmations (
                        turn_id INTEGER PRIMARY KEY REFERENCES turns(id), trace_id TEXT NOT NULL UNIQUE)""")
        conn.execute("INSERT INTO pending_confirmations VALUES (1, 'old-reservation')")
    store = Store(path)
    sid = store.new_session()
    context = online.context_payload(glossary.match_glossary(DB, "销售额"))
    store.finish_turn(Audit(sid, DB, decision="needs_review"), "销售额", context, "", {}, "")
    turn = store.history(sid)[0]["id"]
    store.claim_confirmation(sid, turn, "new-reservation")
    with store.connection() as conn:
        row = conn.execute("SELECT trace_id, expires_at FROM pending_confirmations").fetchone()
    assert row["trace_id"] == "new-reservation" and row["expires_at"] > 0


@pytest.mark.parametrize("expired_claim", [False, True])
def test_confirmation_claim_is_atomic_across_apps(local_app, monkeypatch, expired_claim):
    application, _ = local_app
    entered, release = Event(), Event()
    calls = []

    def generate(model, question, path, **kwargs):
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return baseline.Generation("SELECT 1", execution=online.execute(path, "SELECT 1", preview=True))

    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    monkeypatch.setattr(online.agent, "generate", generate)
    with TestClient(application) as client, TestClient(app.create_app()) as other, ThreadPoolExecutor(1) as requests:
        sid = client.post("/api/sessions").json()["session_id"]
        endpoint = f"/api/sessions/{sid}/ask"
        body = {"question": "销售额", "db_id": DB}
        assert dict(frames(client.post(endpoint, json=body)))["metric_context"]["status"] == "conflict"
        if expired_claim:
            store = state_store()
            clock = [1_000.0]
            monkeypatch.setattr(store_module, "time", lambda: clock[0])
            store.claim_confirmation(sid, store.history(sid)[0]["id"], "expired-reservation")
            clock[0] += store_module.CONFIRMATION_LEASE_SECONDS
        first = requests.submit(client.post, endpoint, json=body | {"metric_id": "net_sales"})
        try:
            assert entered.wait(5)
            second = other.post(endpoint, json=body | {"metric_id": "gmv"})
            assert second.status_code == 409
        finally:
            release.set()
        assert dict(frames(first.result(timeout=5)))["metric_context"]["matched"][0]["id"] == "net_sales"
    store = state_store()
    assert len(calls) == 5 and len(store.history(sid)) == 2
    with store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM pending_confirmations").fetchone()[0] == 0


def test_confirmation_rechecks_latest_turn_before_commit(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    sid = store.new_session()
    conflict = glossary.match_glossary(DB, "销售额")
    store.finish_turn(Audit(sid, DB, decision="needs_review"), "销售额", online.context_payload(conflict), "", {}, "")
    prior = store.history(sid)[0]["id"]
    audit = Audit(sid, DB, decision="answer")
    store.claim_confirmation(sid, prior, audit.trace_id)
    store.finish_turn(Audit(sid, DB, decision="answer"), "更新后的问题", None, "", {}, "")
    with pytest.raises(ConfirmationConflict):
        store.finish_turn(audit, "销售额", None, "", {}, "", confirmation_turn_id=prior)
    with pytest.raises(ConfirmationConflict):
        store.claim_confirmation(sid, prior, Audit().trace_id)
    assert store.history(sid)[0]["question"] == "更新后的问题"
    assert len(store.history(sid)) == 2


@pytest.mark.parametrize("existing", [0, 1])
def test_metrics_use_one_snapshot_during_concurrent_insert(local_app, monkeypatch, existing):
    application, _ = local_app
    reader = state_store()
    writer = Store(reader.path)
    if existing:
        writer.write_audit(Audit(decision="answer", samples=4))
    original = reader.connection
    inserted = False

    @contextmanager
    def insert_during_read():
        class Connection:
            def execute(self, sql):
                nonlocal inserted
                result = conn.execute(sql)
                if not inserted:
                    inserted = True
                    writer.write_audit(Audit(decision="answer", samples=2))
                return result

        with original() as conn:
            yield Connection()

    monkeypatch.setattr(reader, "connection", insert_during_read)
    with TestClient(application) as client:
        def summary():
            response = client.get("/api/metrics/summary", headers=REVIEW_HEADERS)
            assert response.status_code == 200
            return response.json()

        before, after = summary(), summary()
    assert inserted and before["requests"] == existing and after["requests"] == existing + 1
    assert after["decision_shares"] == {"answer": 1.0}
    assert after["avg_samples"] == (4 * existing + 2) / (existing + 1)
    if existing:
        assert before["decision_shares"] == {"answer": 1.0} and before["avg_samples"] == 4
    else:
        assert before["decision_shares"] == {} and before["early_stop_saved"] == 0
        assert before["avg_samples"] is None and before["avg_elapsed_s"] is None


def test_global_sample_limit_and_legacy_event_order(local_app, monkeypatch):
    application, _ = local_app
    monkeypatch.setenv("VSA_MAX_INFLIGHT", "2")
    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    lock, peak, active = Lock(), 0, 0

    def generate(model, question, path, **kwargs):
        nonlocal peak, active
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            sleep(0.03)
            sql = "SELECT amount FROM figures"
            return baseline.Generation(sql, execution=online.execute(path, sql, preview=True))
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(online.agent, "generate", generate)
    with TestClient(application) as client, ThreadPoolExecutor(max_workers=3) as requests:
        responses = list(requests.map(lambda n: client.post("/api/ask?online=true", json={
            "question": f"金额查询 {n}", "db_id": DB,
        }), range(3)))
    for response in responses:
        assert event_names(frames(response)) == ["metric_context"] + ["sample_done"] * 5 + [
            "vote", "decision", "done",
        ]
    assert peak == 2 and active == 0


def test_legacy_online_sse_payload_when_early_stop_off(local_app, monkeypatch):
    application, path = local_app
    monkeypatch.setenv("VSA_MAX_INFLIGHT", "1")
    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    run_sample = online.run_sample

    def fixed_seed(model, question, path, seed, number, business, *, stop=None):
        return run_sample(model, question, path, 0, number, business, stop=stop)

    def generate(model, question, path, *, sampling, **kwargs):
        index = sampling["seed"]
        sql = f"SELECT {1 if index < 2 else 2}"
        return baseline.Generation(sql, execution=online.execute(path, sql, preview=True),
                                   guard_hits=int(index == 2), step_limit=index >= 3)

    monkeypatch.setattr(online, "run_sample", fixed_seed)
    monkeypatch.setattr(online.agent, "generate", generate)
    question = "净销售额"
    with TestClient(application) as client:
        actual = frames(client.post("/api/ask?online=true", json={"question": question, "db_id": DB}))
    legacy = [(name, json.loads(json.dumps(payload, default=str))) for name, payload in
              online.online_events(object(), question, DB, path, glossary.match_glossary(DB, question))]
    assert event_names(actual) == event_names(legacy) == ["metric_context"] + ["sample_done"] * 5 + [
        "vote", "decision", "done",
    ]

    def comparable(events):
        samples = sorted((payload for name, payload in events if name == "sample_done"), key=lambda item: item["sample"])
        return [{"event": name, **{key: value for key, value in payload.items()
                                   if key not in {"trace_id", "elapsed_s"}}}
                for name, payload in events if name != "sample_done"] + [
            {key: value for key, value in payload.items() if key != "elapsed_s"} for payload in samples
        ]

    assert comparable(actual) == comparable(legacy)
    assert dict(actual)["decision"] == {
        "decision": "needs_review",
        "reasons": [
            "5 次采样中，胜出组有 2 次结果一致",
            "有效样本不足（3/5）",
            "采样过程中记录了 1 次 JOIN 扇出提醒",
        ],
    }


def test_unmatched_legacy_payload_excludes_session_suggestions(local_app, monkeypatch):
    application, _ = local_app
    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))

    def generate(model, question, path, **kwargs):
        return baseline.Generation("SELECT 1", execution=online.execute(path, "SELECT 1", preview=True))

    monkeypatch.setattr(online.agent, "generate", generate)
    body = {"question": "退款相关的收入表现", "db_id": DB}
    with TestClient(application) as client:
        legacy = dict(frames(client.post("/api/ask?online=true", json=body)))
        sid = client.post("/api/sessions").json()["session_id"]
        scoped = dict(frames(client.post(f"/api/sessions/{sid}/ask", json=body)))
    original = glossary.match_glossary(DB, body["question"])
    assert legacy["metric_context"] == online.asdict(original)
    assert legacy["done"]["metric_context"] == legacy["metric_context"]
    assert scoped["metric_context"] == legacy["metric_context"] | {"suggestions": original.suggestions}
    assert original.suggestions and scoped["done"]["metric_context"] == scoped["metric_context"]


def test_disconnect_cancels_queued_samples_and_next_model_step(local_app, monkeypatch):
    application, _ = local_app
    monkeypatch.setenv("VSA_MAX_INFLIGHT", "1")
    started, release = Event(), Event()
    stop_flags, calls, sent = [], [], []
    run_sample = online.run_sample

    class Model:
        def complete(self, *args, **kwargs):
            calls.append(1)
            started.set()
            assert release.wait(3), "test never released the model call"
            return object()

    def generate(model, *args, **kwargs):
        model.complete()
        pytest.fail("disconnected sample continued into the next step")

    def observe(*args, stop, **kwargs):
        stop_flags.append(stop)
        return run_sample(*args, stop=stop, **kwargs)

    monkeypatch.setattr(app, "connect", lambda config: nullcontext(Model()))
    monkeypatch.setattr(online.agent, "generate", generate)
    monkeypatch.setattr(online, "run_sample", observe)
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
             "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/api/ask",
             "raw_path": b"/api/ask", "query_string": b"online=true", "root_path": "",
             "headers": [(b"content-type", b"application/json")], "server": ("test", 80),
             "client": ("test", 1234)}
    messages = iter([{"type": "http.request", "body": json.dumps({"question": "金额", "db_id": DB}).encode()}])

    async def receive():
        message = next(messages, None)
        if message:
            return message
        assert await asyncio.to_thread(started.wait, 3)
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    async def wait_for_stop():
        while not stop_flags or not stop_flags[0].is_set():
            await asyncio.sleep(0.005)

    async def release_on_cancel():
        try:
            await asyncio.wait_for(wait_for_stop(), timeout=3)
        finally:
            release.set()

    async def run():
        async with application.router.lifespan_context(application):
            await asyncio.gather(application(scope, receive, send), release_on_cancel())

    asyncio.run(run())
    assert calls == [1] and len(stop_flags) == 1
    assert not any(b"sample_done" in message.get("body", b"") for message in sent)
    audit, = state_store().audit(10)
    assert audit["error"] == "disconnected" and audit["samples"] == 0


@pytest.mark.parametrize(("votes", "used", "decision"), [
    ([1, 1, 1, 1, 1], 4, "answer"),
    ([1, 1, 1, 2, 1], 5, "answer"),
    pytest.param([1, 2, 3, 1, 2], 4, "needs_review", id="three-way-tie-continues-to-fourth"),
    pytest.param([1, 2, 3, 2, 2], 5, "needs_review", id="three-way-tie-continues-to-fifth"),
])
def test_online_early_stop_metrics(local_app, monkeypatch, votes, used, decision):
    application, _ = local_app
    monkeypatch.setenv("VSA_EARLY_STOP", "1")
    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    calls = []
    run_sample = online.run_sample

    def sample_with_fixed_seed(model, question, path, seed, number, business, *, stop):
        return run_sample(model, question, path, 0, number, business, stop=stop)

    def generate(model, question, path, *, sampling, **kwargs):
        index = sampling["seed"]
        calls.append(index)
        sql = f"SELECT {votes[index]}"
        return baseline.Generation(sql, execution=online.execute(path, sql, preview=True),
                                   guard_hits=int(index == 4))

    monkeypatch.setattr(online, "run_sample", sample_with_fixed_seed)
    monkeypatch.setattr(online.agent, "generate", generate)
    with TestClient(application) as client:
        request = {"question": "金额", "db_id": DB}
        early_frames = frames(client.post("/api/ask?online=true", json=request))
        assert event_names(early_frames).count("sample_done") == len(calls) == used
        assert sorted(calls) == list(range(used))
        early = dict(early_frames)
        assert early["decision"]["decision"] == decision
        assert early["done"]["early_stop_saved"] == 5 - used
        assert client.get("/api/metrics/summary", headers=REVIEW_HEADERS).json()["early_stop_saved"] == 5 - used

        monkeypatch.setenv("VSA_EARLY_STOP", "0")
        full = dict(frames(client.post("/api/ask?online=true", json=request)))
        assert early["vote"]["selected_sample"] == full["vote"]["selected_sample"]
        assert full["decision"]["decision"] == decision
        threshold_reason = "达到" if decision == "answer" else "未达到"
        assert early["decision"]["reasons"] == [f"胜出组支持票{threshold_reason}放行所需的 4 票"]
        assert early["done"]["guard_hits"] == int(used == 5)
        assert full["done"]["guard_hits"] == 1


def test_early_stop_ties_match_offline_for_out_of_order_completion():
    a, b = frozenset({(1,)}), frozenset({(2,)})
    for results in ([a, b, a, b, None], [None, a, b, a, a], [None] * 5, [a] * 5):
        expected, _ = _vote(results)
        for order in permutations(range(1, 6)):
            seen = {}
            for number in order:
                seen[number] = results[number - 1]
                if online.winner_locked(seen):
                    break
            indices = sorted(seen)
            selected, _ = _vote([seen[i] for i in indices])
            assert indices[selected] == expected + 1


def recorded_rows(sample):
    """Recover the full result set when the saved preview contains every distinct row."""
    summary = sample["execution_summary"]
    for step in reversed(sample["trace"]):
        calls = step.get("assistant", {}).get("tool_calls", [])
        replies = {reply["tool_call_id"]: reply["content"]
                   for reply in step.get("replies", []) if reply["role"] == "tool"}
        for call in calls:
            function = call["function"]
            if call["id"] not in replies or function["name"] not in {"submit_sql", "run_sql"}:
                continue
            try:
                arguments = json.loads(function["arguments"])
            except (ValueError, TypeError):
                continue
            if not isinstance(arguments, dict) or arguments.get("sql") != sample["predicted_sql"]:
                continue
            preview = json.loads(replies[call["id"]])
            if preview.get("row_count") != summary["row_count"]:
                continue
            rows = frozenset(tuple(row) for row in preview["rows"])
            if len(rows) == summary["distinct_row_count"]:
                # BLOBs are stringified by the agent when writing tool responses.
                if not any(isinstance(value, str) and value.startswith(("b'", 'b"'))
                           for row in rows for value in row):
                    return rows
    return None


def replay_vote_keys(path, samples):
    """Reconstruct exact vote groups from Run C's recorded counts and EX.

    For each distinct row count, error-free correct results all share the gold row set.
    Distinct counts, or different EX without scoring errors, prove groups cannot coincide.
    Compare complete recorded row sets where available, then reexecute only unresolved SQL.
    """
    sizes = defaultdict(list)
    keys = [None] * len(samples)
    for index, sample in enumerate(samples):
        if sample["vote_valid"]:
            sizes[sample["execution_summary"]["distinct_row_count"]].append(index)
    for size, indices in sizes.items():
        by_score = defaultdict(list)
        scored = all(samples[index]["error"] is None for index in indices)
        for index in indices:
            by_score[samples[index]["correct"] if scored else None].append(index)
        for correct, members in by_score.items():
            if len(members) == 1 or correct or size == 0:
                for index in members:
                    keys[index] = frozenset({(size, correct)})
                continue
            executions = {}
            for index in members:
                sql = samples[index]["predicted_sql"]
                if sql not in executions:
                    saved = recorded_rows(samples[index])
                    executions[sql] = saved if saved is not None else frozenset(
                        query(path, sql, deadline=monotonic() + 60)
                    )
                    assert len(executions[sql]) == size
                keys[index] = frozenset({(size, correct, executions[sql])})
    return keys


def replay_outcome(row, results, numbers):
    recorded = []
    for number in numbers:
        sample = row["samples"][number - 1]
        generation = baseline.Generation(
            sql=sample["predicted_sql"], error=sample["error"], execution=sample["execution_summary"],
            step_limit=sample["step_limit"], guard_hits=sample["guard_hits"],
        )
        key = results[number - 1]
        if sample["vote_valid"] and sample["execution_summary"]["distinct_row_count"] == 0:
            key = frozenset()
        recorded.append((generation, sample_record(sample, number), key, False))
    events = dict(online.closing_events(recorded, "", row["db_id"], "", perf_counter(), {}, stable_reasons=True))
    return events["vote"]["selected_sample"], events["decision"]


def test_run_c_early_stop_replay():
    recording = ROOT / "runs/steplimit-c/predictions.jsonl"
    root = ROOT / "data"
    if not recording.is_file() or not (root / "databases").is_dir():
        pytest.skip("Run C and its SQLite snapshots are local inputs; constructed sequences cover the lock")
    count = elapsed_used = staged_used = 0
    with recording.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            path = db_path(root, row["db_id"])
            samples = row["samples"]
            results = replay_vote_keys(path, samples)
            winner, size = _vote(results)
            assert (winner + 1, size) == (row["selected_sample"], row["vote_group_size"]), row["id"]
            assert _vote(results[:_earliest_lock(results)])[0] == winner

            numbers = list(range(1, len(samples) + 1))
            full = replay_outcome(row, results, numbers)
            routing = {"support": size, "valid": row["valid_samples"], "total": len(samples)}
            historical = decision(routing, row["rule_reason"], row["guard_hits"])
            assert full[0] == row["selected_sample"], row["id"]
            assert full[1]["decision"] == historical["decision"], row["id"]
            assert full[1] == decision(routing, row["rule_reason"], row["guard_hits"], stable_reasons=True), row["id"]

            order = sorted(numbers, key=lambda number: (samples[number - 1]["elapsed_s"], number))
            initial = len(samples) // 2 + 1
            staged = [number for number in order if number <= initial] + numbers[initial:]
            used = []
            for sequence in (order, staged):
                seen = {}
                for number in sequence:
                    seen[number] = results[number - 1]
                    if len(seen) >= initial and online.decision_locked(seen):
                        break
                assert replay_outcome(row, results, seen) == full, (row["id"], tuple(seen))
                used.append(len(seen))
            elapsed_used += used[0]
            staged_used += used[1]
            count += 1
    assert count == 500
    print("Run C replay: 500/500 selected samples, decisions and reasons match")
    for label, used in (("recorded elapsed-time order", elapsed_used), ("staged online schedule", staged_used)):
        saved = 5 * count - used
        print(f"{label}: {used / count:.3f} samples/question; {saved}/{5 * count} saved ({saved / (5 * count):.2%})")
