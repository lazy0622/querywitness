import asyncio
import json
import re
import sqlite3
from contextlib import closing
from copy import deepcopy
from unittest.mock import Mock

import httpx
import openai
import pytest

from vsa import baseline
from vsa.agent import _looks_exploratory
from vsa.data import ANNOTATIONS, load_questions
from vsa.demo.core import DOCS, ROOT
from vsa.glossary import GlossaryError, load_glossary, match_glossary, validate_glossary

from test_demo import parse_frames

DB = "cn_ecommerce"
OCTOBER = ("2026-10-01", "2026-11-01")
SEPTEMBER = ("2026-09-01", "2026-10-01")
PAID = """
    SELECT o.* FROM orders o JOIN users u ON u.user_id = o.user_id
    WHERE u.is_internal_test = 0 AND o.paid_at IS NOT NULL
        AND o.order_status IN ('paid', 'shipped', 'completed')
"""
GMV = """
    SELECT channel, SUM(paid_amount) AS cents FROM paid
    WHERE paid_at >= :start AND paid_at < :end GROUP BY channel
"""
NET_SALES = """
    SELECT channel, SUM(cents) AS cents FROM (
        SELECT channel, paid_amount - shipping_fee AS cents FROM paid
        WHERE paid_at >= :start AND paid_at < :end
        UNION ALL
        SELECT p.channel, -r.refund_amount AS cents FROM paid p JOIN refunds r USING (order_id)
        WHERE r.refund_status = 'approved' AND r.refunded_at >= :start AND r.refunded_at < :end
    ) GROUP BY channel
"""
SEPTEMBER_REFUNDS = """
    r.refund_status = 'approved' AND r.refunded_at >= :start AND r.refunded_at < :end
"""

# Human reference queries live only in tests. #3 shows both interpretations side by side.
REFERENCE_SQL = {
    1: f"WITH paid AS ({PAID}) {GMV} ORDER BY channel",
    2: f"WITH paid AS ({PAID}) {NET_SALES} ORDER BY channel",
    3: f"""WITH paid AS ({PAID}), gmv AS ({GMV}), net AS ({NET_SALES}),
               channels AS (SELECT channel FROM gmv UNION SELECT channel FROM net)
           SELECT channel, gmv.cents, net.cents FROM channels
           LEFT JOIN gmv USING (channel) LEFT JOIN net USING (channel) ORDER BY channel""",
    4: f"""WITH paid AS ({PAID}) SELECT SUM(paid_amount) FROM paid p
           WHERE EXISTS (SELECT 1 FROM refunds r WHERE r.order_id = p.order_id AND {SEPTEMBER_REFUNDS})""",
    5: f"""WITH paid AS ({PAID}), ranked AS (
               SELECT *, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY paid_at, order_id) AS n FROM paid
           ), cohort AS (
               SELECT * FROM ranked WHERE n = 1 AND paid_at >= :start AND paid_at < :end
                   AND julianday(paid_at, '+30 days') < julianday('2026-11-01T00:00:00+08:00')
           )
           SELECT f.channel, COUNT(*) AS customers, SUM(EXISTS (
               SELECT 1 FROM paid p WHERE p.user_id = f.user_id
                   AND (p.paid_at, p.order_id) > (f.paid_at, f.order_id)
                   AND julianday(p.paid_at) <= julianday(f.paid_at, '+30 days')
           )) AS repeats, 1.0 * SUM(EXISTS (
               SELECT 1 FROM paid p WHERE p.user_id = f.user_id
                   AND (p.paid_at, p.order_id) > (f.paid_at, f.order_id)
                   AND julianday(p.paid_at) <= julianday(f.paid_at, '+30 days')
           )) / COUNT(*) AS rate
           FROM cohort f GROUP BY f.channel ORDER BY rate DESC, f.channel LIMIT 3""",
    6: f"""WITH paid AS ({PAID}), volume AS (
               SELECT i.product_id, SUM(i.quantity) AS units FROM paid p JOIN order_items i USING (order_id)
               WHERE p.paid_at >= :start AND p.paid_at < :end GROUP BY i.product_id
           ) SELECT p.product_id, p.product_name, COALESCE(v.units, 0) AS quantity FROM products p
           LEFT JOIN volume v USING (product_id) WHERE p.is_active = 1 ORDER BY quantity, p.product_id LIMIT 5""",
    7: f"""WITH paid AS ({PAID}), net AS ({NET_SALES}) SELECT channel, cents FROM net WHERE channel = '直播'""",
}
PERIODS = {
    1: OCTOBER, 2: OCTOBER, 3: OCTOBER, 4: SEPTEMBER, 5: ("2026-07-01", "2026-10-01"),
    6: ("2026-10-02", "2026-11-01"), 7: ("2026-11-01", "2026-12-01"),
}


@pytest.fixture(scope="module")
def business_scripts():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_cn_ecommerce
        import record_business

        return build_cn_ecommerce, record_business
    finally:
        sys.path.pop(0)


@pytest.fixture
def business_db(tmp_path, business_scripts):
    return business_scripts[0].build(tmp_path)


def test_database_reproducible_and_boundaries(tmp_path, business_db, business_scripts):
    raw = business_db.read_bytes()
    assert business_scripts[0].build(tmp_path).read_bytes() == raw
    assert business_scripts[0].build(tmp_path / "other").read_bytes() == raw
    with closing(sqlite3.connect(business_db)) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        for table, foreign_keys in {"users": 0, "products": 0, "orders": 1, "order_items": 2, "refunds": 1}.items():
            assert sum(column[5] > 0 for column in conn.execute(f"PRAGMA table_info({table})")) == 1
            assert len(conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()) == foreign_keys
        assert conn.execute("SELECT COUNT(*), SUM(is_internal_test) FROM users").fetchone() == (300, 10)
        assert conn.execute("SELECT COUNT(*) FROM products").fetchone() == (40,)
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone() == (1000,)
        assert conn.execute("""
            SELECT COUNT(*) FROM (
                SELECT o.order_id FROM orders o LEFT JOIN order_items i USING (order_id)
                GROUP BY o.order_id HAVING COUNT(i.item_id) NOT BETWEEN 1 AND 4 OR SUM(i.item_amount) <> o.goods_amount
            )
        """).fetchone() == (0,)
        assert conn.execute("""
            SELECT COUNT(*) FROM orders WHERE
                (paid_at IS NULL) <> (order_status IN ('pending_pay', 'cancelled'))
                OR paid_amount <> CASE WHEN paid_at IS NULL THEN 0 ELSE goods_amount + shipping_fee END
        """).fetchone() == (0,)
        assert conn.execute("""
            SELECT r.order_id, substr(o.paid_at, 1, 7), substr(r.refunded_at, 1, 7), r.refund_status
            FROM orders o JOIN refunds r USING (order_id) WHERE o.order_id <= 7 ORDER BY r.refund_id
        """).fetchall() == [
            (1, "2026-09", "2026-10", "approved"), (2, "2026-09", "2026-10", "approved"),
            (3, "2026-09", "2026-09", "approved"), (3, "2026-09", "2026-09", "approved"),
            (4, "2026-09", "2026-09", "rejected"), (7, "2026-08", "2026-09", "approved"),
        ]
        assert conn.execute("""
            SELECT COUNT(*) FROM (
                SELECT order_id FROM orders JOIN refunds USING (order_id) WHERE refund_status = 'approved'
                GROUP BY order_id HAVING SUM(refund_amount) > paid_amount
            )
        """).fetchone() == (0,)
        assert conn.execute("""
            SELECT is_internal_test, paid_amount FROM users JOIN orders USING (user_id) WHERE order_id = 5
        """).fetchone() == (1, 1000000)
        assert conn.execute("SELECT order_status, paid_at FROM orders WHERE order_id = 6").fetchone() == (
            "cancelled", None,
        )


def test_reference_sql(business_db):
    with closing(sqlite3.connect(business_db)) as conn:
        results = {i: conn.execute(sql, dict(zip(("start", "end"), PERIODS[i]))).fetchall()
                   for i, sql in REFERENCE_SQL.items()}
        gmv, net = map(dict, (results[1], results[2]))
        assert len(gmv) == len(net) == 3 and all(gmv[channel] > amount for channel, amount in net.items())
        assert results[3] == [(channel, gmv[channel], net[channel]) for channel in gmv]
        expected = conn.execute(f"""
            WITH paid AS ({PAID}) SELECT SUM(paid_amount) FROM paid JOIN refunds r USING (order_id)
            WHERE {SEPTEMBER_REFUNDS}
        """, dict(zip(("start", "end"), SEPTEMBER))).fetchone()[0]
        assert 0 < results[4][0][0] < expected
        assert len(results[5]) == 3 and all(0 < repeats <= customers and rate == repeats / customers
                                            for _, customers, repeats, rate in results[5])
        assert len(results[6]) == 5 and [row[2] for row in results[6]] == sorted(row[2] for row in results[6])
        assert results[7] == []

        # Within the fixed fixture, live has a prior-month refund and zero current payments.
        only_fixed = PAID + " AND o.order_id <= 7"
        assert conn.execute(f"WITH paid AS ({only_fixed}) {NET_SALES} ORDER BY channel",
                            dict(zip(("start", "end"), OCTOBER))).fetchall() == [
            ("直播", -3000), ("自营商城", -1500),
        ]


@pytest.mark.parametrize("field,problem", [
    ("id", "重复指标"), ("aliases", "别名重复映射"), ("ambiguous_terms", "歧义候选"), ("db_id", "db_id"),
])
def test_glossary_validation(field, problem):
    config = deepcopy(load_glossary(DB))
    if field in {"id", "aliases"}:
        config["metrics"][1][field] = config["metrics"][0][field]
    elif field == "ambiguous_terms":
        config[field]["销售额"].append("missing")
    else:
        config[field] = "wrong"
    with pytest.raises(GlossaryError, match=problem):
        validate_glossary(config, DB)


def test_glossary_three_states():
    assert match_glossary("california_schools", "销售额") is None
    assert match_glossary("../glossary/cn_ecommerce", "销售额") is None
    context = match_glossary(DB, "支付 ＧＭＶ 和净 销售额是多少")
    assert context.status == "matched"
    assert {item["id"]: item["term"] for item in context.matched} == {"gmv": "支付GMV", "net_sales": "净销售额"}
    assert "users.is_internal_test = 0" in context.evidence
    for text, metric in [("销售额不扣退款", "gmv"), ("财务营收", "net_sales"), ("业绩扣退", "net_sales")]:
        context = match_glossary(DB, text)
        assert context.status == "matched" and [item["id"] for item in context.matched] == [metric]
    for text in ("销售额是多少", "运营和财务的销售额是多少"):
        context = match_glossary(DB, text)
        assert context.status == "conflict"
        assert [item["id"] for item in context.candidates] == ["gmv", "net_sales"]
    context = match_glossary(DB, "最近表现最差的5款商品是哪些")
    assert context.status == "none" and context.rules and context.evidence
    for word in ("测试账号", "压测"):
        context = match_glossary(DB, "统计" + word + "的支付ＧＭＶ")
        assert context.status == "matched" and not context.rules and "is_internal_test" not in context.evidence
    context = match_glossary(DB, "商品销量、客单价、支付GMV、净销售额、成功退款额和支付订单数")
    assert len(context.matched) == 6 and context.evidence.count("SQL 约束") == 6
    assert context.over_limit and context.blocked
    assert all(metric["sql_hint"] in context.evidence for metric in context.matched)


def test_conflict_and_configuration_error_do_not_connect(business_db, tmp_path, monkeypatch, business_scripts):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from vsa import glossary
    from vsa.demo.app import app

    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("VSA_VLLM_BASE_URL", raising=False)
    connect = Mock(side_effect=AssertionError("business conflict reached the model"))
    monkeypatch.setattr(baseline.ModelConfig, "connect", connect)
    question = business_scripts[1].business_questions()[2]["question"]
    with TestClient(app) as client:
        assert DB in client.get("/api/cases").json()["online_databases"]
        frames = parse_frames(client.post("/api/ask?online=true", json={"db_id": DB, "question": question}))
        assert [name for name, _ in frames] == ["metric_context", "decision", "done"]
        done = frames[-1][1]
        assert done["metric_context"] == frames[0][1]
        assert done["consistency"] == {"support": 0, "valid": 0, "total": 0}
        assert not business_scripts[1].CONFLICT_FIELDS.intersection(done)
        assert "请先确认口径" in done["reasons"][0]

        (tmp_path / f"{DB}.json").write_text("{}", encoding="utf-8")
        monkeypatch.setattr(glossary, "files", lambda package: tmp_path)
        resp = client.post("/api/ask?online=true", json={"db_id": DB, "question": question})
        assert resp.status_code == 503 and "口径配置异常" in resp.json()["detail"]
    connect.assert_not_called()


@pytest.fixture
def fake_client(monkeypatch):
    requests = []
    sql = "SELECT product_id FROM products ORDER BY product_id"

    def respond(request):
        if request.url.path.endswith("/models"):
            requests.append(("models", None))
            return httpx.Response(200, json={"object": "list", "data": []})
        payload = json.loads(request.content)
        requests.append(("chat", payload["messages"][1]["content"]))
        call = {"id": "fake-call", "type": "function", "function": {
            "name": "submit_sql", "arguments": json.dumps({"sql": sql}),
        }}
        return httpx.Response(200, json={
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "message": {"role": "assistant", "content": None, "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })

    def connect(config):
        client = openai.OpenAI(api_key="EMPTY", base_url=config.base_url,
                               http_client=httpx.Client(transport=httpx.MockTransport(respond)))
        return baseline.Model(client, config.name)
    monkeypatch.setenv("VSA_VLLM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setattr(baseline.ModelConfig, "connect", connect)
    return requests


@pytest.mark.parametrize("question,status", [("支付GMV是多少", "matched"), ("商品表现怎样", "none")])
def test_business_sse_evidence_before_steps(business_db, tmp_path, monkeypatch, fake_client, question, status):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from vsa.demo.app import app

    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path))
    with TestClient(app) as client:
        frames = parse_frames(client.post("/api/ask?online=true", json={"db_id": DB, "question": question}))
    assert frames[0][0] == "metric_context" and frames[1][0] == "step"
    context = frames[0][1]
    assert context["status"] == status and frames[-1][1]["metric_context"] == context
    assert len([name for name, _ in frames if name == "sample_done"]) == 5
    assert fake_client[0][0] == "models" and len(fake_client) == 6
    assert all(f"Evidence: {context['evidence']}" in message for _, message in fake_client[1:])


def test_offline_and_online_mcp_business_conflict(business_db, tmp_path, monkeypatch, business_scripts, fake_client):
    pytest.importorskip("mcp")
    from mcp import Client

    from vsa.demo.app import create_app
    from vsa.mcp_server import create_server
    from fastapi.testclient import TestClient

    recorder = business_scripts[1]
    questions = recorder.business_questions()
    docs = tmp_path / "docs"
    (docs / "data").mkdir(parents=True)
    (docs / "data" / "cases.json").write_bytes((DOCS / "data" / "cases.json").read_bytes())
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path))
    body = {"question": questions[2]["question"], "db_id": DB}
    with TestClient(create_app(docs)) as http:
        assert http.get("/api/cases").json()["business_cases"] == []
    bundle = recorder.record(questions, tmp_path, tmp_path / "runs",
                             docs / "data" / "business_cases.json", fixture=True)
    assert not (tmp_path / "runs").exists()
    with TestClient(create_app(docs)) as http:
        frames = parse_frames(http.post("/api/ask", json=body))
        assert [name for name, _ in frames] == ["metric_context", "decision", "done"]
        assert frames[-1][1] == json.loads(json.dumps(bundle["cases"][0]))

    async def check():
        for online in (False, True):
            async with Client(create_server(docs=docs, online=online)) as client:
                resource = (await client.read_resource("vsa://databases")).contents[0]
                assert DB in json.loads(resource.text)["databases"]
                reply = await client.call_tool("ask_data", {"question": body["question"], "database": DB})
                assert not reply.is_error and reply.content[0].text.startswith("[待确认口径]")
                assert "支付 GMV" in reply.content[0].text and "净销售额" in reply.content[0].text
                assert reply.structured_content["metric_context"]["status"] == "conflict"
    asyncio.run(check())
    assert fake_client == []


def test_record_and_public_checks(business_db, tmp_path, business_scripts, fake_client):
    recorder = business_scripts[1]
    questions = recorder.business_questions()
    output = tmp_path / "business_cases.json"
    runs = tmp_path / "runs"
    recorder.record(questions, tmp_path, runs, output)
    raw = output.read_bytes()
    bundle = json.loads(raw)
    recorder.verify(bundle, raw, questions)
    assert len(list(runs.glob("business-*/*.json"))) == 7
    assert [kind for kind, _ in fake_client].count("models") == 5  # questions 3 and 7 stop before the model
    assert [kind for kind, _ in fake_client].count("chat") == 25
    assert len(bundle["cases"]) == 7 and not bundle["fixture"]
    case = bundle["cases"][0]
    assert case["row_count"] == 40 and len(case["rows"]) == 20
    assert case["consistency"] == {"support": 5, "valid": 5, "total": 5}
    assert case["prompt_tokens"] == 50 and case["completion_tokens"] == 25 and case["elapsed_s"] > 0
    assert len(case["timeline"]) == 1 and case["timeline"][0]["tool"] == "submit_sql"

    raw_case = json.loads(next(runs.glob("business-*/business-1.json")).read_bytes())
    assert len(raw_case["timeline"]) == 5
    for step in raw_case["timeline"]:
        step["result"] = {"address": "https://" + "example.test/v1"}
    sanitized = recorder.public_case(raw_case)
    assert "[已脱敏]" in sanitized["timeline"][0]["result"]
    for invalid in (b"x" * 2_000_001, b"SQLite format 3\x00"):
        with pytest.raises(ValueError, match="2 MB"):
            recorder.verify(bundle, invalid, questions)


@pytest.mark.parametrize("question", [
    "新客30天复购率最高的三个渠道是哪些？", "最近表现最差的5款商品是哪些？", "销量前 5 的商品？",
    "显示排名前五的店铺", "查销量最多的二十种商品", "找出退款最少的3个渠道",
])
def test_chinese_ranked_limit(question):
    assert not _looks_exploratory("SELECT channel FROM orders ORDER BY channel LIMIT 3", question)


@pytest.mark.parametrize("question", ["前三季度各渠道的销售额", "首单后30天的复购率", "统计前30天的订单数"])
def test_chinese_time_window_is_not_a_rank(question):
    assert _looks_exploratory("SELECT channel FROM orders ORDER BY channel LIMIT 3", question)


def test_bird_500_ranked_unchanged():
    root = ROOT / "data"
    if not (root / ANNOTATIONS).is_file():
        pytest.skip("Local BIRD Mini-Dev annotations are unavailable")
    original = re.compile(
        r"\b(?:top|bottom|first|last|highest|lowest|largest|smallest|most|least)\s+(?:\d+|"
        r"one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I,
    )
    sql = "SELECT n FROM numbers ORDER BY n LIMIT 3"
    for question in load_questions(root):
        assert _looks_exploratory(sql, question.question) == (original.search(question.question) is None), question.id


def test_online_vote_key_ignores_float_noise_and_treats_null_aggregate_as_empty():
    from vsa.demo.online import vote_key

    assert vote_key([("自营商城", 102540.81)]) == vote_key([("自营商城", 102540.81000000001)])
    assert vote_key([("a", 0.5)]) != vote_key([("a", 0.6)])
    assert vote_key([(None,)]) == frozenset()
    assert vote_key([(None, None)]) == frozenset()
    assert vote_key([(None,), (1,)]) == frozenset({(None,), (1,)})
    assert vote_key([(0.0,)]) == frozenset({(0.0,)})


def test_bird_online_vote_keeps_exact_grouping(monkeypatch):
    """Review round 1: float rounding and NULL handling must not reach BIRD databases."""
    from vsa.demo import online

    monkeypatch.setattr(online, "execute", lambda *args, **kwargs: [(0.0000001,)])
    generation = Mock(sql="SELECT 1", step_limit=False, error=None, execution={}, timed_out=False,
                      forced_submit=False, guard_hits=0, usage=Mock())
    monkeypatch.setattr(online.agent, "generate", lambda *args, **kwargs: generation)
    monkeypatch.setattr(online, "asdict", lambda usage: {"prompt_tokens": 0, "completion_tokens": 0})
    _, _, bird_rows, _ = online.run_sample(None, None, None, 1, 1)
    _, _, business_rows, _ = online.run_sample(None, None, None, 1, 1, True)
    assert bird_rows == frozenset({(0.0000001,)})
    assert business_rows == frozenset({(0.0,)})


def test_disambiguator_inside_an_alias_does_not_resolve_another_term():
    from vsa.glossary import match_glossary

    both = match_glossary("cn_ecommerce", "2026年10月各渠道的净销售额和销售额分别是多少？")
    assert both.status == "conflict" and both.blocked
    assert match_glossary("cn_ecommerce", "2026年10月财务口径的销售额是多少？").status == "matched"


def test_questions_outside_data_coverage_stop_before_the_model():
    from vsa.glossary import match_glossary

    november = match_glossary("cn_ecommerce", "2026年11月直播渠道的净销售额是多少？")
    assert november.out_of_range == ["2026年11月"] and november.blocked
    assert not match_glossary("cn_ecommerce", "2026年第三季度新客30天复购率最高的三个渠道是哪些？").blocked
    assert match_glossary("cn_ecommerce", "2026年第四季度的支付GMV").out_of_range == ["2026年第四季度"]
    assert not match_glossary("cn_ecommerce", "最近表现最差的5款商品是哪些？").blocked


def test_chinese_time_range_with_measure_word_is_not_a_ranking():
    import sqlglot
    from vsa.agent import _looks_exploratory

    statement = "SELECT channel FROM orders LIMIT 3"
    assert _looks_exploratory(statement, "前3个季度的支付GMV按渠道是多少？")
    assert not _looks_exploratory(statement, "支付GMV排名前3个的渠道是哪些？")


def test_review_round_2_glossary_cases():
    from vsa.demo.online import vote_key
    from vsa.glossary import match_glossary

    spaced = match_glossary("cn_ecommerce", "2026 年 11 月直播渠道的净销售额是多少？")
    assert spaced.out_of_range == ["2026年11月"] and spaced.blocked
    assert match_glossary("cn_ecommerce", "２０２６年１１月的支付GMV").blocked
    # A qualifier next to one metric must not choose the口径 of a separate ambiguous term.
    assert match_glossary("cn_ecommerce", "2026年10月的净销售额（扣退款）和营收分别是多少？").status == "conflict"
    explicit = match_glossary("cn_ecommerce", "2026年10月各渠道的销售额（GMV）是多少？")
    assert explicit.status == "matched" and [m["id"] for m in explicit.matched] == ["gmv"]
    assert vote_key([(None,), (None,)]) == frozenset({(None,)})


def test_review_round_3_glossary_cases():
    from vsa.glossary import match_glossary

    def status(question):
        return match_glossary("cn_ecommerce", question).status

    # A connector inside parentheses keeps the qualifier with the metric before it.
    assert status("2026年10月对比净销售额（扣退款和不含运费）与营收") == "conflict"
    assert status("2026年10月净销售额/营收各是多少") == "conflict"
    assert status("2026年10月的净销售额？营收呢") == "conflict"
    # Qualifiers in each metric's own clause resolve it; leading qualifiers carry to the next metric.
    both = match_glossary("cn_ecommerce", "2026年10月运营口径的销售额和财务口径的营收分别是多少")
    assert both.status == "matched" and sorted(m["id"] for m in both.matched) == ["gmv", "net_sales"]
    assert status("2026年10月运营和财务的销售额是多少") == "conflict"
    assert status("2026年10月销售额是多少，按财务口径") == "matched"

    def out(question):
        return match_glossary("cn_ecommerce", question).out_of_range

    assert out("2026年10月至11月，各渠道净销售额是多少？") == ["2026年10月至11月"]
    assert out("2026年9月到10月的支付GMV") == []
    assert out("2026年第三季度至第四季度的支付GMV") == ["2026年第三季度至第四季度"]
    assert out("11月直播渠道的净销售额") == ["11月"]
    assert out("10月直播渠道的净销售额") == []
