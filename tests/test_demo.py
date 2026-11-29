import asyncio
import json
import runpy
import sqlite3
from contextlib import nullcontext

import pytest

from vsa.demo.core import DOCS, ROOT, load_bundle

export = runpy.run_path(str(ROOT / "scripts" / "export_demo.py"))


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


def test_public_bundle(bundle):
    raw = (DOCS / "data" / "cases.json").read_bytes()
    export["scan_bundle"](bundle, raw)
    data = DOCS / "data"
    business = data / "business_cases.json"
    assert set(data.rglob("*")) - {business} == {data / "cases.json"}
    if business.exists():
        business_raw = business.read_bytes()
        if business_raw.strip():
            export["scan_bundle"](json.loads(business_raw), business_raw)
    assert 6 <= len(bundle["cases"]) <= 8
    assert any(case["consistency"]["support"] == 5 and case["correct"] is False
               for case in bundle["cases"])
    for case in bundle["cases"]:
        assert len(case["samples"]) == 5
        assert len(case["rows"]) <= 20
        assert sum(group["support"] for group in case["groups"]) == case["consistency"]["valid"]
        for step in case["timeline"]:
            assert len(step["arguments"]) <= 481 and len(step["result"]) <= 561


@pytest.mark.parametrize("private", [
    r"C:\Users\testuser\private.sqlite", "/home/testuser/private.sqlite",
    'password="example-secret"', "username=test-user", "sk-" + "fake_1234567890",
    "ops@example.org", "http://127.0.0.1:8000/v1",
])
def test_scan_rejects_private_strings(private):
    with pytest.raises(ValueError, match="path, user identifier, or credential"):
        export["scan_bundle"]({"value": private}, json.dumps(private).encode())
    assert export["redact"](private, 1000) == "[已脱敏]"


def local_db(root):
    path = root / "databases" / "sample" / "sample.sqlite"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE numbers (n INTEGER)")
        conn.executemany("INSERT INTO numbers VALUES (?)", [(n,) for n in range(25)])
    return path


def test_export_replays_full_result_vote(tmp_path):
    from vsa.data import Question

    local_db(tmp_path)
    base = {"vote_valid": True, "step_limit": False, "guard_hits": 0, "prompt_tokens": 1,
            "completion_tokens": 2, "elapsed_s": 0.01}
    sql = "SELECT n FROM numbers ORDER BY n"
    samples = [
        base | {"predicted_sql": candidate}
        for candidate in (sql, "SELECT n FROM numbers ORDER BY n DESC",
                          "SELECT n FROM numbers WHERE n < 24", "SELECT n FROM numbers WHERE n < 0")
    ]
    samples.append(base | {"predicted_sql": None, "vote_valid": False, "step_limit": True})
    row = base | {
        "samples": samples, "selected_sample": 1, "trace": [], "predicted_sql": sql,
        "consistency": 0.4, "rule_reason": None, "correct": True,
    }
    case = export["export_case"](Question(72, "sample", "Numbers?", "", "", "simple"), row, tmp_path)
    assert case["row_count"] == 25 and case["rows"] == [(n,) for n in range(20)]
    assert [group["support"] for group in case["groups"]] == [2, 1, 1]
    assert case["groups"][2]["empty"]
    assert [sample["group_id"] for sample in case["samples"]] == [1, 1, 2, 3, None]
    assert case["decision"] == "needs_review"


def parse_frames(response):
    return [(event.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
            for event, data in (frame.splitlines() for frame in response.text.strip().split("\n\n"))]


def test_replay_sse_order_and_online_unavailable(bundle, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from vsa.demo.app import app

    monkeypatch.delenv("VSA_VLLM_BASE_URL", raising=False)
    case = next(case for case in bundle["cases"] if case["id"] == 53)
    request = {key: case[key] for key in ("question", "db_id")}
    with TestClient(app) as client:
        assert 'name="vsa-api" content="."' in client.get("/").text
        assert client.get("/api/cases").json()["cases"] == bundle["cases"]
        response = client.post("/api/ask", json=request)
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = parse_frames(response)
        assert frames[:len(case["timeline"])] == [("step", step) for step in case["timeline"]]
        assert [payload for name, payload in frames if name == "sample_done"] == case["samples"]
        assert [name for name, _ in frames] == (
            ["step"] * len(case["timeline"]) + ["sample_done"] * 5 + ["vote", "decision", "done"]
        )
        assert frames[-1][1]["sql"] == case["sql"]
        assert frames[-1][1]["correct"] == case["correct"]
        assert frames[-3][1]["consistency"] == case["consistency"]
        assert client.post("/api/ask", json=request | {"question": "unrecorded"}).status_code == 404
        unavailable = client.post("/api/ask?online=true", json=request)
        assert unavailable.status_code == 503 and "在线模式不可用" in unavailable.json()["detail"]


def test_online_sse_reuses_read_only_vote(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from vsa import baseline
    from vsa.demo import app, online

    local_db(tmp_path)
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VSA_VLLM_BASE_URL", "http://127.0.0.1:1/v1")
    sql = "SELECT n FROM numbers ORDER BY n"
    seeds = []

    def generate(model, question, path, *, sampling, agent_options):
        assert agent_options == online.OPTIONS
        assert question.question == "Numbers?"
        seeds.append(sampling["seed"])
        return baseline.Generation(sql, execution=online.execute(path, sql, preview=True))

    monkeypatch.setattr(app, "connect", lambda config: nullcontext(object()))
    monkeypatch.setattr(online.agent, "generate", generate)
    with TestClient(app.app) as client:
        response = client.post("/api/ask?online=true", json={"question": "Numbers?", "db_id": "sample"})
    frames = parse_frames(response)
    assert len(set(seeds)) == 5
    assert [name for name, _ in frames] == ["sample_done"] * 5 + ["vote", "decision", "done"]
    assert frames[-3][1]["consistency"] == {"total": 5, "valid": 5, "support": 5}
    assert frames[-2][1]["decision"] == "answer"
    assert len(frames[-1][1]["rows"]) == 20 and "correct" not in frames[-1][1]


def test_mcp_sdk_memory_client(bundle):
    pytest.importorskip("mcp")
    from mcp import Client

    from vsa.mcp_server import create_server

    async def check():
        case = next(case for case in bundle["cases"] if case["consistency"]["support"] == 2)
        request = {"question": case["question"], "database": case["db_id"]}
        async with Client(create_server(online=False)) as client:
            tools = (await client.list_tools()).tools
            assert [(tool.name, tool.annotations.read_only_hint) for tool in tools] == [("ask_data", True)]
            resource = (await client.read_resource("vsa://databases")).contents[0]
            assert case["db_id"] in json.loads(resource.text)["databases"]
            reply = await client.call_tool("ask_data", request)
            assert not reply.is_error
            assert reply.content[0].text.startswith("[待人工复核]")
            assert "候选执行结果" in reply.content[0].text
            keys = ("decision", "columns", "rows", "sql", "consistency", "reasons", "trace_id")
            assert reply.structured_content == {key: case[key] for key in keys}
            missing = await client.call_tool("ask_data", request | {"question": "unrecorded"})
            assert not missing.is_error and "没有这道题" in missing.content[0].text
            unknown = await client.call_tool("ask_data", request | {"database": "unknown"})
            assert unknown.is_error and "数据库不存在" in unknown.content[0].text

    asyncio.run(check())

@pytest.mark.parametrize("sql", [
    "WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n < 10001) SELECT n FROM seq",
    "SELECT zeroblob(3000000) FROM numbers WHERE n < 3",
    "SELECT zeroblob(8388609)",
])
def test_online_large_results_are_invalid_and_require_review(tmp_path, monkeypatch, sql):
    from vsa import agent, baseline
    from vsa.data import ResultTooLarge
    from vsa.demo import online

    path = local_db(tmp_path)
    assert online.execute(path, sql)
    with pytest.raises(ResultTooLarge, match="结果过大"):
        online.execute(path, sql, limits=online.RESULT_LIMITS)
    assert agent.preview(path, sql, False, limits=online.RESULT_LIMITS) == {"error": "结果过大"}

    def generate(model, question, path, *, sampling, agent_options):
        return baseline.Generation(sql)

    monkeypatch.setattr(online.agent, "generate", generate)
    frames = list(online.online_events(object(), "Numbers?", "sample", path))
    samples = [sample for name, sample in frames if name == "sample_done"]
    assert len(samples) == 5
    assert all(not sample["valid"] and sample["invalid_reason"] == "结果过大" for sample in samples)
    assert frames[-3][1]["consistency"] == {"total": 5, "valid": 0, "support": 0}
    assert frames[-2][1]["decision"] == "needs_review"
    assert "选中样本结果过大" in frames[-2][1]["reasons"]
    assert frames[-1][1]["rows"] == []


def test_mcp_online_all_timeouts_return_error(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from mcp import Client

    from vsa import baseline, mcp_server
    from vsa.data import QUERY_TIMEOUT
    from vsa.demo import online

    path = local_db(tmp_path)

    def generate(*args, **kwargs):
        return baseline.Generation(error=QUERY_TIMEOUT, timed_out=True, forced_submit=True)

    monkeypatch.setattr(online.agent, "generate", generate)
    monkeypatch.setattr(mcp_server, "get_path", lambda root, database: path)
    monkeypatch.setattr(mcp_server, "model_config", object)
    monkeypatch.setattr(mcp_server, "connect", lambda config: nullcontext(object()))

    async def check():
        async with Client(mcp_server.create_server(online=True)) as client:
            reply = await client.call_tool("ask_data", {"question": "Numbers?", "database": "sample"})
            assert reply.is_error and "超时" in reply.content[0].text

    asyncio.run(check())
