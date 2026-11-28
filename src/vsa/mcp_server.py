"""Expose one read-only SQL question tool over MCP stdio."""

import json
import os
import sqlite3
from pathlib import Path
from uuid import uuid4

import anyio
from mcp import types
from mcp.server import MCPServer

from .demo.core import DOCS, find_case, load_bundle
from .demo.online import AskError, connect, data_dir, get_path, model_config, online_databases, online_events


def reply(case):
    body = {key: case[key] for key in (
        "decision", "columns", "rows", "sql", "consistency", "reasons", "trace_id",
    )}
    review = body["decision"] == "needs_review"
    lines = [
        ("[待人工复核] " if review else "直接返回。") + "；".join(body["reasons"]),
    ]
    groups = case.get("groups", [])
    if review and groups:
        lines.append("候选执行结果（每组最多展示前 3 行）：")
        for group in sorted(groups, key=lambda group: -group["support"]):
            sample = case["samples"][group["samples"][0] - 1]
            lines.append(f"结果组 {group['id']}（{group['support']} 票 / {group['row_count']} 行）"
                         f" {json.dumps([group['columns'], group['rows'][:3]], ensure_ascii=False, default=str)}"
                         f"\nSQL: {sample['sql']}")
    elif body["columns"]:
        lines.append("结果预览 " + json.dumps([body["columns"], body["rows"][:3]],
                                             ensure_ascii=False, default=str))
    return types.CallToolResult(
        content=[types.TextContent(type="text", text="\n".join(lines))],
        structured_content=json.loads(json.dumps(body, default=str)),
    )


def live_case(question, database):
    path = get_path(data_dir(), database)
    case = {"samples": []}
    try:
        with connect(model_config()) as model:
            for name, payload in online_events(model, question, database, path):
                if name == "sample_done":
                    case["samples"].append(payload)
                elif name != "step":
                    case.update(payload)
    except (sqlite3.Error, OSError):
        raise AskError("execution_error", "读取本地数据库失败。") from None
    case["samples"].sort(key=lambda sample: sample["sample"])
    return case


def create_server(*, docs: Path = DOCS, online: bool | None = None):
    use_online = bool(os.environ.get("VSA_VLLM_BASE_URL")) if online is None else online
    server = MCPServer("verifiable-sql-agent")

    @server.resource("vsa://databases", name="databases", mime_type="application/json")
    def databases() -> str:
        names = (online_databases(data_dir()) if use_online else
                 sorted({case["db_id"] for case in load_bundle(docs)["cases"]}))
        return json.dumps({"databases": names}, ensure_ascii=False)

    @server.tool(annotations=types.ToolAnnotations(read_only_hint=True))
    async def ask_data(question: str, database: str) -> types.CallToolResult:
        """Query one SQLite database using the five-sample result consensus."""
        try:
            if use_online:
                if not question.strip():
                    raise AskError("question", "请输入问题。")
                case = await anyio.to_thread.run_sync(live_case, question.strip(), database)
            else:
                bundle = load_bundle(docs)
                if database not in bundle["benchmark_databases"]:
                    raise AskError("database", "数据库不存在。请查阅 vsa://databases。")
                case = find_case(bundle, question, database)
                if case is None:
                    raise AskError("unrecorded", "回放数据包没有这道题。请选择已录制案例。")
        except AskError as exc:
            if exc.code in {"database", "timeout"}:
                return types.CallToolResult(
                    is_error=True, content=[types.TextContent(type="text", text=str(exc))],
                )
            case = {
                "decision": "needs_review", "columns": [], "rows": [], "sql": None,
                "consistency": {"support": 0, "valid": 0, "total": 0}, "reasons": [str(exc)],
                "trace_id": uuid4().hex,
            }
        return reply(case)

    return server


if __name__ == "__main__":
    create_server().run()
