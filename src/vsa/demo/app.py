"""Serve the demo and its replay/online SSE endpoints."""

import json
import os
import sqlite3
from contextlib import ExitStack

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .core import DOCS, find_case, load_bundle, load_business_bundle, replay_events
from .online import AskError, ask_events, connect, data_dir, get_path, model_config, online_databases


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    db_id: str = Field(min_length=1)


def stream(events):
    try:
        for name, data in events:
            yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
    except AskError as exc:
        yield f"event: error\ndata: {json.dumps({'message': str(exc)}, ensure_ascii=False)}\n\n"
    except (sqlite3.Error, OSError):
        yield 'event: error\ndata: {"message":"读取本地数据库失败。"}\n\n'


def online_stream(stack, events):
    with stack:
        yield from stream(events)


def create_app(docs=DOCS):
    app = FastAPI(title="可验证问数演示台")

    @app.get("/", response_class=HTMLResponse)
    def page():
        html = (docs / "index.html").read_text(encoding="utf-8")
        return html.replace('name="vsa-api" content=""', 'name="vsa-api" content="."', 1)

    @app.get("/api/cases")
    def cases():
        return load_bundle(docs) | {
            "business_cases": load_business_bundle(docs)["cases"],
            "online_configured": bool(os.environ.get("VSA_VLLM_BASE_URL")),
            "online_databases": online_databases(data_dir()),
        }

    @app.post("/api/ask")
    def ask(request: AskRequest, online: bool = False):
        question = request.question.strip()
        if not question:
            raise HTTPException(422, detail="请输入问题。")
        if online:
            with ExitStack() as stack:
                try:
                    prepared = ask_events(stack, question, request.db_id, data_dir(), path_for=get_path,
                                          configure=model_config, connector=connect, config_first=True)
                except AskError as exc:
                    raise HTTPException(404 if exc.code == "database" else 503, detail=str(exc)) from None
                events = online_stream(stack.pop_all(), prepared)
        else:
            case = find_case(load_bundle(docs), question, request.db_id)
            if case is None:
                case = find_case(load_business_bundle(docs), question, request.db_id)
            if case is None:
                raise HTTPException(404, detail="回放数据包没有这道题。请选择已录制案例。")
            events = stream(replay_events(case))
        return StreamingResponse(events, media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    app.mount("/", StaticFiles(directory=docs), name="demo")
    return app


app = create_app()
