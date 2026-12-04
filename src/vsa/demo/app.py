"""Serve the demo and its replay/online SSE endpoints."""

import asyncio
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, aclosing, asynccontextmanager
from hmac import compare_digest
from weakref import WeakValueDictionary

from anyio import CancelScope, create_task_group
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ..glossary import GlossaryError
from .core import DOCS, find_case, load_bundle, load_business_bundle, replay_events
from .online import (
    AskError, connect, context_for, context_payload, data_dir, get_path, model_config, online_async_events,
    online_databases, prepare_ask,
)
from .session import MetricSelectionError, memory_evidence, prepare_question
from .store import Audit, ConfirmationConflict, ReviewConflict, schema_fingerprint, state_store


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    db_id: str = Field(min_length=1)


class SessionAskRequest(AskRequest):
    metric_id: str | None = None


def require_reviewer(request: Request):
    expected = os.environ.get("VSA_REVIEWER_TOKEN")
    if not expected:
        raise HTTPException(403, detail="服务端未配置审核人令牌。")
    supplied = request.headers.getlist("X-Reviewer-Token")
    if len(supplied) != 1 or not compare_digest(supplied[0].encode("latin-1"), expected.encode("utf-8")):
        raise HTTPException(403, detail="需要有效的审核人令牌。")


def frame(name, data):
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


class AskStream(StreamingResponse):
    """Listen for disconnects even while no sample has produced an SSE frame."""

    def __init__(self, events, finish):
        super().__init__(events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        self.finish = finish

    async def __call__(self, scope, receive, send):
        try:
            async with create_task_group() as group:
                async def send_events():
                    try:
                        await self.stream_response(send)
                    except OSError:
                        pass
                    finally:
                        group.cancel_scope.cancel()

                group.start_soon(send_events)
                await self.listen_for_disconnect(receive)
                group.cancel_scope.cancel()
        finally:
            with CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.finish()


@asynccontextmanager
async def lifespan(app):
    with ThreadPoolExecutor(max_workers=int(os.environ.get("VSA_MAX_INFLIGHT", "5"))) as pool:
        app.state.samples = pool
        yield


def replay_case(docs, question, db_id):
    case = find_case(load_bundle(docs), question, db_id)
    if case is None:
        case = find_case(load_business_bundle(docs), question, db_id)
    if case is None:
        raise HTTPException(404, detail="回放数据包没有这道题。请选择已录制案例。")
    return case


async def replay(case):
    for event in replay_events(case):
        yield event


def create_app(docs=DOCS):
    app = FastAPI(title="可验证问数演示台", lifespan=lifespan)
    session_locks = WeakValueDictionary()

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
            "reviewer_enabled": bool(os.environ.get("VSA_REVIEWER_TOKEN")),
        }

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        route = request.scope.get("route")
        if getattr(route, "name", None) in {"ask", "session_ask"}:
            body = exc.body if isinstance(exc.body, dict) else {}
            db_id = body.get("db_id") if isinstance(body.get("db_id"), str) else None
            audit = Audit(request.path_params.get("session_id"), db_id, error="validation")
            await run_in_threadpool(lambda: state_store().write_audit(audit))
        return await request_validation_exception_handler(request, exc)

    async def serve_ask(request, online, session_id=None):
        audit = Audit(session_id, request.db_id)
        store = await run_in_threadpool(state_store)
        stack = ExitStack()
        session_lock = None
        confirmation_turn_id = None
        question = request.question.strip()
        context = None
        stored_context = None
        conditions = fingerprint = evidence = ""
        completed = False

        def prepare():
            nonlocal question, context, stored_context, conditions, fingerprint, evidence, confirmation_turn_id
            if not online:
                return replay(replay_case(docs, question, request.db_id))
            if session_id is None:
                context = context_for(request.db_id, question)
            else:
                history = store.history(session_id)
                saved = prepare_question(question, request.db_id, request.metric_id, history)
                if request.metric_id is not None:
                    turn_id = history[0]["id"]
                    store.claim_confirmation(session_id, turn_id, audit.trace_id)
                    confirmation_turn_id = turn_id
                question, context, conditions = saved.question, saved.context, saved.conditions
                stored_context = context_payload(context) if context else None
                if saved.confirmations:
                    stored_context["confirmations"] = saved.confirmations
                evidence = saved.history_evidence
            model, path = prepare_ask(stack, request.db_id, data_dir(), context, path_for=get_path,
                                      configure=model_config, connector=connect, config_first=session_id is None)
            if session_id is not None and not (context and context.blocked):
                fingerprint = schema_fingerprint(path)
                memory = memory_evidence(store, request.db_id, context, fingerprint, question, conditions=conditions)
                evidence = "\n".join(item for item in (evidence, memory) if item)
            return online_async_events(app.state.samples, model, question, request.db_id, path, context,
                                       audit, extra_evidence=evidence, include_suggestions=session_id is not None)

        async def finish():
            try:
                try:
                    await run_in_threadpool(stack.close)
                finally:
                    if not completed:
                        if confirmation_turn_id is not None:
                            await run_in_threadpool(store.release_confirmation, audit.trace_id)
                        audit.error = audit.error or "disconnected"
                        await run_in_threadpool(store.write_audit, audit)
            finally:
                if session_lock is not None:
                    session_lock.release()

        try:
            if not question:
                raise HTTPException(422, detail="请输入问题。")
            # Confirmations rely on the SQLite lease so a slow sampler cannot block a takeover.
            if session_id is not None and request.metric_id is None:
                lock = session_locks.get(session_id)
                if lock is None:
                    lock = session_locks[session_id] = asyncio.Lock()
                await lock.acquire()
                session_lock = lock
            prepared = await run_in_threadpool(prepare)
        except BaseException as exc:
            if isinstance(exc, AskError):
                error = HTTPException(404 if exc.code == "database" else 503, detail=str(exc))
                audit.error = exc.code
            elif isinstance(exc, ConfirmationConflict):
                error = HTTPException(409, detail="上一轮已变更或正在确认，请刷新后重试。")
                audit.error = "confirmation_conflict"
            elif isinstance(exc, MetricSelectionError):
                error = HTTPException(422, detail=str(exc))
                audit.error = "metric_id"
            elif isinstance(exc, KeyError):
                error = HTTPException(404, detail="会话不存在。")
                audit.error = "session"
            elif isinstance(exc, GlossaryError):
                error = HTTPException(503, detail="口径配置异常。")
                audit.error = "glossary"
            elif isinstance(exc, HTTPException):
                error = exc
                audit.error = "validation" if exc.status_code == 422 else "case"
            elif isinstance(exc, (sqlite3.Error, OSError)):
                error = HTTPException(503, detail="读取本地数据库失败。")
                audit.error = "database"
            else:
                error = exc
                audit.error = "disconnected" if isinstance(exc, asyncio.CancelledError) else "internal"
            with CancelScope(shield=True):
                await finish()
            raise error from None

        async def events():
            nonlocal completed
            outcome = {}
            try:
                async with aclosing(prepared):
                    async for name, data in prepared:
                        if not online and name == "sample_done":
                            audit.samples += 1
                        if name == "vote":
                            outcome["consistency"] = data["consistency"]
                        if name == "decision":
                            audit.decision = data["decision"]
                            outcome["reasons"] = data["reasons"]
                        if name == "done":
                            with CancelScope(shield=True):
                                if session_id is None:
                                    await run_in_threadpool(store.write_audit, audit)
                                else:
                                    review_id = await run_in_threadpool(store.finish_turn, audit, question,
                                                                        stored_context, conditions,
                                                                        outcome | data, fingerprint,
                                                                        confirmation_turn_id=confirmation_turn_id)
                                    model_evidence = "\n".join(item for item in
                                                               (context.evidence if context else "", evidence) if item)
                                    data = data | {"evidence": model_evidence}
                                    if review_id:
                                        data["review_id"] = review_id
                                completed = True
                        yield frame(name, data)
            except ConfirmationConflict:
                audit.decision = None
                audit.error = "confirmation_conflict"
                yield frame("error", {"message": "上一轮已变更，请重新确认口径。"})
            except AskError as exc:
                audit.error = exc.code
                yield frame("error", {"message": str(exc)})
            except (sqlite3.Error, OSError):
                audit.error = "database"
                yield frame("error", {"message": "读取本地数据库失败。"})
            except Exception:
                audit.error = "internal"
                raise

        return AskStream(events(), finish)

    @app.post("/api/ask")
    async def ask(request: AskRequest, online: bool = False):
        return await serve_ask(request, online)

    @app.post("/api/sessions")
    def new_session():
        return {"session_id": state_store().new_session()}

    @app.post("/api/sessions/{session_id}/ask")
    async def session_ask(session_id: str, request: SessionAskRequest):
        return await serve_ask(request, True, session_id)

    def review(review_id, status):
        try:
            state_store().change_review(review_id, status)
        except KeyError:
            raise HTTPException(404, detail="复核项不存在。") from None
        except ReviewConflict:
            raise HTTPException(409, detail="该复核项已处理。") from None
        return {"review_id": review_id, "status": status}

    @app.post("/api/reviews/{review_id}/approve", dependencies=[Depends(require_reviewer)])
    def approve(review_id: str):
        return review(review_id, "approved")

    @app.post("/api/reviews/{review_id}/reject", dependencies=[Depends(require_reviewer)])
    def reject(review_id: str):
        return review(review_id, "rejected")

    @app.get("/api/audit", dependencies=[Depends(require_reviewer)])
    def audit(limit: int = Query(default=50, ge=1, le=1000)):
        return state_store().audit(limit)

    @app.get("/api/metrics/summary", dependencies=[Depends(require_reviewer)])
    def metrics():
        return state_store().metrics()

    app.mount("/", StaticFiles(directory=docs), name="demo")
    return app


app = create_app()
