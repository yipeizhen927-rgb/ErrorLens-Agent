"""Local, single-worker FastAPI host for the V8 graph."""

import csv
import json
import os
import sqlite3
import threading
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from langchain.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from analysis_tools import csv_reader, dataset_spec, inspect_snapshot
from clarification import describe_gaps
from html_generator import generate_html
from report_schema import conclusion
from llm_model import DeepSeekAgent, create_client
from workflow import BUSINESS_TOOLS, compile_graph

ROOT = Path(__file__).resolve().parent
LIMIT = 5 * 1024 * 1024


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    version: str


class Answer(BaseModel):
    interrupt_id: str
    choices: list[str] = Field(max_length=16)
    extra: str = Field(default="", max_length=12000)


def upload_spec(name, blob):
    spec = dataset_spec(name)
    try:
        fields = csv_reader(blob).fieldnames or []
    except (UnicodeError, csv.Error):
        return spec
    # Prefer configured columns, then accept the canonical V8 names.
    return replace(
        spec,
        **{
            key + "_col": key
            for key in ("actual", "predicted")
            if getattr(spec, key + "_col") not in fields and key in fields
        },
    )


def report_available(values):
    result = values.get("result") or {}
    return result.get("report") and (not values.get("failure") or values.get("sufficient"))


def create_app(directory=None, model=None):
    store = Path(directory or os.environ.get("ERRORLENS_STATE_DIR", ROOT / ".runtime"))
    store.mkdir(parents=True, exist_ok=True)
    dbpath = store / "sessions.sqlite"
    connection = sqlite3.connect(store / "checkpoints.sqlite", check_same_thread=False)
    saver = SqliteSaver(connection)
    saver.setup()
    locks = {}
    guard = threading.Lock()

    @contextmanager
    def database():
        db = sqlite3.connect(dbpath, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    with database() as db:
        db.executescript("""
          CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, filename TEXT, attachment BLOB,
            updated TEXT DEFAULT CURRENT_TIMESTAMP);
          CREATE TABLE IF NOT EXISTS history (
            thread TEXT, version TEXT, messages TEXT, PRIMARY KEY(thread, version));
          CREATE TABLE IF NOT EXISTS reports (
            thread TEXT, version TEXT, html TEXT, PRIMARY KEY(thread, version));
        """)

    @asynccontextmanager
    async def lifespan(app):
        yield
        connection.close()

    app = FastAPI(title="ErrorLens V10", lifespan=lifespan)

    def session(tid):
        with database() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (tid,)).fetchone()
        if row is None:
            raise HTTPException(404, "会话不存在。")
        return row

    def lock(tid):
        with guard:
            return locks.setdefault(tid, threading.Lock())

    @contextmanager
    def editing(tid):
        session(tid)
        gate = lock(tid)
        if not gate.acquire(blocking=False):
            raise HTTPException(409, "分析正在进行，请等待。")
        try:
            yield
        finally:
            gate.release()

    def graph(row):
        nonlocal model
        if model is None:
            with guard:
                if model is None:
                    model = DeepSeekAgent(create_client(), BUSINESS_TOOLS)
        name = row["filename"] or "simulated_pv.csv"
        spec = upload_spec(name, row["attachment"] or b"")
        return compile_graph(
            model,
            BUSINESS_TOOLS,
            None,
            spec,
            saver,
            snapshot=row["attachment"],
            web=True,
        )

    def config(tid):
        return {"configurable": {"thread_id": tid}}

    def present(row, snapshot):
        values = snapshot.values
        version = snapshot.config["configurable"].get("checkpoint_id", "")
        pending = next((i for t in snapshot.tasks for i in t.interrupts), None)
        card = dict(pending.value, id=pending.id) if pending else None
        if (
            card
            and card["kind"] == "clarify"
            and card["precheck"]["dataset_status"] != "ready"
        ):
            card["question"] = (
                describe_gaps(card["precheck"])
                + "。请修正 CSV 或字段映射，再新建分析并上传文件。"
            )
            card["options"] = []
        messages = []
        for m in values.get("messages", []):
            if isinstance(m, HumanMessage):
                messages.append({"role": "user", "text": m.text})
            elif isinstance(m, AIMessage) and "options" in m.additional_kwargs:
                messages.append({"role": "assistant", "text": m.text})
        if card and card["kind"] == "clarify":
            if messages and messages[-1]["role"] == "assistant":
                messages.pop()
        result = values.get("result")
        if report_available(values):
            with database() as db:
                exists = db.execute(
                    "SELECT 1 FROM reports WHERE thread=? AND version=?",
                    (row["id"], version),
                ).fetchone()
            url = f"/api/sessions/{row['id']}/reports/{version}"
            choice = result["report"]
            messages.extend(
                [
                    {"role": "assistant", "text": values["report_notice"]},
                    {
                        "role": "user",
                        "text": "报告栏目："
                        + "、".join(choice["sections"])
                        + ("\n" + choice["extra"] if choice["extra"] else ""),
                    },
                    {
                        "role": "assistant",
                        "text": conclusion(result),
                        **({"report": url} if exists else {"generate": url}),
                    },
                ]
            )
        elif result:
            messages.append({"role": "assistant", "text": values["messages"][-1].text})
        status = (
            "paused"
            if card
            else ("ready" if exists else "analyzed")
            if report_available(values)
            else "finished"
            if result
            else "recoverable"
            if snapshot.next
            else "idle"
        )
        return {
            "version": version,
            "interrupt": card,
            "messages": messages,
            "status": status,
        }

    def current(tid):
        row = session(tid)
        g = graph(row)
        snapshot = g.get_state(config(tid))
        return row, g, present(row, snapshot)

    def view(row, state):
        with database() as db:
            archived = db.execute(
                "SELECT messages FROM history WHERE thread=? AND version<>? ORDER BY rowid",
                (row["id"], state["version"]),
            ).fetchall()
            generated = {
                r[0]
                for r in db.execute(
                    "SELECT version FROM reports WHERE thread=?", (row["id"],)
                )
            }
        messages = [m for item in archived for m in json.loads(item[0])] + state[
            "messages"
        ]
        for message in messages:
            if (
                message.get("generate")
                and message["generate"].rsplit("/", 1)[-1] in generated
            ):
                message["report"] = message.pop("generate")
        return {
            **state,
            "id": row["id"],
            "filename": row["filename"],
            "title": row["title"],
            "messages": messages,
        }

    @app.post("/api/sessions", status_code=201)
    def create():
        tid = str(uuid4())
        with database() as db:
            db.execute("INSERT INTO sessions(id,title) VALUES(?,?)", (tid, "新建分析"))
        return {"id": tid}

    @app.get("/api/sessions")
    def sessions():
        with database() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT id,title,filename FROM sessions ORDER BY updated DESC,rowid DESC"
                )
            ]

    @app.get("/api/sessions/{tid}")
    def get(tid: str):
        row = session(tid)
        if lock(tid).locked():
            return {"id": tid, "status": "running"}
        _, _, state = current(tid)
        return view(row, state)

    def change_file(tid, name, blob):
        with editing(tid):
            row, _, state = current(tid)
            if state["status"] in ("paused", "recoverable"):
                raise HTTPException(
                    409, "当前任务使用已保存的快照，请新建分析更换数据。"
                )
            with database() as db:
                db.execute(
                    "UPDATE sessions SET filename=?, attachment=? WHERE id=?",
                    (name, blob, tid),
                )
            return {"filename": name}

    @app.post("/api/sessions/{tid}/file")
    def upload(tid: str, file: UploadFile = File(...)):
        name = file.filename or ""
        if (
            not name.lower().endswith(".csv")
            or any(c in name for c in "/\\\0")
            or len(name) > 255
        ):
            raise HTTPException(422, "请选择 CSV 文件。")
        blob = file.file.read(LIMIT + 1)
        if len(blob) > LIMIT:
            raise HTTPException(413, "文件超过 5 MiB。")
        check = inspect_snapshot(upload_spec(name, blob), blob)
        return {
            **change_file(tid, name, blob),
            "precheck": check,
            "issues_text": describe_gaps(check),
        }

    @app.delete("/api/sessions/{tid}/file")
    def remove(tid: str):
        return change_file(tid, None, None)

    @app.post("/api/sessions/{tid}/messages")
    def send(tid: str, item: Message):
        with editing(tid):
            row, g, state = current(tid)
            if state["version"] != item.version or state["status"] in (
                "paused",
                "recoverable",
            ):
                raise HTTPException(409, "会话已更新，请刷新后继续。")
            if row["attachment"] is None or not item.text.strip():
                raise HTTPException(422, "请上传 CSV 并填写分析需求。")
            with database() as db:
                if state["messages"]:
                    db.execute(
                        "INSERT OR IGNORE INTO history VALUES(?,?,?)",
                        (
                            tid,
                            state["version"],
                            json.dumps(state["messages"], ensure_ascii=False),
                        ),
                    )
                db.execute(
                    "UPDATE sessions SET updated=CURRENT_TIMESTAMP,title=CASE WHEN title='新建分析' THEN ? ELSE title END WHERE id=?",
                    (item.text.strip()[:28], tid),
                )
            g.invoke(
                {
                    "messages": [HumanMessage(content=item.text.strip())],
                    "dataset": row["filename"],
                },
                config(tid),
            )
            return view(session(tid), present(row, g.get_state(config(tid))))

    @app.post("/api/sessions/{tid}/resume")
    def resume(tid: str, item: Answer):
        with editing(tid):
            row, g, state = current(tid)
            card = state["interrupt"]
            if not card or card["id"] != item.interrupt_id:
                raise HTTPException(409, "该暂停点已处理，请刷新。")
            if not set(item.choices) <= set(card["options"]):
                raise HTTPException(422, "请选择卡片提供的选项。")
            extra = item.extra.strip()
            if card["kind"] == "clarify":
                answer = "\n".join(filter(None, [*item.choices, extra]))
                if not answer:
                    raise HTTPException(422, "请选择方向或补充要求。")
                payload = {"answer": answer}
            else:
                if not item.choices:
                    raise HTTPException(422, "至少保留一个栏目。")
                payload = {"sections": item.choices, "extra": extra}
            g.invoke(Command(resume=payload), config(tid))
            return view(row, present(row, g.get_state(config(tid))))

    @app.post("/api/sessions/{tid}/continue")
    def recover(tid: str):
        with editing(tid):
            row, g, state = current(tid)
            if state["status"] != "recoverable":
                raise HTTPException(409, "没有待继续的任务。")
            g.invoke(None, config(tid))
            return view(row, present(row, g.get_state(config(tid))))

    @app.post("/api/sessions/{tid}/reports/{version}")
    def generate(tid: str, version: str):
        with editing(tid):
            row, g, state = current(tid)
            if version != state["version"]:
                with database() as db:
                    archived = db.execute(
                        "SELECT 1 FROM history WHERE thread=? AND version=?",
                        (tid, version),
                    ).fetchone()
                if not archived:
                    raise HTTPException(404, "找不到对应的分析。")
            snapshot = g.get_state(
                {"configurable": {"thread_id": tid, "checkpoint_id": version}}
            )
            if not report_available(snapshot.values):
                raise HTTPException(409, "请先完成分析。")
            with database() as db:
                if not db.execute(
                    "SELECT 1 FROM reports WHERE thread=? AND version=?", (tid, version)
                ).fetchone():
                    db.execute(
                        "INSERT INTO reports VALUES(?,?,?)",
                        (tid, version, generate_html(snapshot.values)),
                    )
            return view(row, present(row, g.get_state(config(tid))))

    @app.get("/api/sessions/{tid}/reports/{version}")
    def report(tid: str, version: str, download: bool = False):
        with database() as db:
            row = db.execute(
                "SELECT html FROM reports WHERE thread=? AND version=?", (tid, version)
            ).fetchone()
        if not row:
            raise HTTPException(404, "报告不存在。")
        headers = (
            {"Content-Disposition": 'attachment; filename="ErrorLens-report.html"'}
            if download
            else {}
        )
        return HTMLResponse(row[0], headers=headers)

    dist = ROOT / "frontend/dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="chat")
    return app
