"""Web API and page. Run: uvicorn api:app --reload"""
import logging
import os
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from pydantic import BaseModel

from agent.brain import get_brain
from agent.graph import build_graph
from agent.schemas import Alert
from agent.tools import SCENARIOS

load_dotenv()
log = logging.getLogger("incident-agent")

INCIDENTS = Counter("incidents", "Incidents investigated", ["status"])
DECISIONS = Counter("incident_decisions", "Human decisions on proposed fixes", ["approved"])


class Decision(BaseModel):
    approved: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    db = sqlite3.connect(os.getenv("DB_PATH", "incidents.db"), check_same_thread=False)
    app.state.brain = get_brain()
    app.state.graph = build_graph(app.state.brain, SqliteSaver(db))
    app.state.lock = threading.Lock()  # one decision at a time, so a fix never runs twice
    yield
    db.close()


app = FastAPI(title="Incident Agent", lifespan=lifespan)


def _config(incident_id: str):
    return {"configurable": {"thread_id": incident_id}}


def _run(graph_input, incident_id: str):
    try:
        app.state.graph.invoke(graph_input, _config(incident_id))
    except Exception as error:
        log.exception("Agent failed on incident %s", incident_id)
        raise HTTPException(502, "The agent failed. See the server log.") from error


def _view(incident_id: str):
    snapshot = app.state.graph.get_state(_config(incident_id))
    if not snapshot.values:
        raise HTTPException(404, "Incident not found")
    v = snapshot.values
    waiting = "approval" in snapshot.next
    return {
        "id": incident_id,
        "status": "waiting_for_approval" if waiting else "closed" if "outcome" in v else "failed",
        **{k: v.get(k) for k in ("alert", "triage", "diagnosis", "steps", "outcome")},
    }


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/healthz")
def healthz():
    return {"status": "ok", "brain": app.state.brain.name}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/scenarios")
def scenarios():
    return [{"id": s["id"], "alert": s["alert"]} for s in SCENARIOS]


@app.post("/incidents", status_code=201)
def create_incident(alert: Alert):
    incident_id = uuid.uuid4().hex
    _run({"alert": alert.model_dump()}, incident_id)
    view = _view(incident_id)
    INCIDENTS.labels(view["status"]).inc()
    return view


@app.get("/incidents/{incident_id}")
def get_incident(incident_id: str):
    return _view(incident_id)


@app.post("/incidents/{incident_id}/decision")
def decide(incident_id: str, decision: Decision):
    with app.state.lock:
        if _view(incident_id)["status"] != "waiting_for_approval":
            raise HTTPException(409, "This incident is not waiting for approval")
        _run(Command(resume=decision.approved), incident_id)
        DECISIONS.labels(str(decision.approved).lower()).inc()
        return _view(incident_id)
