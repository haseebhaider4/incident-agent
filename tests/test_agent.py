import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.brain import DemoBrain
from agent.graph import MAX_ROUNDS, build_graph
from agent.tools import SCENARIOS, search_runbooks

ALERTS = {s["id"]: s["alert"] for s in SCENARIOS}


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL", "")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    from api import app

    return lambda: TestClient(app)


@pytest.fixture
def client(make_client):
    with make_client() as c:
        yield c


def start(client, scenario):
    return client.post("/incidents", json=ALERTS[scenario]).json()


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["id"])
def test_scenarios(client, scenario):
    body = client.post("/incidents", json=scenario["alert"]).json()
    action = (body["diagnosis"] or {"action": "none"})["action"]
    assert action == scenario["expected_action"]


def test_nothing_runs_before_approval(client):
    body = start(client, "bad-deploy")
    assert body["status"] == "waiting_for_approval"
    assert body["outcome"] is None


def test_approve_runs_fix_only_once(client):
    url = f"/incidents/{start(client, 'bad-deploy')['id']}/decision"
    assert "rollback_deploy applied" in client.post(url, json={"approved": True}).json()["outcome"]
    assert client.post(url, json={"approved": True}).status_code == 409


def test_reject_changes_nothing(client):
    url = f"/incidents/{start(client, 'disk-full')['id']}/decision"
    body = client.post(url, json={"approved": False}).json()
    assert "Nothing was changed" in body["outcome"]
    assert not any(s.startswith("execute") for s in body["steps"])


def test_incident_survives_restart(make_client):
    with make_client() as c:
        incident_id = start(c, "traffic-spike")["id"]
    with make_client() as c:
        body = c.post(f"/incidents/{incident_id}/decision", json={"approved": True}).json()
    assert "scale_up applied" in body["outcome"]


def test_unknown_service_is_escalated(client):
    body = client.post("/incidents", json={"service": "nope", "title": "Broken"}).json()
    assert body["status"] == "closed"
    assert "Escalated" in body["outcome"]


def test_unknown_incident(client):
    assert client.get("/incidents/missing").status_code == 404


def test_metrics(client):
    start(client, "noise")
    assert 'incidents_total{status="closed"}' in client.get("/metrics").text


def test_tool_loop_is_limited_and_bad_calls_are_survived():
    class Looping(DemoBrain):
        calls = 0

        def investigate(self, messages):
            self.calls += 1
            call = {"name": "no_such_tool", "args": {}, "id": str(self.calls)}
            return AIMessage("", tool_calls=[call])

    brain = Looping()
    state = build_graph(brain, InMemorySaver()).invoke(
        {"alert": ALERTS["bad-deploy"]}, {"configurable": {"thread_id": "1"}}
    )
    assert brain.calls == MAX_ROUNDS
    assert state["diagnosis"]["action"] == "none"


@pytest.mark.parametrize(
    "query,runbook",
    [
        ("x509 certificate has expired", "expired-certificate"),
        ("container OOMKilled 137", "out-of-memory"),
        ("no space left on device", "disk-full"),
    ],
)
def test_runbook_search(query, runbook):
    assert search_runbooks.invoke({"query": query}).startswith(f"[{runbook}]")
