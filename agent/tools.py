"""Read-only tools the agent can call.

They read a simulated environment (data/scenarios.json), so the project runs on any laptop.
To make this real, replace the function bodies with calls to Loki, Prometheus or Kubernetes.
"""
import json
import re
from collections import Counter
from pathlib import Path

from langchain_core.tools import tool

DATA = Path(__file__).resolve().parent.parent / "data"
SCENARIOS = json.loads((DATA / "scenarios.json").read_text(encoding="utf-8"))
_SERVICES = {s["alert"]["service"]: s for s in SCENARIOS}
_RUNBOOKS = {p.stem: p.read_text(encoding="utf-8") for p in (DATA / "runbooks").glob("*.md")}


def _lookup(service: str, field: str) -> str:
    if service not in _SERVICES:
        return f"No data for service '{service}'."
    return "\n".join(_SERVICES[service][field]) or "Nothing found."


@tool
def search_logs(service: str) -> str:
    """Get the most recent log lines of a service."""
    return _lookup(service, "logs")


@tool
def get_metrics(service: str) -> str:
    """Get current CPU, memory, traffic, error rate and disk metrics of a service."""
    return _lookup(service, "metrics")


@tool
def recent_deploys(service: str) -> str:
    """List recent deployments of a service, with times."""
    return _lookup(service, "deploys")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@tool
def search_runbooks(query: str) -> str:
    """Find the team runbook that best matches a problem description."""
    # Keyword retrieval: the "R" in RAG. Swap for embeddings when there are many runbooks.
    # Words that appear in fewer runbooks count more.
    in_docs = Counter(w for text in _RUNBOOKS.values() for w in set(_words(text)))
    wanted = set(_words(query))

    def score(text: str) -> float:
        return sum(1 / in_docs[w] for w in wanted & set(_words(text)))

    best = max(_RUNBOOKS, key=lambda name: score(_RUNBOOKS[name]))
    if score(_RUNBOOKS[best]) == 0:
        return "No matching runbook."
    return f"[{best}]\n{_RUNBOOKS[best]}"


TOOLS = [search_logs, get_metrics, recent_deploys, search_runbooks]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def execute_action(service: str, action: str) -> str:
    """Apply an approved fix. SIMULATED: nothing real is changed."""
    return f"[simulated] {action} applied to {service}"
