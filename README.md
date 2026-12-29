# Incident Agent

An AI agent for on-call engineers. It receives a server alert, investigates logs, metrics and
deploys, finds the likely root cause and proposes a fix. **A person must approve before anything runs.**

Built with Python, LangGraph, LangChain, FastAPI, Docker, Kubernetes, Prometheus and n8n.

## How it works

```mermaid
flowchart LR
    A[Alert<br/>web page, API or n8n] --> triage
    triage -->|noise| close
    triage --> investigate
    investigate -->|needs data| tools[tools: logs, metrics,<br/>deploys, runbooks]
    tools --> investigate
    investigate --> diagnose
    diagnose -->|no safe fix| close
    diagnose --> approval{human approval}
    approval -->|yes| execute
    approval -->|no| close
```

| Choice | Why |
|---|---|
| LangGraph instead of one big prompt | Every step is visible, testable and limited (max 4 tool rounds) |
| Human approval | A wrong AI answer cannot change production |
| SQLite checkpoints | An incident waiting for approval survives a restart |
| Typed answers (Pydantic) | The model can only propose actions from a fixed list |
| Alerts and logs treated as data | Lowers the risk of prompt injection |
| Demo mode without an LLM | Anyone can run the project and its tests for free |

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn api:app --reload        # open http://localhost:8000
pytest -q                       # tests
python evaluate.py              # score on 12 labelled incidents
python evaluate.py bad-deploy   # score only one (saves free quota)
```

With Docker: `docker compose up --build`

On Windows, keep the project in a short path such as `C:\projects`. Very long paths break some packages.

### Use a real LLM

Copy `.env.example` to `.env` and set `MODEL` and its key. Without them the agent runs in demo mode,
where simple rules replace the model.

Result with `groq:openai/gpt-oss-120b` (one run, December 2026): **10/12** proposed fixes correct.

| Missed incident | Expected | Model proposed |
|---|---|---|
| `memory-leak` | roll back the leaking version | more memory, which only delays the crash |
| `stale-report` | rerun the failed batch job | no fix |

On a small quota, run `python evaluate.py --workers 1`.

### Kubernetes

Make the image `incident-agent:local` available to your cluster, then:

```bash
kubectl apply -f k8s/
kubectl port-forward service/incident-agent 8000:80
```

### n8n

Import `n8n/alert-to-agent.json`, then activate it. POST an alert to the webhook and n8n passes it to
the agent. The URL in the HTTP node is for n8n running in Docker. If n8n runs directly on your
computer, change it to `http://localhost:8000/incidents`.

## API

| Request | Purpose |
|---|---|
| `POST /incidents` | Send an alert: `service`, `title`, `description` |
| `GET /incidents/{id}` | See its state |
| `POST /incidents/{id}/decision` | `{"approved": true}` or `false` |
| `GET /metrics`, `GET /healthz` | Prometheus metrics, health check |

## Limits

- The servers, logs and fixes are **simulated** (`data/scenarios.json`). Real use means replacing the
  functions in `agent/tools.py`.
- Twelve short scenarios are a small test. A good score here does not prove it works on real incidents.
- The demo rules were written for these scenarios, so the demo score says nothing about an LLM.
- The API has no login. Do not expose it to the internet.
