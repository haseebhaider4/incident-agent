"""The LangGraph agent.

START -> triage -> (noise) -> close
                -> investigate <-> tools -> diagnose -> approval -> execute | close
"""
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from .brain import Brain
from .schemas import Alert
from .tools import TOOLS_BY_NAME, execute_action

MAX_ROUNDS = 4  # stops an LLM from calling tools forever


class State(TypedDict, total=False):
    alert: dict[str, Any]
    messages: Annotated[list[AnyMessage], add_messages]
    steps: Annotated[list[str], operator.add]  # audit trail of what really ran
    rounds: int
    triage: dict[str, Any]
    diagnosis: dict[str, Any]
    approved: bool
    outcome: str


def build_graph(brain: Brain, checkpointer):
    def triage(state: State):
        alert = Alert(**state["alert"])
        result = brain.triage(alert)
        return {
            "triage": result.model_dump(),
            "messages": [HumanMessage(alert.model_dump_json())],
            "steps": [f"triage: {result.severity} - {result.reason}"],
            "rounds": 0,
        }

    def investigate(state: State):
        return {"messages": [brain.investigate(state["messages"])]}

    def tools(state: State):
        results, steps = [], []
        for call in state["messages"][-1].tool_calls:
            try:
                output = str(TOOLS_BY_NAME[call["name"]].invoke(call["args"]))
                status = "success"
            except Exception as error:  # tell the model, so it can correct itself
                output, status = f"Tool failed: {error}", "error"
            results.append(
                ToolMessage(output, tool_call_id=call["id"], name=call["name"], status=status)
            )
            steps.append(f"tool: {call['name']}" + (" (failed)" if status == "error" else ""))
        return {"messages": results, "steps": steps, "rounds": state["rounds"] + 1}

    def diagnose(state: State):
        evidence = "\n\n".join(
            f"## {m.name}\n{m.content}" for m in state["messages"] if isinstance(m, ToolMessage)
        )
        result = brain.diagnose(Alert(**state["alert"]), evidence)
        return {"diagnosis": result.model_dump(), "steps": [f"diagnosis: {result.action}"]}

    def approval(state: State):
        # The graph pauses here and is saved. It continues when a person answers.
        approved = interrupt({"action": state["diagnosis"]["action"]}) is True
        return {"approved": approved, "steps": ["human: approved" if approved else "human: rejected"]}

    def execute(state: State):
        result = execute_action(state["alert"]["service"], state["diagnosis"]["action"])
        return {"outcome": result, "steps": [f"execute: {result}"]}

    def close(state: State):
        if "approved" in state:
            outcome = "Fix rejected by a person. Nothing was changed."
        elif "diagnosis" in state:
            outcome = "No safe automatic fix. Escalated to a person."
        else:
            outcome = "Closed as noise."
        return {"outcome": outcome, "steps": [f"close: {outcome}"]}

    def after_triage(state: State):
        return "investigate" if state["triage"]["needs_investigation"] else "close"

    def after_investigate(state: State):
        return "tools" if state["messages"][-1].tool_calls else "diagnose"

    def after_tools(state: State):
        return "investigate" if state["rounds"] < MAX_ROUNDS else "diagnose"

    def after_diagnose(state: State):
        return "close" if state["diagnosis"]["action"] == "none" else "approval"

    def after_approval(state: State):
        return "execute" if state["approved"] else "close"

    g = StateGraph(State)
    for node in (triage, investigate, tools, diagnose, approval, execute, close):
        g.add_node(node.__name__, node)
    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", after_triage, ["investigate", "close"])
    g.add_conditional_edges("investigate", after_investigate, ["tools", "diagnose"])
    g.add_conditional_edges("tools", after_tools, ["investigate", "diagnose"])
    g.add_conditional_edges("diagnose", after_diagnose, ["approval", "close"])
    g.add_conditional_edges("approval", after_approval, ["execute", "close"])
    g.add_edge("execute", END)
    g.add_edge("close", END)
    return g.compile(checkpointer=checkpointer)
