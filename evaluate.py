"""Score the agent on the labelled scenarios.

python evaluate.py                 all scenarios
python evaluate.py bad-deploy      only the named ones (useful with a small free quota)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

from agent.brain import get_brain
from agent.graph import build_graph
from agent.tools import SCENARIOS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*", help="scenario ids; default is all")
    parser.add_argument("--workers", type=int, default=3, help="scenarios to run at once")
    args = parser.parse_args()
    by_id = {s["id"]: s for s in SCENARIOS}
    if unknown := set(args.ids) - set(by_id):
        parser.error(f"unknown scenario: {', '.join(unknown)}. Choose from: {', '.join(by_id)}")
    chosen = [by_id[i] for i in dict.fromkeys(args.ids)] or SCENARIOS

    load_dotenv()
    brain = get_brain()
    graph = build_graph(brain, InMemorySaver())
    print(f"Brain: {brain.name}\n")

    def run(s):
        try:
            state = graph.invoke({"alert": s["alert"]}, {"configurable": {"thread_id": s["id"]}})
        except Exception as error:  # a quota or network error is not a wrong answer
            return "ERROR", f"{type(error).__name__}: {str(error)[:200]}"
        got = state.get("diagnosis", {}).get("action", "none")
        ok = got == s["expected_action"]
        return "PASS" if ok else "FAIL", f"expected={s['expected_action']} got={got}"

    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        for s, (result, detail) in zip(chosen, pool.map(run, chosen)):
            counts[result] += 1
            print(f"{result:<5} {s['id']:<22} {detail}", flush=True)
    print(f"\n{counts['PASS']}/{counts['PASS'] + counts['FAIL']} correct, {counts['ERROR']} not scored")


if __name__ == "__main__":
    main()
