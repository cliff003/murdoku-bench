#!/usr/bin/env python3
"""A stand-in for the vLLM executable: a scripted model server for scripts/self_test.py.

Accepts the arguments of `vllm serve` and answers the three endpoints the benchmark uses (/health,
/tokenize, /v1/chat/completions) without a GPU or a model. It knows the solutions because it reads
the query file (FAKE_VLLM_QUERIES), and it plays every puzzle in two turns:

  turn 1: writes a note and a script, then runs the script in the sandbox with the run_python tool
  turn 2: asks for the board, then submits

Two puzzles get deliberately wrong submissions, so the self-test sees the grader reject them: the
first in prompt_uid order names the wrong murderer, the second swaps two people on the board.
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Printed from inside the sandbox; scripts/self_test.py looks for it in the tool's output.
SANDBOX_MARKER = "fake-vllm sandbox ok"
SANDBOX_SCRIPT = f"""
import numpy, ortools, pandas, scipy
from ortools.sat.python import cp_model
model = cp_model.CpModel()
x = model.new_int_var(0, 3, "x")
model.add(x == 2)
solver = cp_model.CpSolver()
solver.parameters.num_workers = 1
assert solver.solve(model) == cp_model.OPTIMAL and solver.value(x) == 2
print("{SANDBOX_MARKER}")
"""


def load_queries(path):
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [row.get("query", row) for row in rows]


def planned_outcomes(uids):
    """What each puzzle's submission will be: the first two in order are wrong, the rest correct."""
    order = sorted(uids)
    return {uid: {0: "wrong_murderer", 1: "wrong_arrangement"}.get(index, "correct")
            for index, uid in enumerate(order)}


def cell_label(index, width):
    row, column = divmod(index, width)
    return f"{chr(ord('a') + column)}{row + 1}"


def submission(query, outcome):
    """The arguments of the murdoku tool's submit action for one query."""
    case, names = query["murdoku_case"], query["murdoku_theme"]["names"]
    if case["answer"] != "murderer":
        raise ValueError(f"{query['prompt_uid']}: only murderer questions are scripted")
    width = case["scene"]["W"]
    cells = {person: cell_label(index, width) for person, index in case["solution"].items()}
    murderer = case["answer_key"]
    if outcome == "wrong_murderer":
        murderer = next(p for p in case["characters"] if p not in (case["answer_key"], case["victim"]))
    elif outcome == "wrong_arrangement":
        first, second = case["characters"][:2]
        cells[first], cells[second] = cells[second], cells[first]
    return {"action": "submit", "murderer": names[murderer],
            "placements": {names[person]: cell for person, cell in cells.items()}}


def tool_call(turn, position, name, arguments):
    return {"id": f"call_{turn}_{position}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


class ScriptedModel:
    def __init__(self, queries):
        self.by_prompt = {query["messages"][1]["content"]: query for query in queries}
        self.outcomes = planned_outcomes(query["prompt_uid"] for query in queries)

    def reply(self, messages):
        """The assistant message for a request, chosen by its puzzle and by how many turns have passed."""
        query = self.by_prompt[messages[1]["content"]]
        turn = sum(message["role"] == "assistant" for message in messages)
        if turn == 0:
            calls = [("memory", {"action": "write", "title": "plan", "content": "probe, then submit"}),
                     ("workspace", {"action": "write", "path": "probe.py", "content": SANDBOX_SCRIPT}),
                     ("run_python", {"path": "probe.py", "timeout": 120})]
        else:
            calls = [("murdoku", {"action": "board"}),
                     ("murdoku", submission(query, self.outcomes[query["prompt_uid"]]))]
        return {"role": "assistant", "content": "",
                "tool_calls": [tool_call(turn, i, name, arguments) for i, (name, arguments) in enumerate(calls)]}


def handler_for(model):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, payload, status=200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.send_json({})
            else:
                self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                self.send_json({"count": 1000})
            elif self.path == "/v1/chat/completions":
                try:
                    message = model.reply(request["messages"])
                except (KeyError, ValueError) as error:
                    self.send_json({"error": f"no script for this request: {error!r}"}, 500)
                    return
                self.send_json({"choices": [{"message": message, "finish_reason": "tool_calls"}],
                                "usage": {"prompt_tokens": 1000, "completion_tokens": 10}})
            else:
                self.send_json({"error": "not found"}, 404)

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args, _ = parser.parse_known_args(argv)  # the other serve flags configure a real model
    model = ScriptedModel(load_queries(os.environ["FAKE_VLLM_QUERIES"]))
    ThreadingHTTPServer((args.host, args.port), handler_for(model)).serve_forever()


if __name__ == "__main__":
    main()
