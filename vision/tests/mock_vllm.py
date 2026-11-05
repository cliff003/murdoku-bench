#!/usr/bin/env python3
"""A scripted stand-in for a vLLM OpenAI server, for the local end-to-end test of the screenshot kit.

Standard library only (Python 3.9+); it imports the kit's image_tokens and probe_grading (whose
core needs no lab). Two ways to start it:

    python3 mock_vllm.py --port P --model M --queries FILE [--queries FILE ...] --asset-root DIR
    python3 mock_vllm.py serve MODEL [any vllm serve flags] --port P
        (what run_shard.sh calls through a small "vllm" wrapper; the queries and the asset root
         then come from MOCK_QUERIES, a colon-separated list, and MOCK_ASSET_ROOT)

Endpoints: GET /health, GET /v1/models, POST /tokenize, POST /v1/chat/completions. A request
for another model gets 404, a non-data: image URL gets 400.

Token counting is one function for both endpoints, so equal payloads get equal counts:
    ceil(len(json(messages, list content replaced by []))/4)
    + text_tokens of every text run of list content as the chat template renders it
    + ceil(len(json(tools or []))/4) + enable_thinking + preserve_thinking
    + sum(image_tokens.formula_tokens(w, h) per image)
List content is rendered like Qwen3.5's template does (render_content(...)|trim): the parts are
concatenated with an image placeholder per image, the whole string is stripped, and the
placeholders (special tokens) split it into runs that are tokenized separately. So "text\n" + image
keeps the "\n" token while "text\n" alone drops it: the 0 -> 1 image step costs one token more than
the image (as vLLM does). List content costs only its rendered text and its images, never
the number of parts, so an empty text part renders nothing (as in a template that iterates the
parts). render_content(..., trim="item") models Gemma 3's template instead ({{ item['text'] | trim }}
per text part): every text part is stripped on its own, so "text\n" + image and "text\n" alone both
drop the "\n" (tests only; the server always renders like Qwen3.5). text_tokens counts words,
single punctuation marks and whitespace runs. /tokenize also takes the completion form {"model", "prompt", "add_special_tokens"}: the
text_tokens of the prompt, plus 1 (a BOS) unless add_special_tokens is false.
--break-tokenize N (MOCK_BREAK_TOKENIZE) adds N to /tokenize counts only.

Puzzle identification, built at start-up from the query rows:
  - the sha256 of every vision row's image file -> case;
  - episodes: the theme title and every character name appear in the first user message;
  - probes: board size + area names, read from the AREA NAMES block (vision_text) or the
    AREA LEGEND of a COMPACT SCENE block (text_text); asserted unique over the vision rows.

Probe requests (system prompt == probe_grading.SYSTEM) are classified as V-off, V-on, S-off,
V2-off, T-off, N-off, VF-off, N (canary) or NF (canary). Image groups answer with the truth of the
case whose image was sent (so S-off answers with the other case's truth); V2 (an unknown image)
and T answer with the truth of the case named by the text; N, NF and VF answer {"areas": []}.
Thinking requests get the JSON in ``` fences plus reasoning "mock". --http-error-group G
(MOCK_HTTP_ERROR_GROUP) answers 500 to the requests of group G. --corrupt-cases IDS
(MOCK_CORRUPT_CASES, comma list) swaps area numbers 1 and 2 in the V-off, V-on and V2-off answers
for those cases (a wrong transcription of the own image: board_exact false; T-off stays exact).

Episode requests (tools present) follow a script. The turn is the number of earlier chat
requests of the same episode (same first user message), counted by the server,
so context clearing (which drops old turns from the request) does not confuse it; replicates of
one row against one server would share the count:
  turn 0: murdoku board; turn 1: place everyone (solution cells), check, board;
  turn 2 and later: submit the solution with the right murderer (or answer cell).
max_tokens == 1 (the vision_bench preflight) gets content "x" and finish_reason "length".

--log FILE (MOCK_LOG) appends one JSON line per request: path, kind, group, count, status.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

KIT_DIR = Path(__file__).resolve().parents[1]
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import image_tokens  # noqa: E402
import probe_grading as G  # noqa: E402

MAX_MODEL_LEN = 131072
_SIZE = re.compile(r"board of (\d+) columns x (\d+) rows")
_AREA_NAME = re.compile(r"^(\d+): (.*)$")
_AREA_LEGEND = re.compile(r"^\s*A(\d+) = (.*)$")
_TOKEN = re.compile(r"\w+|[^\w\s]|\s+")
IMAGE_MARK = "\x00"  # an image placeholder while rendering list content; not whitespace for str.strip


class MockError(Exception):
    """An HTTP error answer: (status, message)."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _queries(paths):
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle if line.strip()]
    return [row.get("query", row) for row in rows]


def _case_id(query):
    return query.get("paired_case_id") or query["murdoku_case"]["id"]


def _image_parts(messages):
    return [part for message in messages if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") == "image_url"]


def _texts(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
    return ""


def _area_signature(text):
    """(W, H, area names) of a probe text, or None when it names no areas."""
    size = _SIZE.search(text)
    if not size:
        return None
    names = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("AREA NAMES"):
            for entry in lines[i + 1:]:
                match = _AREA_NAME.match(entry)
                if not match:
                    break
                names[int(match.group(1))] = match.group(2)
            break
        if line.strip() == "AREA LEGEND":
            for entry in lines[i + 1:]:
                match = _AREA_LEGEND.match(entry)
                if not match:
                    break
                names[int(match.group(1))] = match.group(2)
            break
    if not names:
        return None
    return int(size.group(1)), int(size.group(2)), tuple(names[k] for k in sorted(names))


class Puzzles:
    """What the mock knows about the queries: images, signatures and solutions."""

    def __init__(self, query_paths, asset_root):
        self.asset_root = Path(asset_root) if asset_root else None
        self.by_image = {}  # sha256 of the PNG bytes -> case id
        self.by_area = {}  # (W, H, area names) -> case id
        self.vision = {}  # case id -> vision query (ground truth of the probe)
        self.cases = {}  # case id -> any query of the case (solution)
        self.episode_keys = {}  # case id -> (title, names)
        for query in _queries(query_paths):
            case_id = _case_id(query)
            self.cases.setdefault(case_id, query)
            theme = query.get("murdoku_theme") or {}
            names = tuple(sorted((theme.get("names") or {}).values()))
            key = (theme.get("title", ""), names)
            if self.episode_keys.setdefault(case_id, key) != key:
                raise SystemExit(f"mock: case {case_id} has two different titles/name lists")
            if query.get("murdoku_observation") != "vision" or case_id in self.vision:
                continue
            self.vision[case_id] = query
            signature = _area_signature(G.vision_text(query))
            if signature in self.by_area and self.by_area[signature] != case_id:
                raise SystemExit(f"mock: probe signature of {case_id} equals {self.by_area[signature]}'s")
            self.by_area[signature] = case_id
            for part in _image_parts(query["messages"]):
                url = part["image_url"]["url"]
                data = self._asset(url)
                if data is not None:
                    self.by_image[hashlib.sha256(data).hexdigest()] = case_id
        keys = list(self.episode_keys.values())
        duplicated = {key for key in keys if keys.count(key) > 1}
        if duplicated:
            raise SystemExit(f"mock: episode signatures are not unique: {sorted(duplicated)[:3]}")

    def _asset(self, url):
        if url.startswith("data:"):
            return base64.b64decode(url.split(",", 1)[1])
        if self.asset_root is None:
            return None
        path = self.asset_root / url
        return path.read_bytes() if path.is_file() else None

    def episode_case(self, messages):
        user = next((m for m in messages if m.get("role") == "user"), None)
        text = _texts(user) if user else ""
        hits = [case_id for case_id, (title, names) in self.episode_keys.items()
                if title and title in text and all(name in text for name in names)]
        if len(hits) != 1:
            raise MockError(400, f"mock: {len(hits)} puzzles match this episode")
        return hits[0]


def _image_bytes(url):
    if not url.startswith("data:"):
        raise MockError(400, f"image URL is not a data URL: {url[:80]!r}")
    try:
        return base64.b64decode(url.split(",", 1)[1])
    except Exception as exc:
        raise MockError(400, f"bad data URL: {exc}")


def text_tokens(text):
    """The mock's text tokenizer: words, single punctuation marks and whitespace runs."""
    return len(_TOKEN.findall(text))


def render_content(content, trim=True):
    """(text runs, image parts) of list content as a trimming chat template renders it. trim=True:
    the whole rendered content is stripped (Qwen3.5, render_content(...)|trim); trim="item": every
    text part is stripped on its own (Gemma 3, item['text'] | trim); trim=False: a template that keeps
    edge whitespace. The last two are for tests."""
    item = trim == "item"
    rendered = "".join(IMAGE_MARK if part.get("type") == "image_url"
                       else (str(part.get("text", "")).strip() if item else str(part.get("text", "")))
                       for part in content)
    runs = [run for run in (rendered.strip() if trim is True else rendered).split(IMAGE_MARK) if run]
    return runs, [part for part in content if part.get("type") == "image_url"]


def count_tokens(payload, trim=True):
    """The mock tokenizer; identical for /tokenize and chat payloads with equal content."""
    messages = payload.get("messages") or []
    skeleton, text, images = [], 0, 0
    for message in messages:
        message = dict(message)
        if isinstance(message.get("content"), list):
            runs, image_parts = render_content(message["content"], trim)
            text += sum(text_tokens(run) for run in runs)
            for part in image_parts:
                width, height = image_tokens.png_size(_image_bytes(part["image_url"]["url"]))
                images += image_tokens.formula_tokens(width, height)
            message["content"] = []  # the parts cost only what they render (text runs, images)
        skeleton.append(message)
    kwargs = payload.get("chat_template_kwargs") or {}
    structure = json.dumps(skeleton, sort_keys=True, ensure_ascii=False)
    tools = json.dumps(payload.get("tools") or [], sort_keys=True)
    return (math.ceil(len(structure) / 4) + text + math.ceil(len(tools) / 4)
            + int(bool(kwargs.get("enable_thinking"))) + int(bool(kwargs.get("preserve_thinking"))) + images)


def completion_tokens(payload):
    """/tokenize in completion form: the prompt's text tokens, plus a BOS unless add_special_tokens is false."""
    prompt = payload.get("prompt")
    if not isinstance(prompt, str):
        raise MockError(400, "completion-form /tokenize needs a string prompt")
    return text_tokens(prompt) + (0 if payload.get("add_special_tokens", True) is False else 1)


def tokenize_count(payload, trim=True):
    """/tokenize: the chat form (messages) or the completion form (prompt)."""
    if "messages" in payload:
        return count_tokens(payload, trim)
    if "prompt" in payload:
        return completion_tokens(payload)
    raise MockError(400, "/tokenize needs messages or prompt")


def _cell(value, W):
    return value if isinstance(value, str) else G.cell_name(int(value), W)


def _call(turn, index, arguments):
    return {"id": f"call_{turn}_{index}", "type": "function",
            "function": {"name": "murdoku", "arguments": json.dumps(arguments)}}


def episode_calls(case, turn):
    """The scripted tool calls of one turn."""
    W = case["scene"]["W"]
    solution = {person: _cell(cell, W) for person, cell in case["solution"].items()}
    if turn == 0:
        return [_call(turn, 0, {"action": "board"})]
    if turn == 1:
        calls = [_call(turn, i, {"action": "place", "person": person, "cell": cell})
                 for i, (person, cell) in enumerate(sorted(solution.items()))]
        calls.append(_call(turn, len(calls), {"action": "check"}))
        calls.append(_call(turn, len(calls), {"action": "board"}))
        return calls
    submit = {"action": "submit", "placements": solution}
    if case.get("answer", "murderer") == "murderer":
        submit["murderer"] = case["answer_key"]
    else:
        submit["answer"] = _cell(case["answer_key"], W)
    return [_call(turn, 0, submit)]


class Mock:
    def __init__(self, model, puzzles, break_tokenize=0, http_error_group="", log=None, corrupt_cases=()):
        self.model = model
        self.corrupt_cases = set(corrupt_cases or ())
        self.puzzles = puzzles
        self.break_tokenize = int(break_tokenize or 0)
        self.http_error_group = http_error_group or ""
        self.log_path = log
        self.lock = threading.Lock()
        self.turns = {}  # episode key -> chat requests answered so far

    def next_turn(self, messages):
        # The first user message: the harness appends notices and memory to the system prompt.
        first = next((m for m in messages if m.get("role") == "user"), {})
        key = hashlib.sha256(_texts(first).encode()).hexdigest()
        with self.lock:
            turn = self.turns.get(key, 0)
            self.turns[key] = turn + 1
        return turn

    def log(self, entry):
        if self.log_path:
            with self.lock, open(self.log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")

    def _check_model(self, payload):
        if payload.get("model") != self.model:
            raise MockError(404, f"The model `{payload.get('model')}` does not exist.")

    def tokenize(self, payload):
        self._check_model(payload)
        count = tokenize_count(payload) + self.break_tokenize
        self.log({"path": "/tokenize", "count": count})
        return {"count": count, "max_model_len": MAX_MODEL_LEN, "tokens": []}

    # -------------------------------------------------------------------- probes
    def probe_group(self, payload):
        """(group, case of the image, case of the text) of one probe request."""
        messages = payload["messages"]
        text = "\n".join(_texts(m) for m in messages if m.get("role") == "user")
        thinking = bool((payload.get("chat_template_kwargs") or {}).get("enable_thinking"))
        signature = _area_signature(text)
        text_case = self.puzzles.by_area.get(signature) if signature else None
        has_block = "COMPACT SCENE" in text
        full = "complete Murdoku case" in text
        images = _image_parts(messages)
        if images:
            image_case = self.puzzles.by_image.get(
                hashlib.sha256(_image_bytes(images[0]["image_url"]["url"])).hexdigest())
            if full:
                return "VF-off", image_case, text_case
            if image_case is None:
                return "V2-off", None, text_case
            if thinking:
                return "V-on", image_case, text_case
            return ("V-off" if image_case == text_case else "S-off"), image_case, text_case
        if has_block:
            return "T-off", None, text_case
        canary = payload.get("max_tokens") == 1
        if full:
            return ("NF" if canary else "VF-off"), None, None
        return ("N" if canary else "N-off"), None, text_case

    def probe_answer(self, payload):
        group, image_case, text_case = self.probe_group(payload)
        if self.http_error_group and group == self.http_error_group:
            raise MockError(500, f"mock: injected failure for {group}")
        case = image_case if group in ("V-off", "V-on", "S-off") else text_case
        if group in ("N-off", "N", "NF", "VF-off") or case is None:
            answer = {"areas": []}
        else:
            answer = G.truth(self.puzzles.vision[case])
            if case in self.corrupt_cases and group in ("V-off", "V-on", "V2-off"):
                answer["areas"] = [" ".join({"1": "2", "2": "1"}.get(x, x) for x in row.split())
                                   for row in answer["areas"]]
        content = json.dumps(answer)
        thinking = bool((payload.get("chat_template_kwargs") or {}).get("enable_thinking"))
        if thinking:
            content = "```json\n" + content + "\n```"
        if payload.get("max_tokens") == 1:
            content, finish = "x", "length"
        else:
            finish = "stop"
        message = {"role": "assistant", "content": content, "reasoning": "mock" if thinking else None}
        return group, message, finish, max(1, len(content) // 4)

    # -------------------------------------------------------------------- chat
    def chat(self, payload):
        self._check_model(payload)
        prompt = count_tokens(payload)
        messages = payload.get("messages") or []
        system = next((m.get("content") for m in messages if m.get("role") == "system"), None)
        if not payload.get("tools") and system == G.SYSTEM:
            group, message, finish, completion = self.probe_answer(payload)
            kind = "probe"
        elif payload.get("max_tokens") == 1:
            group, kind, finish, completion = None, "preflight", "length", 1
            message = {"role": "assistant", "content": "x", "reasoning": None, "tool_calls": []}
        else:
            case_id = self.puzzles.episode_case(messages)
            turn = self.next_turn(messages)
            calls = episode_calls(self.puzzles.cases[case_id]["murdoku_case"], turn)
            message = {"role": "assistant", "content": "", "reasoning": "mock", "tool_calls": calls}
            group, kind, finish = f"turn {turn}", "episode", "tool_calls"
            completion = max(1, len(json.dumps(calls)) // 4)
        self.log({"path": "/v1/chat/completions", "kind": kind, "group": group, "prompt_tokens": prompt,
                  "images": len(_image_parts(messages)), "max_tokens": payload.get("max_tokens")})
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": self.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                      "total_tokens": prompt + completion},
        }


def make_handler(mock):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": mock.model, "object": "model"}]})
            else:
                self._send(404, {"error": f"no route {self.path}"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/tokenize":
                    reply = mock.tokenize(payload)
                elif self.path == "/v1/chat/completions":
                    reply = mock.chat(payload)
                else:
                    raise MockError(404, f"no route {self.path}")
                self._send(200, reply)
            except MockError as exc:
                mock.log({"path": self.path, "status": exc.status, "error": str(exc)})
                self._send(exc.status, {"error": {"message": str(exc), "code": exc.status}})
            except Exception as exc:  # a mock bug: make it visible to the client
                mock.log({"path": self.path, "status": 500, "error": repr(exc)})
                self._send(500, {"error": {"message": f"mock crashed: {exc!r}", "code": 500}})

        def log_message(self, *args):
            pass

    return Handler


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def build_server(port, model, queries, asset_root, break_tokenize=0, http_error_group="", log=None,
                 host="127.0.0.1", corrupt_cases=()):
    """A ready server (call serve_forever); port 0 picks a free port (server.server_address)."""
    mock = Mock(model, Puzzles(queries, asset_root), break_tokenize, http_error_group, log, corrupt_cases)
    return Server((host, port), make_handler(mock))


def parse_args(argv):
    env = os.environ
    if argv and argv[0] == "serve":  # vllm serve MODEL [flags]: keep --port, ignore the rest
        known = argparse.ArgumentParser(add_help=False)
        known.add_argument("model")
        known.add_argument("--port", type=int, required=True)
        known.add_argument("--host", default="127.0.0.1")
        args, _ = known.parse_known_args(argv[1:])
        args.queries = [q for q in env.get("MOCK_QUERIES", "").split(":") if q]
        args.asset_root = env.get("MOCK_ASSET_ROOT") or None
        args.break_tokenize = int(env.get("MOCK_BREAK_TOKENIZE") or 0)
        args.http_error_group = env.get("MOCK_HTTP_ERROR_GROUP", "")
        args.log = env.get("MOCK_LOG") or None
        args.corrupt_cases = env.get("MOCK_CORRUPT_CASES", "")
    else:
        parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--model", required=True)
        parser.add_argument("--queries", action="append", default=[], help="query JSONL (repeatable)")
        parser.add_argument("--asset-root", help="directory holding the vision rows' images/")
        parser.add_argument("--break-tokenize", type=int, default=int(env.get("MOCK_BREAK_TOKENIZE") or 0))
        parser.add_argument("--http-error-group", default=env.get("MOCK_HTTP_ERROR_GROUP", ""))
        parser.add_argument("--log", default=env.get("MOCK_LOG") or None)
        parser.add_argument("--corrupt-cases", default=env.get("MOCK_CORRUPT_CASES", ""))
        args = parser.parse_args(argv)
    if not args.queries:
        raise SystemExit("mock: no query files (--queries or MOCK_QUERIES)")
    return args


def main(argv=None):
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    server = build_server(args.port, args.model, args.queries, args.asset_root, args.break_tokenize,
                          args.http_error_group, args.log, args.host,
                          [c for c in args.corrupt_cases.split(",") if c])
    print(f"[mock_vllm] serving {args.model} on {args.host}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
