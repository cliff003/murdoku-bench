"""Rewrite the harness's model requests for runs whose model server needs it.

A run selects a filter with "request_filter" in models.json; REQUEST_FILTER in the environment
overrides that ("none" turns it off). run_episodes.py installs the filter before the harness runs:
it wraps urllib.request.urlopen, which murdoku_lab.evaluation.tools uses for its /tokenize and
/v1/chat/completions requests. The harness itself is unchanged, and requests still go to the
same vLLM server. Runs without a filter are not affected.

anthropic (anthropic_filter.py) is different: it answers those requests itself through the Anthropic
Messages API, for Claude runs that start no vLLM (run_shard.sh SERVE_MODE=api).

mistral_think, for Ministral-3-3B-Reasoning-2512 (the only vLLM run that uses a filter):
- vLLM serves Mistral models through mistral-common, which rejects chat_template_kwargs with
  HTTP 400 "chat_template is not supported for Mistral tokenizers". The harness sends
  enable_thinking and preserve_thinking in that field, so every request of the first smoke test
  failed. The filter removes the field from both endpoints.
- Without chat_template_kwargs the model answered at once, with no thinking and no tool call.
  Its model card says to append its SYSTEM_PROMPT.txt to one's own system prompt, with the
  [THINK]...[/THINK] part sent as a "thinking" content chunk. The filter does that to the first
  (system) message.
- Earlier turns' reasoning stays in the history. The harness sends each response message back
  as vLLM returned it, and mistral-common turns its "reasoning" field into a thinking chunk. The
  model card recommends keeping reasoning traces in context, so preserve_thinking has no effect
  for this model.

Two more fixes after the first full native run, where 19 of 106 episodes ended as infrastructure
failures, each on HTTP 400 from /tokenize:
- 16 times the model wrote text such as "```python murdoku(action=..." after [TOOL_CALLS]. vLLM's
  mistral parser returned it as a call with that text as the function name; the harness ran it
  (an error observation) and sent it back in the history, where mistral-common rejects the whole
  conversation ("Function name was ... but must be a-z, A-Z, 0-9 ..."). sanitize_history() now
  turns such a call (or one whose arguments are not a JSON object) back into text in the
  assistant's content, and its tool result into a user message "Tool result: ...". That is what
  other models see when their call does not parse: the harness then answers with a user message.
- 3 times the model made a valid call, and the next /tokenize failed with "tool_calls must be a
  list, got ValidatorIterator". vLLM 0.31 converts assistant tool_calls for mistral-common in the
  chat path (renderers/online_renderer.py render_chat, maybe_serialize_tool_calls) but not in
  /tokenize (entrypoints/serve/tokenize/serving.py calls preprocess_chat directly). So while the
  history holds a tool call, the filter answers /tokenize from a 1-token chat request on the same
  conversation: its usage.prompt_tokens is the same token count. When the prompt is longer than
  the context, vLLM rejects that request with "your prompt contains N input tokens", and N is
  returned (the harness then clears history, as it would for any count over the trigger).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import anthropic_filter

HERE = Path(__file__).resolve().parent
PATHS = ("/v1/chat/completions", "/tokenize")

# SYSTEM_PROMPT.txt of mistralai/Ministral-3-3B-Reasoning-2512 at revision
# 4a36357c811bf511a7b625d132e12f22408aac91, verbatim (no trailing newline).
MINISTRAL_SYSTEM_PROMPT = (
    "# HOW YOU SHOULD THINK AND ANSWER\n"
    "\n"
    "First draft your thinking process (inner monologue) until you arrive at a response. Format your "
    "response using Markdown, and use LaTeX for any mathematical equations. Write both your thoughts and "
    "the response in the same language as the input.\n"
    "\n"
    "Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, like working "
    "through an exercise on scratch paper. Be as casual and as long as you want until you are confident "
    "to generate the response to the user.[/THINK]Here, provide a self-contained response."
)
MINISTRAL_SYSTEM_PROMPT_SHA256 = "aba1efaff0bdc73f4a864139e2c07dce8fc1e3df7b5d5c2b2623df6816697156"


def split_think(text):
    """The text before [THINK], the part inside [THINK]...[/THINK] and the text after it."""
    begin, end = text.index("[THINK]"), text.index("[/THINK]")
    return text[:begin], text[begin + len("[THINK]"):end], text[end + len("[/THINK]"):]


FUNCTION_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")  # what mistral-common accepts


def arguments_text(function):
    arguments = function.get("arguments")
    return arguments if isinstance(arguments, str) else json.dumps(arguments)


def valid_call(call):
    """Whether mistral-common accepts this call in the history: a proper name and JSON-object arguments."""
    function = call.get("function") or {}
    if not FUNCTION_NAME.fullmatch(str(function.get("name") or "")):
        return False
    if isinstance(function.get("arguments"), dict):
        return True
    try:
        return isinstance(json.loads(function.get("arguments")), dict)
    except (TypeError, ValueError):
        return False


def sanitize_history(messages):
    """Turn calls mistral-common would reject back into the text the model wrote (see the module notes)."""
    out, i = [], 0
    while i < len(messages):
        message = messages[i]
        i += 1
        calls = (message.get("tool_calls") or []) if message.get("role") == "assistant" else []
        bad = [call for call in calls if not valid_call(call)]
        if not bad:
            out.append(message)
            continue
        bad_ids = {call.get("id") for call in bad}
        message = dict(message)
        written = "\n".join(str((c.get("function") or {}).get("name") or "") + arguments_text(c.get("function") or {})
                            for c in bad)
        message["content"] = "\n".join(part for part in (message.get("content") or "", written) if part)
        good = [call for call in calls if call.get("id") not in bad_ids]
        if good:
            message["tool_calls"] = good
        else:
            message.pop("tool_calls", None)
        out.append(message)
        kept, moved = [], []
        while i < len(messages) and messages[i].get("role") == "tool":
            (moved if messages[i].get("tool_call_id") in bad_ids else kept).append(messages[i])
            i += 1
        out.extend(kept)
        if moved:
            out.append({"role": "user",
                        "content": "\n".join("Tool result: " + str(t.get("content") or "") for t in moved)})
    return out


def has_tool_calls(body):
    return any(m.get("role") == "assistant" and m.get("tool_calls") for m in body.get("messages") or [])


def mistral_think(path, body):
    """Ministral: drop chat_template_kwargs and append the model's own system prompt (see the module notes)."""
    body = dict(body)
    body.pop("chat_template_kwargs", None)
    head, thinking, tail = split_think(MINISTRAL_SYSTEM_PROMPT)
    messages = [dict(m) for m in body.get("messages") or []]
    if messages and messages[0].get("role") == "system":
        own = messages[0].get("content") or ""
        if not isinstance(own, str):
            raise ValueError("mistral_think expects the harness's plain-text system message")
        head = own + "\n\n" + head
        messages = messages[1:]
    system = {"role": "system", "content": [
        {"type": "text", "text": head},
        {"type": "thinking", "thinking": thinking, "closed": True},
        {"type": "text", "text": tail},
    ]}
    body["messages"] = [system] + sanitize_history(messages)
    return body


FILTERS = {"mistral_think": mistral_think, "anthropic": anthropic_filter.answer}
# Filters that answer the harness's requests themselves instead of passing them on to a server.
ANSWERING = {"anthropic": anthropic_filter.answer}
# Filters whose server cannot run /tokenize on some conversations: the predicate says when to count
# the prompt with a 1-token chat request instead (see count_via_chat).
TOKENIZE_VIA_CHAT = {"mistral_think": has_tool_calls}
TOO_LONG = re.compile(r"prompt contains (?:at least )?(\d+) input tokens")


def count_via_chat(original, url, headers, body, timeout=300):
    """A /tokenize-style reply ({"count": N}) for body, from the prompt size of a 1-token chat request."""
    chat = {key: body[key] for key in ("model", "messages", "tools") if key in body}
    chat.update(max_tokens=1, temperature=0.0)
    if chat.get("tools"):
        chat["tool_choice"] = "auto"  # as in the harness's own requests, so the prompt is the same
    request = urllib.request.Request(url[: -len("/tokenize")] + "/v1/chat/completions",
                                     data=json.dumps(chat).encode(), headers=headers, method="POST")
    try:
        with original(request, timeout=timeout) as reply:
            count = json.load(reply)["usage"]["prompt_tokens"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        match = TOO_LONG.search(detail)
        if exc.code != 400 or not match:
            raise urllib.error.HTTPError(exc.url, exc.code, exc.msg, exc.headers, io.BytesIO(detail.encode())) from None
        count = int(match.group(1))  # longer than the context; the harness clears history at this count
    return io.BytesIO(json.dumps({"count": count, "counted_by": "chat"}).encode())


def read_models(models_path, log, attempts=3, wait=2.0):
    """models.json, or None when it cannot be read.

    Every job reads the file when it starts, and the file may be rewritten while jobs start, so a
    job may catch it half-written: retry a few times. If it stays unreadable, the run goes on
    without a filter. That only matters for runs that need one, and theirs then fail visibly
    (HTTP 400, recorded as infrastructure failures and rerun) instead of every job crashing.
    """
    for attempt in range(attempts):
        try:
            return json.loads(Path(models_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(wait)
    log(f"[request_filter] cannot read {models_path} ({error!r}); running without a request filter")
    return None


def selected(environ=None, models_path=HERE / "models.json", log=print, wait=2.0):
    """The filter this run uses, or "" for none.

    The run is the models.json entry whose name RUN_NAME starts with (run names add the profile
    and set after a dot, e.g. ministral-3-3b-think.lab-smoke); its model must be MODEL.
    """
    environ = os.environ if environ is None else environ
    explicit = environ.get("REQUEST_FILTER")
    if explicit is not None:
        name = "" if explicit in ("", "none") else explicit
    else:
        run_name, model = environ.get("RUN_NAME", ""), environ.get("MODEL", "")
        if not run_name:
            return ""
        spec = read_models(models_path, log, wait=wait)
        if spec is None:
            return ""
        entries = [e for e in spec.get("runs", []) if run_name == e.get("name")
                   or run_name.startswith(f"{e.get('name')}.")]
        if not entries:
            return ""
        entry = max(entries, key=lambda e: len(e["name"]))
        name = entry.get("request_filter", "")
        if name and model and model != entry.get("model"):
            log(f"[request_filter] {run_name}: MODEL {model} is not {entry.get('model')}; not using {name}")
            return ""
    if name and name not in FILTERS:
        raise SystemExit(f"unknown request filter {name!r}; known: {', '.join(sorted(FILTERS))}")
    return name


class AnsweredReply(io.BytesIO):
    """The reply of an answering filter, with the parts of urlopen's response that wrappers read."""

    status = code = 200
    headers = None

    def getcode(self):
        return self.status

    def info(self):
        return self.headers


def install(name, log=None):
    """Wrap urllib.request.urlopen so the harness's model requests pass through the named filter."""
    rewrite = FILTERS[name]
    via_chat = TOKENIZE_VIA_CHAT.get(name)
    original = urllib.request.urlopen
    log = log or (lambda text: print(text, file=sys.stderr, flush=True))

    def urlopen(request, *args, **kwargs):
        if not isinstance(request, urllib.request.Request) or request.data is None:
            return original(request, *args, **kwargs)
        path = urllib.parse.urlsplit(request.full_url).path
        if path not in PATHS:
            return original(request, *args, **kwargs)
        if name in ANSWERING:
            try:
                reply = ANSWERING[name](path, json.loads(request.data), timeout=kwargs.get("timeout"))
            except Exception as exc:
                log(f"[request_filter] {name} {path}: {type(exc).__name__}: {str(exc)[:1500]}")
                raise
            return AnsweredReply(json.dumps(reply).encode())
        body = rewrite(path, json.loads(request.data))
        headers = dict(request.header_items())
        request = urllib.request.Request(request.full_url, data=json.dumps(body).encode(),
                                         headers=headers, method=request.get_method())
        try:
            if path == "/tokenize" and via_chat and via_chat(body):
                return count_via_chat(original, request.full_url, headers, body)
            return original(request, *args, **kwargs)
        except urllib.error.HTTPError as exc:
            # The harness records only "HTTP Error 400: Bad Request"; keep the server's reason in the job log.
            detail = exc.read().decode("utf-8", errors="replace")[:1500]
            log(f"[request_filter] {name} {path}: HTTP {exc.code} {detail}")
            raise

    urlopen.request_filter = name
    urllib.request.urlopen = urlopen
    return original


if hashlib.sha256(MINISTRAL_SYSTEM_PROMPT.encode()).hexdigest() != MINISTRAL_SYSTEM_PROMPT_SHA256:
    raise RuntimeError("MINISTRAL_SYSTEM_PROMPT no longer matches the model's SYSTEM_PROMPT.txt")
