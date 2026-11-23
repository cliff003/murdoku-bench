"""Answer the harness's model requests with Claude through the Anthropic Messages API.

A run selects it with REQUEST_FILTER=anthropic, and run_shard.sh's SERVE_MODE=api starts no vLLM.
Unlike mistral_think, this filter does not rewrite requests for a model server: it answers the
harness's /v1/chat/completions and /tokenize requests itself and returns OpenAI-shaped replies, so
murdoku_lab.evaluation.tools runs unchanged. The choices:

- Request: the first system message becomes the top-level system prompt; function tools become
  Anthropic tools without strict mode (no model gets constrained decoding); the tool messages of a
  turn become tool_result blocks of one user message, followed by any frame images. Sampling
  parameters, penalties, seed and chat_template_kwargs are dropped: Claude Opus 5.5 rejects sampling
  parameters. Thinking is adaptive with summarized display, effort is ANTHROPIC_EFFORT (default
  high), and the prompt is cached automatically (5-minute TTL).
- Reply: text blocks become content, non-empty thinking blocks become reasoning, and tool_use blocks
  become tool_calls. The content blocks also ride along in the message under "anthropic_content".
  The harness sends the message back unchanged, and later requests replay those blocks as they came,
  which thinking signatures require. Blocks that cannot be replayed (empty text, a thinking block cut
  off before its signature) are left out, and an assistant turn left with nothing is skipped.
- Earlier thinking stays in the history after the harness clears old turns. By default no
  block_binding is sent. Where the API enforces the preserved-thinking history check (this depends
  on the account and the model), set ANTHROPIC_BLOCK_BINDING=drop_block: the API then removes the
  thinking blocks that no longer match, on /tokenize and chat alike, and the ledger records the
  setting and any removals it reports.
- /tokenize is answered with count_tokens on the same request, which is free.
- Every Messages request is appended to ANTHROPIC_LEDGER (default $OUT/cost.jsonl) with its usage
  and cost at the model's prices (MODEL_PRICES; a model missing there is refused before any request).
  Once the ledger's cost reaches ANTHROPIC_BUDGET_USD, new requests fail, which ends their
  episodes as infrastructure failures.
- Before it is sent, every Messages request is also described in ANTHROPIC_AUDIT (default
  $OUT/requests.jsonl): hashes of the system prompt, the tools and each message, and an inventory of
  what the harness built and of what was sent (user text, images, tool calls, tool results).
  "conserved" is true when nothing was lost or changed on the way, and the tool calls replayed in
  each assistant turn are the ones the harness executed. `python anthropic_filter.py check-audit
  FILE...` also checks that each request of an episode only appended turns to the one before, or
  dropped its oldest turns (the harness's context clearing).
- A refusal (stop_reason "refusal") is logged and raised with REFUSAL_PREFIX. The harness records
  the exception, and run_episodes.py then recasts the episode as a model failure (termination
  "refusal", reward 0), which is counted in every rate and not rerun. There is no fallback model.

The API key comes from ANTHROPIC_API_KEY or, if that is unset, from the file named by
ANTHROPIC_KEY_FILE; with neither set, the first request fails with an error that names both. The key
is never logged or recorded.
If the harness environment does not have the SDK, ANTHROPIC_SDK_PATH names a site-packages directory
that does; it is appended to sys.path, so the environment's own packages keep priority.
"""

from __future__ import annotations

import datetime
import hashlib
import itertools
import json
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

# USD per token for Claude Opus 5.5, with cache writes at the 5-minute rate.
PRICES = {"input_tokens": 4e-6, "cache_creation_input_tokens": 5e-6,
          "cache_read_input_tokens": 0.2e-6, "output_tokens": 20e-6}
# USD per token by model (pricing page, 2026-11-17). Claude Fable 5.2 has no long-context surcharge.
MODEL_PRICES = {
    "claude-opus-5-5": PRICES,
    "claude-fable-5-2": {"input_tokens": 8e-6, "cache_creation_input_tokens": 10e-6,
                         "cache_read_input_tokens": 0.2e-6, "output_tokens": 40e-6},
}
BLOCK_BINDING_BETA = "thinking-binding-controls-2026-08-01"
# The fields each content block keeps when it is sent back; other block types are sent as they came.
REPLAY_FIELDS = {"text": ("type", "text"), "thinking": ("type", "thinking", "signature"),
                 "redacted_thinking": ("type", "data"), "tool_use": ("type", "id", "name", "input")}
FINISH_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "pause_turn": "stop", "tool_use": "tool_calls",
                  "max_tokens": "length", "model_context_window_exceeded": "length", "refusal": "content_filter"}
STREAM_ATTEMPTS = 3  # the SDK retries failed responses; this also retries streams that break midway
REFUSAL_PREFIX = "Claude declined the request"  # run_episodes.py looks for it in the harness's error event


def text_of(content):
    """The text of an OpenAI message content: a string, or a list whose text parts are joined."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") == "text")


def user_blocks(content):
    """Anthropic content blocks for an OpenAI user content: text, or text and base64 image_url parts."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content or []:
        kind = part.get("type")
        if kind == "text":
            if part.get("text"):
                blocks.append({"type": "text", "text": part["text"]})
        elif kind == "image_url":
            url = part["image_url"]["url"]
            if not url.startswith("data:") or ";base64," not in url:
                raise ValueError("only base64 data URLs are supported for images")
            media_type, data = url[len("data:"):].split(";base64,", 1)
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
        else:
            raise ValueError(f"unsupported content part {kind!r}")
    return blocks


def replay_blocks(blocks):
    """A reply's content blocks as they can be sent back: known fields only, unreplayable blocks left out."""
    kept = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text" and not block.get("text"):
            continue
        if kind in ("thinking", "redacted_thinking") and not (block.get("signature") or block.get("data")):
            continue  # cut off before its signature (max_tokens); the API would reject it
        fields = REPLAY_FIELDS.get(kind)
        kept.append({key: block[key] for key in fields if key in block} if fields else dict(block))
    return kept


def assistant_blocks(message):
    """The blocks of an assistant turn: the replayed ones, else its text and tool calls."""
    if "anthropic_content" in message:
        return message["anthropic_content"]
    blocks = [{"type": "text", "text": message["content"]}] if message.get("content") else []
    for call in message.get("tool_calls") or []:
        arguments = call["function"].get("arguments") or "{}"
        blocks.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"],
                       "input": json.loads(arguments) if isinstance(arguments, str) else arguments})
    return blocks


def convert_messages(messages):
    """(system, messages) for the Messages API from the harness's OpenAI-style messages."""
    system, out = None, []

    def add_user(blocks):
        if not blocks:
            return
        if out and out[-1]["role"] == "user":
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": "user", "content": list(blocks)})

    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "system":
            if index:
                raise ValueError("a system message is supported only at the start")
            system = text_of(message.get("content"))
        elif role == "assistant":
            blocks = assistant_blocks(message)
            if blocks:
                out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            add_user([{"type": "tool_result", "tool_use_id": message["tool_call_id"],
                       "content": text_of(message.get("content"))}])
        elif role == "user":
            add_user(user_blocks(message.get("content")))
        else:
            raise ValueError(f"unsupported role {role!r}")
    return system, out


def convert_tools(tools):
    converted = []
    for tool in tools or []:
        function = tool.get("function", tool)
        entry = {"name": function["name"],
                 "input_schema": function.get("parameters") or {"type": "object", "properties": {}}}
        if function.get("description"):
            entry["description"] = function["description"]
        converted.append(entry)
    return converted


def block_binding():
    """The thinking.block_binding behavior this run asks for ("drop_block"), or "" for the API's default."""
    return os.environ.get("ANTHROPIC_BLOCK_BINDING", "")


def request_params(body):
    """The parameters /tokenize and chat requests share: model, system, messages, tools, thinking."""
    system, messages = convert_messages(body.get("messages") or [])
    params = {"model": body["model"], "messages": messages,
              "thinking": {"type": "adaptive", "display": "summarized"}}
    if block_binding():
        params["thinking"]["block_binding"] = {"prefix_mismatch_behavior": block_binding()}
    if system:
        params["system"] = system
    tools = convert_tools(body.get("tools"))
    if tools:
        params["tools"] = tools
        choice = body.get("tool_choice")
        if choice not in (None, "auto", "none"):
            raise ValueError(f"tool_choice {choice!r} is not supported (Claude Opus 5.5 rejects forced tool use)")
        if choice:
            params["tool_choice"] = {"type": choice}
    return params


def chat_reply(message):
    """An OpenAI-style chat completion for a Messages API reply given as a plain dict."""
    blocks = message.get("content") or []
    text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
    reasoning = "\n\n".join(block["thinking"] for block in blocks
                            if block.get("type") == "thinking" and block.get("thinking"))
    calls = [{"id": block["id"], "type": "function",
              "function": {"name": block["name"], "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False)}}
             for block in blocks if block.get("type") == "tool_use"]
    reply = {"role": "assistant", "content": text, "anthropic_content": replay_blocks(blocks)}
    if reasoning:
        reply["reasoning"] = reasoning
    if calls:
        reply["tool_calls"] = calls
    usage = message.get("usage") or {}
    prompt = sum(usage.get(name) or 0 for name in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    output = usage.get("output_tokens") or 0
    stop = message.get("stop_reason")
    return {"id": message.get("id"), "object": "chat.completion", "model": message.get("model"),
            "choices": [{"index": 0, "message": reply, "finish_reason": FINISH_REASONS.get(stop, stop)}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output,
                      "anthropic": {name: usage.get(name) or 0 for name in PRICES}}}


def prices_for(model):
    """Per-token prices of a model. A model without prices is refused, so the budget never undercounts."""
    if model not in MODEL_PRICES:
        raise ValueError(f"no prices for {model!r} in anthropic_filter.MODEL_PRICES; add them before running it")
    return MODEL_PRICES[model]


def cost(usage, model="claude-opus-5-5"):
    return sum((usage.get(name) or 0) * price for name, price in prices_for(model).items())


def conversation_id(body):
    """A short stable id of an episode: the hash of its first user message."""
    first = next((m for m in body.get("messages") or [] if m.get("role") == "user"), {})
    return hashlib.sha256(text_of(first.get("content")).encode()).hexdigest()[:12]


def digest(value):
    """A short, stable hash of a JSON value (sorted keys)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _empty_inventory():
    return {"text_chars": 0, "images": [], "tool_uses": [], "tool_results": [], "tool_result_chars": 0,
            "assistant_turns": 0}


def _finish(inventory):
    for key in ("images", "tool_uses", "tool_results"):
        inventory[key] = {"count": len(inventory[key]), "sha": digest(inventory[key])}
    return inventory


def source_inventory(messages):
    """What the harness's messages carry besides the system prompt, the assistant turns that will be
    skipped (nothing replayable), and the assistant turns whose replayed tool calls are not the ones
    the harness executed."""
    inventory, skipped, mismatched = _empty_inventory(), 0, 0
    for message in messages:
        role = message.get("role")
        if role == "user":
            content = message.get("content")
            for part in [{"type": "text", "text": content}] if isinstance(content, str) else content or []:
                if part.get("type") == "text":
                    inventory["text_chars"] += len(part.get("text") or "")
                elif part.get("type") == "image_url":
                    inventory["images"].append(digest(part["image_url"]["url"].split(";base64,", 1)[-1]))
        elif role == "tool":
            inventory["tool_results"].append(message.get("tool_call_id"))
            inventory["tool_result_chars"] += len(text_of(message.get("content")))
        elif role == "assistant":
            blocks = assistant_blocks(message)
            if not blocks:
                skipped += 1
                continue
            replayed = [block.get("id") for block in blocks if block.get("type") == "tool_use"]
            mismatched += replayed != [call.get("id") for call in message.get("tool_calls") or []]
            inventory["assistant_turns"] += 1
            inventory["tool_uses"] += replayed
    return _finish(inventory), skipped, mismatched


def sent_inventory(messages):
    """The same inventory for the Messages API request that was built."""
    inventory = _empty_inventory()
    for message in messages:
        if message["role"] == "assistant":
            inventory["assistant_turns"] += 1
            inventory["tool_uses"] += [block.get("id") for block in message["content"] if block.get("type") == "tool_use"]
            continue
        for block in message["content"]:
            kind = block.get("type")
            if kind == "text":
                inventory["text_chars"] += len(block.get("text") or "")
            elif kind == "image":
                inventory["images"].append(digest(block["source"].get("data")))
            elif kind == "tool_result":
                inventory["tool_results"].append(block.get("tool_use_id"))
                inventory["tool_result_chars"] += len(text_of(block.get("content")))
    return _finish(inventory)


def audit_record(body, params):
    """One request described: hashes of what was sent, and whether it kept all the harness built."""
    messages = body.get("messages") or []
    system = text_of(messages[0].get("content")) if messages and messages[0].get("role") == "system" else ""
    source, skipped, mismatched = source_inventory(messages)
    sent = sent_inventory(params["messages"])
    return {"conversation": conversation_id(body),
            "turn": sum(m.get("role") == "assistant" for m in messages),
            "system_sha": digest(params.get("system") or ""), "system_chars": len(params.get("system") or ""),
            "tools": [tool["name"] for tool in params.get("tools", [])], "tools_sha": digest(params.get("tools", [])),
            "messages": [digest(message) for message in params["messages"]],
            "source": source, "sent": sent, "skipped_empty_assistant_turns": skipped,
            "replay_mismatches": mismatched,
            "conserved": (params.get("system") or "") == system and source == sent and not mismatched}


def history_change(old, new):
    """How one request's message hashes relate to the previous request's in the same episode.

    "appended": the old messages are a prefix of the new ones. "cleared": the first message (the
    puzzle) is kept and some of the oldest turns after it were dropped, the rest kept in order, as
    the harness's clearing does; when every old turn was dropped, none may come back. Else "edited".
    """
    if new[:len(old)] == old:
        return "appended"
    if new[:1] != old[:1]:
        return "edited"
    for start in range(2, len(old)):
        kept = old[start:]
        if new[1:1 + len(kept)] == kept:
            return "cleared"
    return "edited" if set(new[1:]) & set(old[1:]) else "cleared"


def check_audit(records):
    """Every request conserved, and each episode's requests only appended turns or dropped the oldest
    ones (the harness's clearing). Returns counts, with up to ten examples of anything else."""
    report = {"requests": len(records), "conversations": 0, "not_conserved": 0, "appended": 0, "cleared": 0,
              "system_changed": 0, "other_edits": 0, "examples": []}
    episodes = defaultdict(list)
    for record in records:
        episodes[record["conversation"]].append(record)
        if not record.get("conserved"):
            report["not_conserved"] += 1
            report["examples"].append({"conversation": record["conversation"], "seq": record.get("seq"),
                                       "problem": "content not conserved"})
    report["conversations"] = len(episodes)
    for conversation, requests in episodes.items():
        requests.sort(key=lambda record: record.get("seq") or 0)
        for before, after in zip(requests, requests[1:]):
            report["system_changed"] += before["system_sha"] != after["system_sha"]
            change = history_change(before["messages"], after["messages"])
            if change == "edited":
                report["other_edits"] += 1
                report["examples"].append({"conversation": conversation, "seq": after.get("seq"),
                                           "problem": "earlier turns edited"})
            else:
                report[change] += 1
    report["examples"] = report["examples"][:10]
    return report


class JsonlLog:
    """Records appended to a JSONL file from several threads (no file: nothing is written)."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.lock = threading.Lock()

    def add(self, record):
        if self.path:
            with self.lock, open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")


class Ledger:
    """Usage and cost of every Messages request, appended to a JSONL file, with a spending limit."""

    def __init__(self, path, budget):
        self.path = Path(path) if path else None
        self.budget = budget
        self.lock = threading.Lock()
        self.spent = 0.0
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.spent += json.loads(line).get("cost_usd", 0)

    def check(self):
        if self.budget is not None and self.spent >= self.budget:
            raise RuntimeError(f"anthropic budget reached: ${self.spent:.2f} spent of ${self.budget:.2f}")

    def add(self, record):
        with self.lock:
            self.spent += record.get("cost_usd", 0)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")


_state = {}
_state_lock = threading.Lock()
_sequence = itertools.count(1)  # orders the audit records of a process


def connection():
    """The shared SDK client, ledger and audit log, created on first use (only API runs need the SDK)."""
    with _state_lock:
        if not _state:
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                key_file = os.environ.get("ANTHROPIC_KEY_FILE")
                if not key_file:
                    raise RuntimeError("no API key: set ANTHROPIC_API_KEY, or ANTHROPIC_KEY_FILE to a file that "
                                       "holds the key")
                key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
            sdk_path = os.environ.get("ANTHROPIC_SDK_PATH")
            if sdk_path and sdk_path not in sys.path:
                sys.path.append(sdk_path)  # last, so the environment's own packages keep priority
            import anthropic
            out = os.environ.get("OUT")
            ledger_path = os.environ.get("ANTHROPIC_LEDGER") or (os.path.join(out, "cost.jsonl") if out else None)
            audit_path = os.environ.get("ANTHROPIC_AUDIT") or (os.path.join(out, "requests.jsonl") if out else None)
            budget = os.environ.get("ANTHROPIC_BUDGET_USD")
            _state["sdk"] = anthropic
            _state["client"] = anthropic.Anthropic(api_key=key,
                                                   max_retries=int(os.environ.get("ANTHROPIC_MAX_RETRIES", "8")))
            _state["ledger"] = Ledger(ledger_path, float(budget) if budget else None)
            _state["audit"] = JsonlLog(audit_path)
        return _state["sdk"], _state["client"], _state["ledger"], _state["audit"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def transient(sdk, exc):
    """Whether a failed request is worth sending again (network, rate limit, overload, server error)."""
    if isinstance(exc, sdk.APIConnectionError):
        return True
    if isinstance(exc, sdk.APIStatusError):
        if exc.status_code in (408, 409, 429) or exc.status_code >= 500:
            return True
        return any(word in str(exc).lower() for word in ("overloaded", "api_error"))
    return False


def answer(path, body, timeout=None):
    """Claude answers the harness's request through the Anthropic Messages API (see the module notes)."""
    sdk, client, ledger, audit = connection()
    if path == "/tokenize" and "prompt" in body:  # the completion form (the screenshot preflight's whitespace check)
        body = {"model": body["model"], "messages": [{"role": "user", "content": body["prompt"]}]}
    params = request_params(body)
    options = {"extra_headers": {"anthropic-beta": BLOCK_BINDING_BETA}} if block_binding() else {}
    if path == "/tokenize":
        return {"count": client.messages.count_tokens(**params, **options, timeout=timeout or 60).input_tokens}
    prices_for(params["model"])  # an unknown model is refused before anything is spent
    ledger.check()
    audit.add({"time": now(), "seq": next(_sequence), **audit_record(body, params)})
    effort = os.environ.get("ANTHROPIC_EFFORT", "high")
    request = dict(params, max_tokens=int(body["max_tokens"]), output_config={"effort": effort},
                   cache_control={"type": "ephemeral"})
    start = time.monotonic()
    for attempt in range(1, STREAM_ATTEMPTS + 1):
        try:
            with client.messages.stream(**request, **options, timeout=timeout or 3600) as stream:
                message = stream.get_final_message()
                request_id = stream.request_id
            break
        except sdk.APIError as exc:
            if attempt == STREAM_ATTEMPTS or not transient(sdk, exc):
                raise
            print(f"[anthropic_filter] attempt {attempt} failed ({type(exc).__name__}: {str(exc)[:300]}); retrying",
                  file=sys.stderr, flush=True)
            time.sleep(30 * attempt)
    reply = message.to_dict(mode="json")
    usage = reply.get("usage") or {}
    record = {"time": now(), "conversation": conversation_id(body),
              "turn": sum(m.get("role") == "assistant" for m in body.get("messages") or []),
              "model": reply.get("model"), "effort": effort, "max_tokens": request["max_tokens"],
              "stop_reason": reply.get("stop_reason"), "usage": {name: usage.get(name) or 0 for name in PRICES},
              "cost_usd": round(cost(usage, params["model"]), 6), "seconds": round(time.monotonic() - start, 1),
              "request_id": request_id}
    if reply.get("stop_reason") == "refusal":
        record["stop_details"] = reply.get("stop_details")
    if block_binding():
        record["block_binding"] = block_binding()
        record["input_transformations"] = reply.get("input_transformations") or []
    ledger.add(record)
    if reply.get("stop_reason") == "refusal":
        raise RuntimeError(f"{REFUSAL_PREFIX}: {json.dumps(reply.get('stop_details'))[:300]}")
    return chat_reply(reply)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "check-audit":
        raise SystemExit("usage: python anthropic_filter.py check-audit requests.jsonl [...]")
    report = check_audit([json.loads(line) for path in sys.argv[2:]
                          for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()])
    print(json.dumps(report, indent=2))
    sys.exit(1 if report["not_conserved"] or report["other_edits"] else 0)
