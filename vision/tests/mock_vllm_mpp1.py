#!/usr/bin/env python3
"""The scripted vLLM stand-in of tests/mock_vllm.py with the response styles MPP-1 must handle.

Standard library only (Python 3.9+). It subclasses mock_vllm.Mock and never changes mock_vllm.py:
probes, preflight requests (max_tokens 1), /tokenize and the episode script (turn 0 board, turn 1
place everyone + check + board, turn 2 submit) are the base mock's. Only the shape of an episode
answer depends on the style. Same command lines as mock_vllm.py:

    python3 mock_vllm_mpp1.py --port P --model M --queries FILE --asset-root DIR [--style S] [--image-tokens T]
    python3 mock_vllm_mpp1.py serve MODEL [vllm serve flags] --port P
        (queries, asset root, style and image tokens from MOCK_QUERIES, MOCK_ASSET_ROOT, MOCK_STYLE,
         MOCK_IMAGE_TOKENS)

MOCK_STYLE (or --style):
  native            the base mock: native tool calls, reasoning "mock" (default)
  think_in_content  native calls, content "<think>...</think>answer" and no reasoning field
  fallback          no native calls; the content holds the scripted calls as schema call literals,
                    one per line, inside a ```python fence on odd turns
  call_in_reasoning no native calls, empty content; the literals appear only in the reasoning
  unclosed_think    native calls, content opens <think> and never closes it
  flood             60 native murdoku(action="board") calls every turn (exhausts the action budget)
  invalid_literal   no native calls; content murdoku(action="teleport") (an enum value the schema lacks)
MOCK_IMAGE_TOKENS (or --image-tokens): "formula" (default, the Qwen formula of mock_vllm) or "fixed:N"
(every image costs N tokens, like a fixed-token processor), on /tokenize and chat usage alike.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mock_vllm  # noqa: E402
from mock_vllm import G, image_tokens  # noqa: E402

STYLES = ("native", "think_in_content", "fallback", "call_in_reasoning", "unclosed_think", "flood",
          "invalid_literal")
FLOOD_CALLS = 60


def literal(value):
    """A Python literal for a JSON value (the schema-call-literal/1 form)."""
    if value is True:
        return "True"
    if value is False:
        return "False"
    if value is None:
        return "None"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(literal(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(json.dumps(str(k)) + ": " + literal(v) for k, v in value.items()) + "}"
    raise TypeError(f"no literal for {type(value).__name__}")


def render_call(name, arguments):
    return name + "(" + ", ".join(f"{key}={literal(value)}" for key, value in arguments.items()) + ")"


def literals(calls):
    return [render_call(call["function"]["name"], json.loads(call["function"]["arguments"])) for call in calls]


def parse_image_tokens(value):
    value = (value or "formula").strip()
    if value == "formula":
        return None
    if value.startswith("fixed:"):
        n = int(value.split(":", 1)[1])
        if n < 0:
            raise ValueError("fixed image tokens must be >= 0")
        return n
    raise ValueError(f"MOCK_IMAGE_TOKENS {value!r}: use formula or fixed:N")


class MockMPP1(mock_vllm.Mock):
    def __init__(self, *args, style="native", image_tokens_mode="formula", **kwargs):
        super().__init__(*args, **kwargs)
        if style not in STYLES:
            raise SystemExit(f"mock: unknown MOCK_STYLE {style!r}; known: {', '.join(STYLES)}")
        self.style = style
        self.fixed_image_tokens = parse_image_tokens(image_tokens_mode)

    def count(self, payload):
        """mock_vllm.count_tokens, with every image at the fixed count when one is set."""
        total = mock_vllm.count_tokens(payload)
        if self.fixed_image_tokens is None:
            return total
        for part in mock_vllm._image_parts(payload.get("messages") or []):
            width, height = image_tokens.png_size(mock_vllm._image_bytes(part["image_url"]["url"]))
            total += self.fixed_image_tokens - image_tokens.formula_tokens(width, height)
        return total

    def tokenize(self, payload):
        reply = super().tokenize(payload)
        if self.fixed_image_tokens is not None and "messages" in payload:
            reply["count"] = self.count(payload) + self.break_tokenize
        return reply

    def _episode_request(self, payload):
        messages = payload.get("messages") or []
        system = next((m.get("content") for m in messages if m.get("role") == "system"), None)
        if not payload.get("tools") and system == G.SYSTEM:
            return False
        return payload.get("max_tokens") != 1

    def chat(self, payload):
        if self.style == "native" or not self._episode_request(payload):
            reply = super().chat(payload)
        else:
            reply = self.styled_chat(payload)
        if self.fixed_image_tokens is not None:
            usage = reply["usage"]
            usage["prompt_tokens"] = self.count(payload)
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return reply

    def styled_chat(self, payload):
        self._check_model(payload)
        messages = payload.get("messages") or []
        case_id = self.puzzles.episode_case(messages)
        turn = self.next_turn(messages)
        calls = mock_vllm.episode_calls(self.puzzles.cases[case_id]["murdoku_case"], turn)
        lines = literals(calls)
        message = {"role": "assistant", "content": "", "reasoning": None, "tool_calls": []}
        finish = "stop"
        if self.style == "think_in_content":
            message.update(content="<think>mock reasoning about the board</think>Calling the tools now.",
                           tool_calls=calls)
            finish = "tool_calls"
        elif self.style == "unclosed_think":
            message.update(content="<think>mock reasoning that never closes", tool_calls=calls)
            finish = "tool_calls"
        elif self.style == "fallback":
            body = "\n".join(lines)
            if turn % 2:
                body = "```python\n" + body + "\n```"
            message.update(content="I will use the tools.\n" + body, reasoning="mock")
        elif self.style == "call_in_reasoning":
            message.update(content="", reasoning="I should call:\n" + "\n".join(lines))
        elif self.style == "flood":
            flood = [mock_vllm._call(turn, i, {"action": "board"}) for i in range(FLOOD_CALLS)]
            message.update(tool_calls=flood, reasoning="mock")
            calls, finish = flood, "tool_calls"
        elif self.style == "invalid_literal":
            message.update(content='murdoku(action="teleport")', reasoning="mock")
        prompt = self.count(payload)
        completion = max(1, len(json.dumps(message)) // 4)
        self.log({"path": "/v1/chat/completions", "kind": "episode", "group": f"turn {turn}", "style": self.style,
                  "prompt_tokens": prompt, "images": len(mock_vllm._image_parts(messages)),
                  "max_tokens": payload.get("max_tokens")})
        return {
            "id": "chatcmpl-mock-mpp1", "object": "chat.completion", "model": self.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
        }


def build_server(port, model, queries, asset_root, *, style="native", image_tokens_mode="formula",
                 break_tokenize=0, http_error_group="", log=None, host="127.0.0.1", corrupt_cases=()):
    """A ready server (call serve_forever); port 0 picks a free port (server.server_address)."""
    mock = MockMPP1(model, mock_vllm.Puzzles(queries, asset_root), break_tokenize, http_error_group, log,
                    corrupt_cases, style=style, image_tokens_mode=image_tokens_mode)
    return mock_vllm.Server((host, port), mock_vllm.make_handler(mock))


def _take(argv, flag):
    if flag in argv:
        index = argv.index(flag)
        if index + 1 >= len(argv):
            raise SystemExit(f"mock: {flag} needs a value")
        value = argv[index + 1]
        del argv[index:index + 2]
        return value
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    style = _take(argv, "--style") or os.environ.get("MOCK_STYLE") or "native"
    mode = _take(argv, "--image-tokens") or os.environ.get("MOCK_IMAGE_TOKENS") or "formula"
    args = mock_vllm.parse_args(argv)
    server = build_server(args.port, args.model, args.queries, args.asset_root, style=style, image_tokens_mode=mode,
                          break_tokenize=args.break_tokenize, http_error_group=args.http_error_group, log=args.log,
                          host=args.host, corrupt_cases=[c for c in args.corrupt_cases.split(",") if c])
    print(f"[mock_vllm_mpp1] serving {args.model} on {args.host}:{server.server_address[1]} style {style}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
