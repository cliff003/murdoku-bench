#!/usr/bin/env python3
"""Text fallback tool calls for the msb-v2 MPP-1 protocol: grammar "schema-call-literal/1".

A model that cannot make a native function call may write the call in its answer, one call per
line, exactly as the tool schema names it, with keyword arguments and literal values only:

    murdoku(action="place", person="A", cell="c4")
    run_python(code="print(1 + 1)")
    murdoku(action="submit", placements={"A": "c4", "B": "a2", "V": "b3"}, murderer="A")

Grammar (exactly; the parser uses tokenize + ast + ast.literal_eval only, nothing is evaluated):
1. A candidate starts at the beginning of a physical line (after optional spaces/tabs) with an
   identifier that is one of tool_names(schemas), optional spaces, then "(". Lines that are only a
   code fence are ignored, so fenced calls count.
2. Its extent runs from the identifier until the opening parenthesis closes, as Python's tokenizer
   sees it (strings, including triple-quoted multi-line strings, are handled by the tokenizer). A
   tokenizer error (an unterminated string or call) is rejected "unterminated".
3. After the closing parenthesis the rest of that physical line may hold only whitespace and an
   optional ";", else the candidate is rejected "trailing_text".
4. ast.parse(slice, mode="eval") must give a Call of the tool's Name with keyword arguments only
   ("positional_args"), no * or ** ("starred"), each value accepted by ast.literal_eval and
   representable as JSON (str, int, float, bool, None, list, tuple -> list, dict with str keys);
   anything else is "non_literal". A repeated keyword or any other parse failure is "syntax".
   Every identifier in the slice (tool and keyword names) must be ASCII as written (Python would
   NFKC-normalise a fullwidth name to an ASCII one), else "syntax"; a number literal longer than
   MAX_NUMBER_CHARS characters is "non_literal" (so the verdict does not depend on the Python
   version's integer digit limit), and brackets nested deeper than MAX_NESTING are "syntax"
   (Python 3.12's tokenizer stops at 200 levels, 3.9's does not).
5. validate_arguments (a JSON-schema subset) must accept the arguments, else the candidate is
   rejected "schema: <reason>".
6. A call inside a string, or in the middle of a prose line, is not a call.

Scan bounds (implementation limits, part of the grammar): one candidate is tokenized over at most
MAX_CANDIDATE_CHARS characters and MAX_CANDIDATE_LINES physical lines (more than one turn's output
can hold, so they only matter for text that is not a model turn); a call that does not close within
them is rejected "unterminated" (near miss "scan_limit"). Once one extract_calls call has
tokenized MAX_SCAN_CHARS characters in total, later candidates are rejected "unterminated" without a
scan (near miss "scan_budget"). This keeps a degenerate repetition loop linear in the text length.

Near misses (diagnostics only, never executed): json_object_arg, positional_args, inside_string,
mid_line, fence_prefix (a call written right after an opening fence on the same line), and
tool_call_markup, json_block, action_line, unknown_name; scan_limit and scan_budget record where
the scan bounds cut a candidate short.

split_think_text splits <think>...</think> (or [THINK]...[/THINK]) out of a message's content.

Standard library only, Python 3.9+. Importing this module has no side effects.
"""

from __future__ import annotations

import ast
import bisect
import json
import keyword
import math
import re
import threading
import tokenize
import warnings
from collections import Counter

GRAMMAR = "schema-call-literal/1"
DEFAULT_THINK_TAGS = (("<think>", "</think>"), ("[THINK]", "[/THINK]"))
NEAR_MISS_CATEGORIES = (
    "json_object_arg",
    "positional_args",
    "inside_string",
    "mid_line",
    "fence_prefix",
    "tool_call_markup",
    "json_block",
    "action_line",
    "unknown_name",
)
SCAN_BOUND_CATEGORIES = ("scan_limit", "scan_budget")  # near misses recorded where the scan bounds cut in
REJECT_REASONS = ("unterminated", "trailing_text", "positional_args", "starred", "non_literal", "syntax",
                  "schema", "max_calls")
# Bare verbs that models write as if they were functions (submit(...), place(...)).
MAX_CANDIDATE_CHARS = 1000000   # above what one turn can hold (81,920 tokens): a written call is never cut
MAX_CANDIDATE_LINES = 100000
MAX_SCAN_CHARS = 1000000        # total per extract_calls: keeps a degenerate repetition loop linear
MAX_NESTING = 100
MAX_NUMBER_CHARS = 100
LOOKALIKE_NAMES = frozenset({"submit", "place", "unplace", "mark", "unmark", "board", "check", "solve"})

_ASCII_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_LINE_CALL = re.compile(r"[ \t]*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)[ \t]*\(")
_TRAILING_OK = re.compile(r"[ \t]*;?[ \t]*\r?\Z")
_FENCE_PREFIX = re.compile(r"[ \t]*`{3,}[A-Za-z0-9_+.-]*[ \t]*\Z")
_MARKUP = re.compile(r"<tool_call>|\[TOOL_CALLS\]|<\|tool_call\|>")
_JSON_ACTION = re.compile(r"\{\s*[\"']action[\"']\s*:")
_ACTION_LINE = re.compile(r"^[ \t]*ACTION:", re.M)
_FIRST_KW_ACTION = re.compile(r"\(\s*action\s*=")
_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSE = {")", "]", "}"}
_WARNINGS_LOCK = threading.Lock()


def _quiet(function, *args, **kwargs):
    """function(*args) without the SyntaxWarning / DeprecationWarning that ast.parse prints for an
    invalid escape (a backslash before a brace) in a model's string: the verdict never writes to stderr."""
    with _WARNINGS_LOCK, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


# ----------------------------------------------------------------------------- schemas

def _schema_body(schema):
    if isinstance(schema, dict) and isinstance(schema.get("function"), dict):
        return schema["function"]  # {"type": "function", "function": {...}} request shape
    return schema if isinstance(schema, dict) else {}


def tool_names(schemas) -> list:
    """The tool names of a row's tool_schemas (lab shape or request shape), in order."""
    names = []
    for schema in schemas or []:
        name = _schema_body(schema).get("name")
        if isinstance(name, str) and name and name not in names:
            names.append(name)
    return names


def _schema_for(name, schemas):
    for schema in schemas or []:
        body = _schema_body(schema)
        if body.get("name") == name:
            return body
    return None


_JSON_TYPES = ("null", "boolean", "integer", "number", "string", "array", "object")


def _json_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _is_type(value, name):
    actual = _json_type(value)
    if name == "number":
        return actual in ("integer", "number")
    if name == "integer":
        return actual == "integer" or (actual == "number" and math.isfinite(value) and float(value).is_integer())
    return actual == name


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _short(value, limit=40):
    text = json.dumps(value, ensure_ascii=False) if _json_type(value) in _JSON_TYPES else repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _validate(value, schema, path):
    where = path or "arguments"
    if not isinstance(schema, dict):
        return None
    expected = schema.get("type")
    if expected is not None:
        names = expected if isinstance(expected, list) else [expected]
        if not any(_is_type(value, name) for name in names):
            return f"{where}: expected {'/'.join(str(n) for n in names)}, got {_json_type(value)}"
    if "enum" in schema and not any(_canonical(value) == _canonical(option) for option in schema["enum"]):
        options = ", ".join(str(option) for option in schema["enum"])
        return f"{where}: {_short(value)} is not one of {options}"
    if isinstance(value, str) and isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
        return f"{where}: longer than {schema['maxLength']} characters"
    if _json_type(value) in ("integer", "number"):
        if "exclusiveMinimum" in schema and not value > schema["exclusiveMinimum"]:
            return f"{where}: must be > {schema['exclusiveMinimum']}"
        if "minimum" in schema and not value >= schema["minimum"]:
            return f"{where}: must be >= {schema['minimum']}"
        if "exclusiveMaximum" in schema and not value < schema["exclusiveMaximum"]:
            return f"{where}: must be < {schema['exclusiveMaximum']}"
        if "maximum" in schema and not value <= schema["maximum"]:
            return f"{where}: must be <= {schema['maximum']}"
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            problem = _validate(item, schema["items"], f"{where}[{index}]")
            if problem:
                return problem
    if isinstance(value, dict):
        for required in schema.get("required") or []:
            if required not in value:
                return f"{where}: missing required {required!r}"
        properties = schema.get("properties") or {}
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            if key in properties:
                problem = _validate(item, properties[key], child)
            elif extra is False:
                problem = f"{where}: unexpected property {key!r}"
            elif isinstance(extra, dict):
                problem = _validate(item, extra, child)
            else:
                problem = None
            if problem:
                return problem
    return None


def validate_arguments(name, arguments, schemas):
    """None when the arguments satisfy the tool's parameter schema, else a short reason."""
    schema = _schema_for(name, schemas)
    if schema is None:
        return f"unknown tool {name!r}"
    if not isinstance(arguments, dict):
        return "arguments: expected object, got " + _json_type(arguments)
    parameters = schema.get("parameters")
    if not isinstance(parameters, dict):
        parameters = {"type": "object"}
    return _validate(arguments, parameters, "")


# ----------------------------------------------------------------------------- literals

def _to_json(value):
    """value as a JSON-representable structure (tuple -> list); ValueError otherwise."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float")
        return value
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("non-string dict key")
            out[key] = _to_json(item)
        return out
    raise ValueError(f"{type(value).__name__} is not JSON")


def _py_literal(value):
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(int(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float has no literal")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_py_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("non-string dict key has no JSON literal")
            items.append(json.dumps(key, ensure_ascii=False) + ": " + _py_literal(item))
        return "{" + ", ".join(items) + "}"
    raise ValueError(f"{type(value).__name__} has no literal")


def _identifier(name):
    return isinstance(name, str) and bool(_ASCII_IDENTIFIER.match(name)) and not keyword.iskeyword(name)


def render_literal(name, arguments) -> str:
    """The schema call literal of a call: extract_calls(render_literal(n, a)) gives back n and a.

    ValueError when the call cannot be written in the grammar (a name or argument key that is not
    an ASCII Python identifier, or a value that is not JSON)."""
    if not _identifier(name):
        raise ValueError(f"tool name {name!r} is not an ASCII identifier")
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    parts = []
    for key, value in arguments.items():
        if not _identifier(key):
            raise ValueError(f"argument name {key!r} is not an ASCII identifier")
        parts.append(f"{key}={_py_literal(value)}")
    return f"{name}({', '.join(parts)})"


# ----------------------------------------------------------------------------- scanning

class _Lines:
    """Physical lines split on "\\n" only (the way io.StringIO.readline and tokenize see them)."""

    def __init__(self, text):
        self.text = text
        self.starts = [0]
        for match in re.finditer("\n", text):
            self.starts.append(match.end())

    def index(self, offset):
        lo, hi = 0, len(self.starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def end(self, index):
        """Offset of the end of line index (before its newline)."""
        if index + 1 < len(self.starts):
            return self.starts[index + 1] - 1
        return len(self.text)


def _tokenize_error(message):
    message = str(message)
    return "unterminated" if ("unterminated" in message or "EOF" in message) else "syntax"


def _scan_limit(text, lines, start):
    """Offset where the scan of a candidate starting at start stops (the candidate bounds)."""
    last_line = min(len(lines.starts) - 1, lines.index(start) + MAX_CANDIDATE_LINES - 1)
    return min(len(text), start + MAX_CANDIDATE_CHARS, lines.end(last_line))


def _scan_call(text, lines, start, limit=None, progress=None):
    """Tokenize text[start:limit] (an identifier followed by "("): (end, string_spans, error, flags).

    end is the offset just after the parenthesis that closes the call; error is None, "unterminated"
    or "syntax" (then end is None). flags holds "non_ascii_name" and "long_number" when a NAME or
    NUMBER token of the call breaks the grammar's identifier or number rule. progress (a list) gets
    the offset up to which the tokenizer read the text (both tokenizers read line by line; the scan
    budget charges that much)."""
    first_line = lines.index(start)
    stack = []
    strings = []
    fstring_starts = []
    flags = set()
    limit = len(text) if limit is None else limit
    position = [start]

    def reader():  # io.StringIO(text[start:limit]).readline without copying the rest of the text
        if position[0] >= limit:
            return ""
        newline = text.find("\n", position[0], limit)
        end = limit if newline < 0 else newline + 1
        line = text[position[0]:end]
        position[0] = end
        return line

    try:
        return _scan_tokens(reader, _offset_of(lines, start, first_line), stack, strings, fstring_starts, flags)
    finally:
        if progress is not None:
            progress[:] = [position[0]]


def _offset_of(lines, start, first_line):
    def offset(position):
        row, col = position
        if row == 1:
            return start + col
        return lines.starts[first_line + row - 1] + col

    return offset


def _scan_tokens(reader, offset, stack, strings, fstring_starts, flags):
    try:
        for token in tokenize.generate_tokens(reader):
            kind, value = token.type, token.string
            if kind == tokenize.ERRORTOKEN:
                if value[:1] in ("'", '"'):
                    return None, strings, "unterminated", flags
                continue
            if fstring_starts:
                pass  # inside an f-string (3.12 tokens): the call is non_literal anyway, as on 3.9
            elif kind == tokenize.NAME and not value.isascii():
                flags.add("non_ascii_name")
            elif kind == tokenize.NUMBER and len(value) > MAX_NUMBER_CHARS:
                flags.add("long_number")
            if kind == tokenize.STRING:
                strings.append((offset(token.start), offset(token.end)))
            elif tokenize.tok_name.get(kind) == "FSTRING_START":
                fstring_starts.append(offset(token.start))
            elif tokenize.tok_name.get(kind) == "FSTRING_END" and fstring_starts:
                strings.append((fstring_starts.pop(), offset(token.end)))
            elif kind == tokenize.OP and value in _OPEN:
                if len(stack) >= MAX_NESTING:
                    return None, strings, "syntax", flags
                stack.append(_OPEN[value])
            elif kind == tokenize.OP and value in _CLOSE:
                if not stack or stack[-1] != value:
                    return None, strings, "syntax", flags
                stack.pop()
                if not stack:
                    return offset(token.end), strings, None, flags
            elif kind == tokenize.ENDMARKER:
                break
    except (tokenize.TokenError, SyntaxError) as exc:
        return None, strings, _tokenize_error(exc), flags
    except (ValueError, RecursionError, MemoryError):
        return None, strings, "syntax", flags
    return None, strings, "unterminated", flags


def _triple_regions(text):
    """(start, end) spans of closed triple-quoted strings, found by a small lexer over the whole text.

    Single-line strings end at the end of their line (prose apostrophes cannot open a region) and
    "#" starts a comment. A triple quote that never closes masks nothing."""
    regions = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "#":
            nl = text.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        if ch in ("'", '"'):
            if text.startswith(ch * 3, i):
                quote = ch * 3
                j = i + 3
                while True:
                    k = text.find(quote, j)
                    if k < 0:
                        j = -1
                        break
                    backslashes = 0
                    m = k - 1
                    while m >= i + 3 and text[m] == "\\":
                        backslashes += 1
                        m -= 1
                    if backslashes % 2 == 0:
                        j = k + 3
                        break
                    j = k + 1
                if j < 0:
                    i += 3
                    continue
                regions.append((i, j))
                i = j
                continue
            j = i + 1
            while j < n and text[j] != "\n":
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == ch:
                    break
                j += 1
            i = j + 1
            continue
        i += 1
    return regions


class _Spans:
    """Membership tests over (start, end) spans in O(log n): the union of the spans, merged once (f-string
    spans may contain the spans of strings nested in them). inside() tests the open intervals
    start < p < end, within() the half-open ones start <= p < end, exactly like any() over the spans."""

    def __init__(self, spans):
        self.open = self._merge(spans, touching=False)
        self.half = self._merge(spans, touching=True)
        self.open_starts = [s for s, _e in self.open]
        self.half_starts = [s for s, _e in self.half]

    @staticmethod
    def _merge(spans, touching):
        merged = []
        for start, end in sorted(spans):
            if start >= end:
                continue
            if merged and (start < merged[-1][1] or (touching and start == merged[-1][1])):
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged

    def inside(self, position):
        index = bisect.bisect_left(self.open_starts, position) - 1
        return index >= 0 and position < self.open[index][1]

    def within(self, position):
        index = bisect.bisect_right(self.half_starts, position) - 1
        return index >= 0 and position < self.half[index][1]


def extract_calls(text, schemas, *, max_calls: int = 64) -> dict:
    """Schema call literals in text (grammar schema-call-literal/1).

    Returns {"calls": [{"name", "arguments", "span": [start, end], "literal"}],   executable, in order
             "rejected": [{"name", "span", "literal", "reason"}],                 looked like a call
             "near_misses": {category: count}}                                     diagnostics only
    """
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)
    names = tool_names(schemas)
    name_set = set(names)
    lower_names = {name.lower() for name in names}
    lines = _Lines(text)
    triple = _Spans(_triple_regions(text) if ("'''" in text or '"""' in text) else [])
    calls, rejected = [], []
    near = Counter()
    candidate_starts = set()
    tool_extents = []
    nontool_strings = []
    consumed = 0
    budget = MAX_SCAN_CHARS
    for index, line_start in enumerate(lines.starts):
        if line_start < consumed:
            continue
        line_end = lines.end(index)
        match = _LINE_CALL.match(text, line_start, line_end)
        if not match:
            continue
        ident = match.group(1)
        start = match.start(1)
        if triple.inside(start):
            continue
        limit = _scan_limit(text, lines, start)
        progress = [start]
        if budget <= 0:
            near["scan_budget"] += 1
            if ident in name_set:
                candidate_starts.add(start)
                rejected.append({"name": ident, "span": [start, line_end],
                                 "literal": text[start:line_end], "reason": "unterminated"})
                tool_extents.append((start, line_end))
                consumed = line_end
            continue
        if ident in name_set:
            candidate_starts.add(start)
            end, _strings, error, flags = _scan_call(text, lines, start, limit, progress)
            budget -= progress[0] - start
            if error == "unterminated" and limit < len(text):
                near["scan_limit"] += 1
            if error is not None:
                rejected.append({"name": ident, "span": [start, line_end],
                                 "literal": text[start:line_end], "reason": error})
                tool_extents.append((start, line_end))
                consumed = line_end
                continue
            literal = text[start:end]
            tool_extents.append((start, end))
            end_line = lines.index(end - 1)
            consumed = lines.end(end_line)
            item, category = _judge(ident, literal, text[end:lines.end(end_line)], schemas, flags)
            if category:
                near[category] += 1
            if "reason" in item:
                item["span"] = [start, end]
                rejected.append(item)
            elif len(calls) >= max_calls:
                rejected.append({"name": ident, "span": [start, end], "literal": literal, "reason": "max_calls"})
            else:
                item["span"] = [start, end]
                calls.append(item)
            continue
        # Not a tool name: diagnose look-alikes, and mask the strings of a well-formed call (print(...)).
        base = ident.rsplit(".", 1)[-1]
        if (base in name_set or ident.lower() in lower_names or base.lower() in LOOKALIKE_NAMES
                or _FIRST_KW_ACTION.match(text, match.end() - 1, line_end)):
            near["unknown_name"] += 1
        end, strings, error, _flags = _scan_call(text, lines, start, limit, progress)
        budget -= progress[0] - start
        if error is None:
            try:
                _quiet(ast.parse, text[start:end], mode="eval")
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                continue
            nontool_strings.extend(strings)
            consumed = lines.end(lines.index(end - 1))
    tool_spans, string_spans = _Spans(tool_extents), _Spans(nontool_strings)
    if names:
        pattern = re.compile(r"(?<![A-Za-z0-9_.])(" + "|".join(re.escape(n) for n in names) + r")[ \t]*\(")
        for match in pattern.finditer(text):
            position = match.start(1)
            if position in candidate_starts or tool_spans.within(position):
                continue
            if triple.inside(position) or string_spans.within(position):
                near["inside_string"] += 1
                continue
            prefix = text[lines.starts[lines.index(position)]:position]
            near["fence_prefix" if _FENCE_PREFIX.match(prefix) else "mid_line"] += 1
    near["tool_call_markup"] += len(_MARKUP.findall(text))
    near["action_line"] += len(_ACTION_LINE.findall(text))
    near["json_block"] += sum(1 for m in _JSON_ACTION.finditer(text) if not tool_spans.within(m.start()))
    return {"calls": calls, "rejected": rejected, "near_misses": {k: v for k, v in sorted(near.items()) if v}}


def _judge(name, literal, rest_of_line, schemas, flags=()):
    """(call or rejection without span, near-miss category or None) for one complete candidate."""

    def reject(reason, category=None):
        return {"name": name, "literal": literal, "reason": reason}, category

    if not _TRAILING_OK.match(rest_of_line):
        return reject("trailing_text")
    if "non_ascii_name" in flags:
        return reject("syntax")
    if "long_number" in flags:
        return reject("non_literal")
    try:
        tree = _quiet(ast.parse, literal, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return reject("syntax")
    call = tree.body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != name:
        return reject("syntax")
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
        return reject("starred")
    if call.args:
        return reject("positional_args", "json_object_arg" if isinstance(call.args[0], ast.Dict) else "positional_args")
    seen = set()
    arguments = {}
    for kw in call.keywords:
        if kw.arg in seen:
            return reject("syntax")
        seen.add(kw.arg)
        try:
            arguments[kw.arg] = _to_json(_quiet(ast.literal_eval, kw.value))
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return reject("non_literal")
    problem = validate_arguments(name, arguments, schemas)
    if problem:
        return reject("schema: " + problem)
    return {"name": name, "arguments": arguments, "literal": literal}, None


def has_call_intent(text, schemas) -> bool:
    """Lenient detector of an attempted tool call in text (the P0b recall denominator only)."""
    if not text:
        return False
    names = tool_names(schemas)
    if names:
        if re.search(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(n) for n in names) + r")[ \t]*\(", text):
            return True
        if re.search(r"[\"']name[\"']\s*:\s*[\"'](" + "|".join(re.escape(n) for n in names) + r")[\"']", text):
            return True
    return bool(_MARKUP.search(text) or _JSON_ACTION.search(text) or _ACTION_LINE.search(text))


# ----------------------------------------------------------------------------- think split

def _text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(part.get("text", "") for part in value
                       if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str))
    return str(value)


def _remove_tags(text, tags):
    for open_tag, close_tag in tags:
        text = text.replace(open_tag, "").replace(close_tag, "")
    return text


def _join(first, second):
    return "\n".join(part for part in (first, second) if part)


def split_think_text(content, reasoning, tags=DEFAULT_THINK_TAGS) -> dict:
    """{"content", "reasoning", "kind"}: the answer text without think blocks.

    closed:   content holds a closing tag; content = the text after the LAST closing tag (stripped),
              reasoning = existing reasoning + "\\n" + the text before it without its tags.
    unclosed: content opens a think block that never closes; content = "", reasoning gets all of it.
    none:     no tag; both unchanged."""
    content = _text(content)
    reasoning = _text(reasoning)
    pairs = [tuple(pair) for pair in (tags or ())]
    last = None
    for _open_tag, close_tag in pairs:
        position = content.rfind(close_tag)
        if position >= 0 and (last is None or position > last[0]):
            last = (position, close_tag)
    if last is not None:
        position, close_tag = last
        before = _remove_tags(content[:position], pairs).strip()
        return {"content": content[position + len(close_tag):].strip(),
                "reasoning": _join(reasoning, before), "kind": "closed"}
    if any(open_tag in content for open_tag, _close in pairs):
        return {"content": "", "reasoning": _join(reasoning, _remove_tags(content, pairs).strip()), "kind": "unclosed"}
    return {"content": content, "reasoning": reasoning, "kind": "none"}
