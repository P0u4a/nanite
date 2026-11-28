"""NNT1 inference provider for a local agent loop. Does not execute tools."""

from dataclasses import dataclass, field
import json
import re
import socket
import struct
from typing import Any, Callable, Iterable
from uuid import uuid4

MAGIC = b"NNT\x01"
HEADER = struct.Struct("<4sIIffHBB")
INFO = struct.Struct("<6I")
DONE = struct.Struct("<4I2Q")
NAME = re.compile(r"[a-zA-Z0-9_.-]{1,256}\Z")
QUOTE = '<|"|>'
ROLES = {"system": 0, "user": 1, "assistant": 2, "tool": 3, "raw": 4}
STOP = ("stop", "length", "tool_calls", "invalid_tool_call", "counted")


class NaniteError(RuntimeError):
    pass


@dataclass(frozen=True)
class Capabilities:
    architecture: int
    context: int
    model_context: int
    max_payload: int
    max_messages: int
    max_tools: int


@dataclass(frozen=True)
class Stats:
    prompt_tokens: int
    cached_tokens: int
    generated_tokens: int
    finish_reason: str
    prefill_ns: int
    decode_ns: int


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    # Native LFM strings can be ambiguous; preserve wire values for exact replay.
    _native: dict[str, str] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class Message:
    role: str
    content: str = ""
    thinking: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict[str, Any]


@dataclass(frozen=True)
class Completion:
    message: Message
    stats: Stats


def _name(value: str) -> bytes:
    if not NAME.fullmatch(value):
        raise ValueError(f"Invalid NNT1 tool or parameter name: {value!r}")
    return value.encode()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate argument key: {key}")
        obj[key] = value
    return obj


def _bad_constant(name):
    raise ValueError(f"Invalid JSON constant: {name}")


JSON = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_bad_constant)


def _gemma_native(value: Any) -> str:
    if isinstance(value, str):
        if QUOTE in value:
            raise ValueError("Gemma cannot replay its native quote delimiter inside a string argument")
        return QUOTE + value + QUOTE
    if isinstance(value, list):
        return "[" + ",".join(map(_gemma_native, value)) + "]"
    if isinstance(value, dict):
        # Native object keys may be bare identifiers; use the quote delimiter for other keys.
        return "{" + ",".join((k if NAME.fullmatch(k) else _gemma_native(k)) + ":" + _gemma_native(v)
                              for k, v in sorted(value.items())) + "}"
    return _json(value)


def _gemma_value(chunks: list[str | None]) -> Any:
    """Convert native quote events to JSON strings, then parse nested bare-key objects."""
    if chunks.count(None) % 2:
        raise ValueError("Unclosed Gemma string")
    segments: list[list[str]] = [[]]
    for chunk in chunks:
        if chunk is None:
            segments.append([])
        else:
            segments[-1].append(chunk)
    text = "".join(_json("".join(p)) if i % 2 else "".join(p) for i, p in enumerate(segments))
    i = 0

    def ws():
        nonlocal i
        while i < len(text) and text[i] in " \t\r\n":
            i += 1
        return text[i:i + 1]

    def eat(c):
        nonlocal i
        if ws() != c:
            raise ValueError(f"Expected {c!r} in Gemma argument")
        i += 1

    def value(depth=0):
        nonlocal i
        if depth > 64:
            raise ValueError("Argument nesting too deep")
        ch = ws()
        if ch not in ("{", "["):
            result, i = JSON.raw_decode(text, i)
            return result
        i += 1
        close = "}" if ch == "{" else "]"
        arr, pairs = [], []
        if ws() != close:
            while True:
                if ch == "{":
                    if ws() == '"':
                        key, i = JSON.raw_decode(text, i)
                    else:
                        m = re.match(r"[A-Za-z0-9_.-]+", text[i:])
                        if not m:
                            raise ValueError("Invalid Gemma object key")
                        key = m.group()
                        i += len(key)
                    eat(":")
                    pairs.append((key, value(depth + 1)))
                else:
                    arr.append(value(depth + 1))
                if ws() == close:
                    break
                eat(",")
        eat(close)
        return _unique(pairs) if ch == "{" else arr

    result = value()
    if ws():
        raise ValueError("Trailing argument data")
    return result


def _validators(tools: tuple[Tool, ...]):
    if not tools:
        return {}
    from jsonschema import Draft202012Validator
    from referencing import Registry

    result = {}
    for t in tools:
        if t.name in result:
            raise ValueError(f"Duplicate tool: {t.name}")
        Draft202012Validator.check_schema(t.schema)
        result[t.name] = Draft202012Validator(t.schema, registry=Registry())
    return result


def _finalize_call(arch: int, name: str, raw: dict[str, list[str | None]], validators) -> ToolCall:
    if name not in validators:
        raise NaniteError(f"Model called an undeclared tool: {name!r}")
    validator = validators[name]
    replay = {}
    try:
        if arch == 1:
            args = {k: _gemma_value(parts) for k, parts in raw.items()}
            replay = {k: "".join(QUOTE if p is None else p for p in parts) for k, parts in raw.items()}
            for key, parts in raw.items():
                # Delimiters also cannot occur across two text frame boundaries.
                if replay[key].count(QUOTE) != parts.count(None):
                    raise ValueError("Gemma emitted a literal native quote delimiter")
        else:
            props = validator.schema.get("properties", {})
            args = {}
            for k, parts in raw.items():
                val = "".join(parts)
                replay[k] = val
                args[k] = val  # LFM text is a string unless a schema requires a typed value.
                sub = validator.evolve(schema=props.get(k, validator.schema.get("additionalProperties", {})))
                if not sub.is_valid(val):
                    args[k] = JSON.decode(val.strip())
        if not validator.is_valid(args):
            err = next(validator.iter_errors(args))
            raise ValueError(err.message)
        _json(args)  # reject nonfinite values (including exponent overflow)
    except (TypeError, ValueError) as exc:
        raise NaniteError(f"Invalid arguments for {name!r}: {exc}") from exc
    return ToolCall(uuid4().hex, name, args, replay)


class Nanite:
    """Single in-flight completion per instance; close/cancel from another thread to abort."""

    def __init__(self, port: int = 8080, timeout: float | None = None):
        self._sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        try:
            self._sock.sendall(HEADER.pack(MAGIC, 0, 0, 0, 0, 0, 64, 0))
            kind, body = self._frame()
            if kind != 10 or len(body) != INFO.size:
                raise NaniteError("Server does not support NNT1 capability discovery")
            self.info = Capabilities(*INFO.unpack(body))
            if self.info.architecture not in (1, 2):
                raise NaniteError("Unrecognized NNT1 model architecture")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._sock.fileno() >= 0:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._sock.close()

    cancel = close  # Closing the transport is the NNT1 cancellation mechanism.

    def _read(self, size):
        body = bytearray(size)
        view = memoryview(body)
        while view:
            n = self._sock.recv_into(view)
            if not n:
                raise NaniteError("NNT1 connection closed before a terminal frame")
            view = view[n:]
        return bytes(body)

    def _frame(self):
        kind, reserved, size = struct.unpack("<BBH", self._read(4))
        if reserved:
            raise NaniteError("Invalid NNT1 frame header")
        return kind, self._read(size)

    def _request(self, messages, tools, cap, temp, repeat, top_k, flags):
        messages = tuple(messages)
        if not 1 <= len(messages) <= self.info.max_messages or len(tools) > self.info.max_tools:
            raise ValueError("NNT1 message or tool limit exceeded")
        p = bytearray(struct.pack("<HH", len(tools), len(messages)))
        for t in tools:
            name, desc, schema = _name(t.name), t.description.encode(), _json(t.schema).encode()
            p += struct.pack("<HHI", len(name), len(desc), len(schema)) + name + desc + schema
        arch = self.info.architecture
        calls: dict[str, int] = {}
        current: set[str] = set()
        for m in messages:
            if m.role != "tool":
                current.clear()
            ref = 0
            if m.role == "tool":
                if m.tool_call_id not in current:
                    raise ValueError("Tool result must identify a pending call on the preceding assistant turn")
                current.remove(m.tool_call_id)
                ref = calls[m.tool_call_id]
            b, think = m.content.encode(), m.thinking.encode()
            p += struct.pack("<BBHII", ROLES[m.role], len(m.tool_calls), ref, len(b), len(think)) + b + think
            for tc in m.tool_calls:
                if m.role != "assistant" or not tc.id or tc.id in calls:
                    raise ValueError("Invalid or duplicate tool-call ID")
                calls[tc.id] = len(calls) + 1
                current.add(tc.id)
                name = _name(tc.name)
                p += struct.pack("<HH", len(name), len(tc.arguments)) + name
                for key, val in tc.arguments.items():
                    k = _name(key)
                    if key in tc._native:
                        arg = tc._native[key]
                    elif arch == 1:
                        arg = _gemma_native(val)
                    else:
                        arg = val if isinstance(val, str) else _json(val)
                    v = arg.encode()
                    p += struct.pack("<HI", len(k), len(v)) + k + v
        if len(p) > self.info.max_payload:
            raise ValueError("NNT1 payload limit exceeded")
        hdr = HEADER.pack(MAGIC, len(p), cap, temp, repeat, top_k, flags | 16 | 32, 0)
        try:
            self._sock.sendall(hdr + p)
        except OSError:
            self.close()
            raise

    def count(self, messages: Iterable[Message], tools: Iterable[Tool] = (), *, thinking=True, preserve_thinking=False) -> int:
        flags = int(thinking) | (int(preserve_thinking) << 1) | 8
        result = self._complete(messages, tuple(tools), {}, 0, 0, 1, 1, flags, None)
        return result.stats.prompt_tokens

    def complete(self, messages: Iterable[Message], tools: Iterable[Tool] = (), *,
                 max_tokens=0, temperature=0.0, repeat_penalty=1.0, top_k=1,
                 thinking=True, preserve_thinking=False, reset_cache=False,
                 on_delta: Callable[[str, str], None] | None = None) -> Completion:
        tools = tuple(tools)
        flags = int(thinking) | (int(preserve_thinking) << 1) | (int(reset_cache) << 2)
        return self._complete(messages, tools, _validators(tools), max_tokens, temperature,
                              repeat_penalty, top_k, flags, on_delta)

    def _complete(self, messages, tools, validators, cap, temp, repeat, top_k, flags, on_delta):
        self._request(messages, tools, cap, temp, repeat, top_k, flags)
        raw_calls = []
        thinking, text = [], []
        call = key = None
        terminal = False
        try:
            while True:
                kind, payload = self._frame()
                if kind == 8:
                    terminal = True
                    p, cached, gen, stop, pre, dec = DONE.unpack(payload)
                    if stop == 3 or call is not None or key is not None:
                        raise NaniteError("Incomplete or malformed tool call; do not dispatch")
                    if stop >= len(STOP) or (stop == 2) != bool(raw_calls) or (stop == 4) != bool(flags & 8):
                        raise NaniteError("Inconsistent NNT1 terminal frame")
                    calls = tuple(_finalize_call(self.info.architecture, name, raw, validators) for name, raw in raw_calls)
                    return Completion(Message("assistant", "".join(text), "".join(thinking), calls),
                                      Stats(p, cached, gen, STOP[stop], pre, dec))
                if kind == 255:
                    err = payload.decode()
                    terminal = err not in ("PayloadTooLarge", "WorkspaceUnavailable")
                    raise NaniteError(err)
                data = payload.decode()
                if kind in (1, 2) and call is None:
                    (thinking if kind == 1 else text).append(data)
                    if on_delta is not None:
                        on_delta("thinking" if kind == 1 else "text", data)
                elif kind == 3 and call is None:
                    call = (data, {})
                elif kind == 4 and call is not None and key is None and data not in call[1]:
                    key = data
                    call[1][key] = []
                elif kind in (5, 9) and key is not None:
                    call[1][key].append(data if kind == 5 else None)
                elif kind == 6 and key is not None:
                    key = None
                elif kind == 7 and call is not None and key is None:
                    raw_calls.append(call)
                    call = None
                else:
                    raise NaniteError(f"Unexpected NNT1 frame: {kind}")
        finally:
            if not terminal:
                self.close()
