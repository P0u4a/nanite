# Nanite

Nanite is a small, single-worker inference server for Apple Silicon and Metal 4. It serves text, reasoning, and tool calls over **NNT1** on `127.0.0.1`. There is no HTTP endpoint.

## Supported models (more to come)

Each build targets one checkpoint layout:

| Build option | Supported GGUF | Model context (prompt + completion) |
| --- | --- | ---: |
| `-Darch=gemma4` (default) | [`google/gemma-4-E4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf) / `gemma-4-E4B_q4_0-it.gguf` | 131,072 tokens |
| `-Darch=lfm3` | [`LiquidAI/LFM3-1.7B-GGUF`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) / `LFM3-1.7B-QAD-Q4_0.gguf` | 262,144 tokens |

## Build and run

Use Zig 0.17 and a macOS release with Metal 4.

```sh
zig build -Darch=lfm3
MODEL=$(hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-QAD-Q4_0.gguf)
./zig-out/bin/nanite serve --model "$MODEL" --max-seq 262144 --port 8080
./zig-out/bin/nanite client --port 8080 'What is 19 * 23?'
```

Without `--model`, Nanite looks for the matching checkpoint under `~/.cache/huggingface/hub`. An explicit missing path is an error. The loader checks the architecture, model metadata, and ordered tensor names/shapes/types and extents before dispatching Metal. Arbitrary quantizations, reordered tensor layouts, and multimodal projectors are not supported.

The default context is 8,192 tokens. Larger contexts require more KV memory (LFM3 allocates about 3 GiB of KV/state at 256K). Long cold prefill is expensive, even when the full context fits. Use the same system prompt, tools, and unchanged conversation prefix across turns to reuse model state.

## Using Nanite from an agent harness

### Pi (native NNT1)

Start Nanite, then load [`clients/pi/index.ts`](clients/pi/index.ts) in Pi 1.7+:

```sh
NANITE_PORT=8080 pi -e ./clients/pi/index.ts --model nanite/lfm3-1.7b --thinking low
# For the Gemma build: --model nanite/gemma4-e4b
```

No credentials, Python process, HTTP bridge, or extra npm dependencies. Pi discovers the running model and context from Nanite, streams text and reasoning, validates complete tool calls, replays tool results, and closes the TCP request on cancellation. Pi owns tool execution and compaction. Thinking is on/off at the wire level; selecting a non-off Pi level enables it, but does not set a separate thinking budget. Start Nanite before selecting the model, or use `/reload` after switching server models. For automatic loading, place the entire `clients/pi/` directory under `~/.pi/agent/extensions/nanite/`.

### Python

[`clients/nnt1.py`](clients/nnt1.py) is a Python 3.10+ provider client. It supports capability discovery, exact rendered prompt counting, streaming text/reasoning callbacks, cancellation, and typed tool call replay. Install `jsonschema` for tool calls (`python3 -m pip install -r clients/requirements.txt`). The client validates model calls and exposes them only after the terminal frame; the harness still owns tool execution, permissions, retries, and transcript compaction.

```python
# PYTHONPATH=clients python3 your_agent.py
from nnt1 import Message, Nanite, Tool

lookup = Tool("lookup_color", "Look up a label's color.", {
    "type": "object", "properties": {"label": {"type": "string"}},
    "required": ["label"], "additionalProperties": False,
})
history = [Message("user", "Use lookup_color to find the color of label demo.")]
with Nanite() as model:
    budget_left = model.info.context - model.count(history, [lookup])
    if budget_left == 0:
        raise ValueError("Compact the transcript before continuing")
    first = model.complete(history, [lookup], max_tokens=min(512, budget_left))
    if first.message.tool_calls:
        history.append(first.message)
        for call in first.message.tool_calls:
            # Replace this mock result with your harness's approved tool execution.
            history.append(Message("tool", '{"color":"blue"}', tool_call_id=call.id))
        print(model.complete(history, [lookup]).message.content)
```

One request may be in flight per connection. Idle connections do not occupy the inference worker; active requests are serialized. `cancel()` closes the connection and stops server work at a decode step or prefill chunk boundary. Reconnect for the next turn. The server does not promise tenant isolation and should not be exposed to an untrusted network. Partial requests have a 5-second read deadline, blocked writes have a 2-second socket timeout, and idle connections expire after 5 minutes.

## Inference and memory

- Weights are memory-mapped into a Metal buffer without copying. The tokenizers reference strings directly in the mapped GGUF and use packed lookup tables.
- Model-specific kernels implement chunked prefill, grouped-query and sliding-window attention, LFM3 short convolutions, double-buffered decode, and exact on-device top-k sampling (up to 64).
- One live KV sequence and its checkpoints are reused across requests with matching prefixes. A bounded index stores 128-bit BLAKE3 fingerprints of 256-token blocks, exact recent token IDs, and checkpoint fingerprints. The index and the last-64 repetition history work across the entire configured context.
- Permanent application-owned overhead is compile-time checked to remain **under 1,000,000 bytes** for both engines: about **940 KiB for Gemma** and **930 KiB for LFM3** including serving bookkeeping. This is the static state and permanent GPU scratch, not process RSS; it excludes model weights, KV/recurrent state and checkpoints, driver/runtime allocations, and transient scratch.
- [`src/arena.zig`](src/arena.zig) places aligned scratch regions at compile time with deterministic first-fit and explicit dispatch lifetimes. Zig allocations and embedded Metal source use the same offsets. The build checks the tuned layout; no allocator or planner runs during inference. This covers engine scratch and prefill layouts, not GGUF weights, context-sized KV, or Metal threadgroup-local memory.
- The receive buffer and parsed request views are demand-paged and unmapped after tokenization. The rendered-token workspace is unmapped after prefill. Temporary GPU scratch is also released before decode. There is no application heap allocator. A full-sized request can temporarily exceed 1 MB, even excluding KV.

## NNT1 wire protocol

Integers and floats are little-endian. A `24`-byte header is followed by `payload_bytes`:

```text
Header        magic[4]="NNT\x01", payload_bytes:u32, max_tokens:u32,
              temp:f32, repeat_penalty:f32, top_k:u16, flags:u8, n_msgs:u8
Payload       n_tools:u16, extended_n_msgs:u16
Tool          name_len:u16, desc_len:u16, schema_len:u32, name, description, schema_json
Message       role:u8, n_tool_calls:u8, tool_ref:u16, content_len:u32, thinking_len:u32,
              content, thinking, ToolCall[n_tool_calls]
ToolCall      name_len:u16, n_params:u16, name, Parameter[n_params]
Parameter     key_len:u16, value_len:u32, key, value
```

- Roles: `0` system, `1` user, `2` assistant, `3` tool, `4` raw. Content and values are UTF-8; tool names and top-level parameter names use 1–256 ASCII letters, digits, `_`, `-`, or `.`. Raw mode is for trusted preformatted prompts. Tool schemas guide generation; the server does not constrain sampling to a schema.
- Flags: `0x01` enable thinking; `0x02` preserve thinking; `0x04` reset prefix cache; `0x08` count rendered tokens without GPU execution or changing the cache; `0x10` use extended message count and result references; `0x20` use model-native argument replay; `0x40` query server capabilities.
- Legacy messages use `n_msgs` and zero `extended_n_msgs` and `tool_ref`. Extended messages set `n_msgs=0`; `tool_ref` is a 1-based index into the request's flattened `ToolCall` records. A result references a call on the preceding assistant turn; explicit duplicates are rejected. LFM3 requires one result per call in a referenced group and renders them in call order. In legacy mode results are positional. The adapter maps its opaque call IDs to these indices.
- `max_tokens=0` allows up to 512 tokens or the remaining capacity, whichever is smaller. `top_k=0` selects the engine default; `top_k=1` or `temp=0` gives greedy sampling. `repeat_penalty=0` means disabled.
- At most 8,192 messages (255 with the legacy header), 256 tool definitions, 8,192 historical calls, and 32,768 historical arguments per request. Payload limit is `16 * configured_context + 65536` bytes. The model's context is counting tokens, not bytes.
- With `0x20`, Gemma arguments use native literals with `<|"|>` delimiters and may contain arrays and nested objects. The quote frame disambiguates native quotes from text. Without this flag, Gemma's historical argument values are treated as strings. LFM3 parameters are text, with JSON for structured values; the client uses the tool schema to interpret them.

Response frames use `kind:u8, reserved:u8=0, length:u16, payload[length]`:

| Kind | Frame | Payload |
| --- | --- | --- |
| `0x01` / `0x02` | `think_delta` / `text_delta` | UTF-8 text |
| `0x03` / `0x04` / `0x05` | `tool_call_start` / `tool_param_start` / `tool_param_delta` | UTF-8 function name, parameter key, or value fragment |
| `0x06` / `0x07` | `tool_param_end` / `tool_call_end` | Empty |
| `0x08` | `done` | `prompt_tokens:u32, cached_tokens:u32, generated_tokens:u32, stop_reason:u32, prefill_ns:u64, decode_ns:u64` |
| `0x09` | `tool_param_quote` | Empty; Gemma delimiter when flag `0x20` is set |
| `0x0a` | `info` | Six `u32`s: architecture (`1` Gemma, `2` LFM3), configured context, model context, payload limit, message limit, tool limit |
| `0xff` | `err` | Named error as UTF-8 |

`done` reasons: `0` EOS, `1` token limit, `2` complete tool call(s), `3` malformed or incomplete tool call (discard the call stream), `4` count only. A completed call does not require an additional EOS token. A capability query sends only the header with the `0x40` flag and both lengths zero; `info` is terminal. `err` is terminal; a request with an unread payload (e.g. exceeding the byte limit) also closes the connection. Keep the connection open in both directions through the terminal frame. Up to 16 connections and 10,000 requests per connection are supported.

## Verification

```sh
zig build test                                      # arena, wire, prefix, and parser unit tests
./zig-out/bin/nanite bench --model "$MODEL"         # asserts a tool call and prints prefix reuse
./zig-out/bin/nanite check --model "$MODEL"         # CPU vs GPU top-64 audit and greedy smoke tests
python3 tests/integration.py ./zig-out/bin/nanite --model "$MODEL" --context 262144
```

For a real Pi tool loop and before/after comparison, see the [Pi benchmark](tests/PI_BENCHMARK.md).

The integration test checks the exact prompt limit, runs real prefill beyond 3K, compares warm and cold results, exercises typed tool round-trips and stop reasons, and tests disconnect cancellation. Pass `--full-prefill` to also generate a token at the final position of the entire context; this can take a long time on a cold cache. An optional `--llama-completion PATH --model FILE` checks a greedy raw completion against a llama.cpp build that supports the checkpoint.
