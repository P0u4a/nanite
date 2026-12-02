# Nanite

Nanite is a fast and tiny inference server for running local models with as little runtime overhead as possible. Currently performance is tuned for Apple M3/M4 devices. It supports models in `GGUF` format.

### Supported Models (more to come)

- Gemma 4 E4B
- LFM 3 1.7B
- Bonsai 2.5 27B

## Performance

![benchmarks](./gemma4_e4b_benchmarks.png)

## Build & Run

```sh
# Build (requires Zig 0.17 and macOS with Metal 4)
zig build

# Run the Zig tests and inference benchmark
zig build test
./zig-out/bin/nanite bench

# Start the inference server (default port 8080, default 8192 context)
./zig-out/bin/nanite serve

# Query over the NNT1 binary wire protocol
./zig-out/bin/nanite client --port 8080 "Explain how gated short convolutions work in 3 bullet points."
```

Gemma is the default build; use `zig build -Darch=lfm3` for LFM 3. Nanite looks for the matching GGUF in the local Hugging Face cache, or you can pass `--model /path/to/model.gguf`. Use `--max-seq` to configure context within the model's supported limit.

## Architecture

Model architecture is determined at compile time. The engine embeds Metal kernels directly into the binary. There are no application heap allocators.

### Keeping Runtime Overhead Under 1 MB

The build checks that permanent application-owned state and GPU scratch stay under 1 MB, excluding model weights, KV and recurrent state, driver allocations, and temporary buffers.

- The GGUF file is memory-mapped once and exposed directly to Metal, so the GPU reads weights without a copy.
- Decode reuses a single shared GPU scratch buffer. The Zig compiler plans the layout and emits the same offsets for Zig and Metal.

#### Ephemeral Prefill Scratch

Long-context (without prefix cache) prefill temporarily maps a dedicated GPU scratch buffer and unmaps it before decode. Request and tokenization buffers are also temporary.

### Zero-Copy Tokenizer

Nanite leaves token strings in the memory-mapped GGUF file and stores only two static lookup tables:

- **Anchor Table:** Records offsets at regular intervals. Decoding a token walks the length-prefixed entries from the nearest anchor.
- **Bit-Packed Hash Table:** Stores token IDs and hash tags in a compact lookup table for encoding.

### GPU Memory Alignment & Metal 4 Execution

- **Single-Buffer Model Layout:** Nanite binds the entire model as one Metal buffer and accesses weight tensors by offset.
- **Pre-Built Resource Tables:** Nanite prepares per-layer GPU argument tables and registers permanent buffers at startup.
- **Double-Buffered Asynchronous Decode:** The CPU prepares the next command buffer while the GPU computes the current token.
- **On-GPU Exact Top-K Sampling:** The GPU selects the next token without copying the full logits array back to the CPU.

### Binary Wire Format (`NNT1`)

Nanite listens on `127.0.0.1` and accepts NNT1 only. A connection can carry multiple sequential requests. Closing it cancels the active request at the next prefill chunk or decode step.

**Request (`Client -> Server`):** A fixed **24-byte little-endian header** followed by length-prefixed binary records:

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

- Roles: `0` system, `1` user, `2` assistant, `3` tool, `4` raw. Content and values are UTF-8; tool and parameter names use 1–256 ASCII letters, digits, `_`, `-`, or `.`.
- Flags: `0x01` enable thinking; `0x02` preserve thinking; `0x04` reset cache; `0x08` count rendered tokens without generating; `0x10` use extended message counts and tool references; `0x20` use model-native arguments; `0x40` query capabilities.
- Without `0x10`, use `n_msgs` and zero `extended_n_msgs` and `tool_ref`; results are positional. With it, set `n_msgs=0` and give each result a 1-based reference into the request's flattened tool calls. LFM 3 requires a result for every call in a referenced group.
- A capability query sends only the header with flag `0x40`, `n_msgs=0`, and `payload_bytes=0`. `max_tokens=0` for a generation request allows up to 512 tokens or the remaining context, whichever is smaller.

**Response (`Server -> Client`):** Tokens stream in frames with a **4-byte header**:

```text
[4 B Frame Header]  kind (uint8) | reserved (0) | length (uint16 LE)
[length B Payload]  raw bytes
```

| Kind                     | Frame                                                       | Payload                                                                                                                     |
| ------------------------ | ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `0x01` / `0x02`          | `think_delta` / `text_delta`                                | UTF-8 text                                                                                                                  |
| `0x03` / `0x04` / `0x05` | `tool_call_start` / `tool_param_start` / `tool_param_delta` | Function name, parameter key, or value fragment                                                                             |
| `0x06` / `0x07`          | `tool_param_end` / `tool_call_end`                          | Empty                                                                                                                       |
| `0x08`                   | `done`                                                      | `prompt_tokens:u32, cached_tokens:u32, generated_tokens:u32, stop_reason:u32, prefill_ns:u64, decode_ns:u64`                |
| `0x09`                   | `tool_param_quote`                                          | Empty; marks a Gemma native string delimiter when `0x20` is set                                                             |
| `0x0a`                   | `info`                                                      | Six `u32`s: architecture (`1` Gemma, `2` LFM3), configured context, model context, payload limit, message limit, tool limit |
| `0xff`                   | `err`                                                       | Error name                                                                                                                  |

`done` reasons: `0` EOS, `1` token limit, `2` complete tool calls, `3` malformed or incomplete tool call (discard the call stream), `4` count only. `done`, `info`, and `err` end the request. Clients validate and execute tool calls; Nanite does not execute tools.
