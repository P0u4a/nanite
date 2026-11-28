# Nanite

Nanite is a fast and tiny (zero-heap-allocation) inference server for running local models with as little runtime overhead as possible. Currently performance is tuned for Apple M3/M4 devices. It supports models in `GGUF` format.

### Supported Models (more to come)

- Gemma 4 E4B
- LFM 3 1.7B

## Performance

![benchmarks](./gemma4_e4b_benchmarks.png)

## Build & Run

```sh
# Build (requires Zig 0.17.0)
zig build

# Run end-to-end verification & performance benchmark (thinking, tool call, prefix cache reuse)
./zig-out/bin/nanite bench --max-seq 32768

# Start the inference server (default port 8080, default 8192 context)
./zig-out/bin/nanite serve --port 8080 --max-seq 32768

# Query over the zero-JSON NNT1 binary wire protocol
./zig-out/bin/nanite client --port 8080 "Explain how gated short convolutions work in 3 bullet points."

# Or test with curl
curl -sN http://127.0.0.1:8080 -d "What is 19 * 23?"
```

## Architecture

Model architecture is determined at compile time. The engine embeds Metal kernels directly into the binary. There are no heap allocators.

### Keeping Runtime Overhead Under 1 MB

Permanent runtime overhead is defined as everything resident in memory outside model weights and the KV cache.

- All CPU state lives in a single static memory block (~740 KiB total), with no dynamic heap allocations.
- The GGUF file is memory-mapped once and exposed directly to Metal, so the GPU reads weights straight from the OS page cache with zero copies.
- Decode reuses a single 224 KiB shared GPU buffer, split into an 8 KiB control region, 40 KiB for residual state, 20 KiB for normalized activations, and 156 KiB shared across attention, feed-forward, and final output stages.

#### Ephemeral Prefill Scratch

Multi-token prefill temporarily maps a dedicated GPU scratch buffer and unmaps it immediately before decode begins. This gives fast long-context prefill without inflating permanent memory overhead.

### Zero-Copy Tokenizer

Instead of allocating 262,144 token strings on the heap (typically 20–50 MiB), Nanite leaves every token string inside the memory-mapped GGUF file and stores only two static lookup tables (~696.5 KiB total on Gemma 4):

- **Anchor Table:** Records the byte offset of every 64th token in the GGUF file. Decoding any token ID walks at most 63 length-prefixed entries from its nearest anchor.
- **Bit-Packed Hash Table:** Packs 2 entries into every 5 bytes across 278,528 slots, cutting table memory by 37.5% compared to standard 32-bit entries.

### GPU Memory Alignment & Metal 4 Execution

- **Single-Buffer Model Layout:** Because GGUF tensors are 32-byte aligned, Nanite binds the entire model as one Metal buffer and addresses every weight tensor using compact scaled 32-bit offsets inside a small shared table (~4.5 KiB). Compile-time checks keep CPU and GPU layouts strictly in sync.
- **Pre-Built Resource Tables:** At startup, Nanite pre-populates immutable GPU argument tables for every layer and registers its permanent buffers with the command queue once. During generation, layers run without re-binding buffers or re-validating memory residency on every dispatch.
- **Double-Buffered Asynchronous Decode:** Because every decode step runs the same sequence of GPU operations and reads the incoming token from shared memory, Nanite alternates between two reusable command buffers. While the GPU computes the current token from one buffer, the CPU prepares the next step's instructions in the other. The instant the GPU finishes, the CPU updates the new token ID in shared memory and immediately submits the waiting buffer — hiding CPU preparation overhead behind GPU execution.
- **On-GPU Exact Top-K Sampling:** Copying all 262,144 output scores back to the CPU would move ~1 MiB per token. Instead, the GPU tracks an exact top-K (up to 64) candidate list in parallel across threadgroups and reduces them on-device to a single winning token ID, with no approximation or dropped candidates.

### Binary Wire Format (`NNT1`)

Nanite auto-detects the protocol from the first 4 bytes on each TCP connection: `NNT\x01` enters persistent keep-alive binary mode (up to 10,000 requests/connection), while `POST` serves a plain-text HTTP fallback.

**Request (`Client -> Server`):** A fixed **24-byte little-endian header** followed by length-prefixed binary records:

```text
[24 B Header]
  magic:          4 bytes ("NNT\x01")
  payload_bytes:  uint32
  max_tokens:     uint32
  temp:           float32
  repeat_penalty: float32
  top_k:          uint16
  flags:          uint8   (bit 0: enable_thinking, bit 1: preserve_thinking, bit 2: reset_cache)
  n_msgs:         uint8

[payload_bytes]
  n_tools (uint16), reserved (uint16)
  Tools[n_tools]:       name_len, desc_len, schema_len, name, desc, schema
  Messages[n_msgs]:     role (0=system..4=raw), n_tool_calls, content_len, thinking_len, content, thinking
                        ToolCalls[n_tool_calls]: fn_len, n_params, fn_name, Params[key, value]
```

**Response (`Server -> Client`):** Tokens stream through a model-specific parser that buffers incomplete trailing UTF-8 bytes (so multi-byte characters never split across chunks) and emits **4-byte framed packets**:

```text
[4 B Frame Header]  kind (uint8) | reserved (0) | length (uint16 LE)
[length B Payload]  raw bytes
```

| `kind`          | Frame                                                            | Payload                                                                                       |
| :-------------- | :--------------------------------------------------------------- | :-------------------------------------------------------------------------------------------- |
| `0x01` / `0x02` | `think_delta` / `text_delta`                                     | Valid UTF-8 text chunk                                                                        |
| `0x03`..`0x07`  | `tool_call_start`, `tool_param_start/delta/end`, `tool_call_end` | Structured streamed tool-call events                                                          |
| `0x08`          | `done`                                                           | 32-byte completion summary (prompt/cached/generated token counts, stop reason, timings in ns) |
| `0xFF`          | `err`                                                            | Error message                                                                                 |

Small frames (up to 508 bytes) are packed together with their 4-byte header into a single buffer so each streamed chunk goes out in one network write.
