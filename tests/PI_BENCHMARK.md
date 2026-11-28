# Pi read-only agent benchmark

Pi runs with only its `read` tool. A manifest points to a second file with a deployment port and release label. The run passes only if Pi executes both reads, the final answer contains the right values, and Pi's usage matches the NNT1 terminal statistics. A separate request exercises Pi's abort signal and probes the worker after cancellation. There are no shell, write, or network tools exposed to the model.

```sh
zig build
python3 tests/pi_benchmark.py ./zig-out/bin/nanite --trials 3
# Optional comparison with a pre-arena build, using the same Pi adapter:
python3 tests/pi_benchmark.py ./zig-out/bin/nanite --baseline /path/to/baseline/nanite --trials 3
# For the LFM3 build, use --model-id lfm3-1.7b --thinking low
```

Use `--model FILE` if the checkpoint isn't in the default cache. Each trial starts a server, warms it on an unrelated prompt, and resets the prefix cache for the first benchmark turn. The remaining two turns exercise cache reuse across actual tool results. The script emits JSONL with server prefill/decode time, prompt/cache/generated tokens, time to first observable provider frame, end-to-end Pi wall time, and Nanite's 25 ms sampled RSS and macOS physical footprint. Process footprint is not a unified-memory peak and is not the compile-time scratch budget. The post-abort probe measures how quickly another connection gets a response after the Pi run exits; it is not a direct measurement of GPU cancellation time.

## Reference run

Apple M4 Pro, Zig 0.17.1, Pi 1.7.0, Gemma 4 E4B QAT-Q4_0, 16,384 context, greedy/think off. Three alternating trials per build. Both builds passed all trials and produced the same token counts. Baseline: `67d56dd`; candidate: generated offsets and unused-command-buffer cleanup.

| Metric | Hand-laid baseline | Compile-time arena |
|---|---:|---:|
| Median Pi wall time | 3,009 ms | 3,019 ms |
| First observable frame, turn 1 (cold) | 623 ms | 626 ms |
| First observable frame, turn 2 (warm) | 270 ms | 273 ms |
| First observable frame, turn 3 (warm, larger tool result) | 1,284 ms | 1,281 ms |
| Cached tokens by turn | 0/294, 308/329, 329/1,153 | same |
| Max sampled Nanite footprint across trials | 452 MiB | 451 MiB |
| Median post-abort probe | 8.0 ms | 8.2 ms |

A separate LFM3 smoke run of the same task with `--thinking low` also passed (2.13 s wall time, two successful reads). This is a different model and reasoning configuration, not a head-to-head comparison.

On this task, there was no material before/after performance difference for Gemma. This is a smoke benchmark, not a model leaderboard or a claim of equivalent performance at 128K/256K. It also shows where time went: the long second tool result drove more prefill work than the cold initial prompt, even with a prefix hit.
