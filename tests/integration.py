"""GPU/NNT1 smoke tests for one built Nanite binary (with matching GGUF)."""
import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clients"))
from nnt1 import HEADER, MAGIC, Message, Nanite, NaniteError, Tool, _gemma_value


def expect_error(fn, message):
    try:
        fn()
    except NaniteError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected {message}")


def test_context(client, full):
    context = client.info.context
    many = [Message("user", "x")] * 300
    assert client.count(many) > 300
    # Repetitions of ' x' are one token each on these checkpoints; calibrate the offsets.
    n = context - 16
    count = client.count([Message("raw", "x " * n)])
    assert count >= context - 32, count
    exact = [Message("raw", "x " * (n + context - count))]
    assert client.count(exact) == context
    expect_error(lambda: client.complete(exact, max_tokens=1), "ContextOverflow")
    expect_error(lambda: client.count([Message("raw", exact[0].content + "x " * 32)]), "PromptTooLong")

    long_prompt = [Message("user", "x " * 4096 + "\nReply with the word hello.")]
    cold = client.complete(long_prompt, max_tokens=2, thinking=False, reset_cache=True)
    assert client.count([Message("user", "Unrelated count-only request")]) > 0
    warm = client.complete(long_prompt, max_tokens=2, thinking=False)
    assert cold.stats.prompt_tokens > 3072
    assert warm.stats.cached_tokens >= 4096, warm.stats
    assert cold.message.content == warm.message.content
    if full:
        at_limit = [Message("raw", exact[0].content[:-2])]
        assert client.count(at_limit) == context - 1
        last = client.complete(at_limit, max_tokens=1, thinking=False, reset_cache=True)
        assert last.stats.prompt_tokens == context - 1 and last.stats.generated_tokens == 1, last.stats
        print(f"Generated at position {context:,} (cold prefill: {last.stats.prefill_ns / 1e9:.1f}s)", flush=True)


def test_tools(client):
    assert _gemma_value(["[17,{key:", None, "a,]}\"", None, "},true]"]) == [17, {"key": 'a,]}"'}, True]
    tools = [Tool("save_items", "Save an array of numbers.", {
        "type": "object", "properties": {"items": {"type": "array", "items": {"type": "integer"}}},
        "required": ["items"], "additionalProperties": False,
    })]
    messages = [Message("system", "Use the provided tool to fulfill the request."),
                Message("user", "Use save_items to save the array [17, 29, 31].")]
    call = client.complete(messages, tools, max_tokens=256, reset_cache=True)
    assert call.stats.finish_reason == "tool_calls", call
    tc, = call.message.tool_calls
    assert tc.name == "save_items" and tc.arguments == {"items": [17, 29, 31]}, tc
    # Find the boundary immediately after the closing control token. A valid
    # result must report tool_calls even if no EOS fits, and a prefix is rejected.
    boundary = call.stats.generated_tokens - 1
    at_cap = client.complete(messages, tools, max_tokens=boundary, reset_cache=True)
    assert at_cap.stats.finish_reason == "tool_calls", at_cap
    expect_error(lambda: client.complete(messages, tools, max_tokens=boundary - 1, reset_cache=True), "malformed tool call")
    messages += [call.message, Message("tool", '{"saved":true,"count":3}', tool_call_id=tc.id)]
    answer = client.complete(messages, tools, max_tokens=256)
    assert "saved" in answer.message.content.lower(), answer


def test_server(client, port):
    # EOS can leave a CPU-preencoded decode command unsubmitted. Re-entering
    # multi-chunk prefill must not reset its Metal allocator while it owns storage.
    greeting = client.complete([Message("user", "Reply with a short greeting.")], max_tokens=32, thinking=False)
    assert greeting.stats.finish_reason == "stop", greeting
    prompt = [Message("user", "x " * 1024 + "\nReply with hello.")]
    cold = client.complete(prompt, max_tokens=2, thinking=False, reset_cache=True)
    assert cold.stats.prompt_tokens > 1024
    # A second connection progresses while the first is idle.
    with Nanite(port, timeout=3) as other:
        assert other.count([Message("user", "Hi")]) > 0
    with socket.create_connection(("127.0.0.1", port), timeout=3) as plain:
        plain.sendall(b"POST / HTTP/1.1\r\n\r\n")
        try:
            assert plain.recv(1) == b""
        except ConnectionResetError:
            pass
    with socket.create_connection(("127.0.0.1", port), timeout=3) as drop:
        drop.sendall(HEADER.pack(MAGIC, 0, 0, 0, 0, 0, 64, 0))
        assert drop.recv(1) == b"\x0a"
    long = [Message("user", "Count from 1 to 1000, one number per line, without stopping, with no other words.")]
    with Nanite(port, timeout=30) as abort:
        abort._request(long, (), 1024, 0, 1, 1, 4)
        assert abort._frame()[0] == 2
        abort.cancel()
    # A complete 1024-token decode takes much longer than this on both models.
    start = time.monotonic()
    assert client.count([Message("user", "Hi")]) > 0
    assert time.monotonic() - start < 2.5, "Decode failed to stop promptly after disconnect"


def test_llama_cpp(client, binary, model):
    prompt = "The capital of France is"
    ref = subprocess.run([
        binary, "--model", model, "--ctx-size", "512", "--n-predict", "12", "--no-conversation",
        "--no-display-prompt", "--no-warmup", "--temp", "0", "--top-k", "1", "--repeat-penalty", "1",
        "--override-kv", "tokenizer.ggml.add_bos_token=bool:" + str(client.info.architecture == 1).lower(),
        "-p", prompt,
    ], capture_output=True, text=True, timeout=120)
    if ref.returncode:
        raise RuntimeError(ref.stderr)
    expected = ref.stdout.strip().removesuffix("[end of text]").rstrip()
    observed = client.complete([Message("raw", prompt)], max_tokens=12, thinking=False, reset_cache=True)
    assert expected and expected == observed.message.content.strip(), (expected, observed)
    print("Matched llama.cpp greedy raw completion", flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("binary")
    args.add_argument("--model")
    args.add_argument("--context", type=int, default=8192)
    args.add_argument("--full-prefill", action="store_true", help="Actually infer at the last context position (slow)")
    args.add_argument("--llama-completion", help="Optional llama.cpp completion binary for a greedy parity check")
    cfg = args.parse_args()
    if cfg.llama_completion and not cfg.model:
        args.error("--llama-completion requires --model")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cmd = [cfg.binary, "serve", "--max-seq", str(cfg.context), "--port", str(port)]
    if cfg.model:
        cmd += ["--model", cfg.model]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "Listening on" in line:
                    break
            else:
                raise RuntimeError("Nanite failed to start")
            with Nanite(port, timeout=None if cfg.full_prefill else 90) as client:
                assert client.info.context == cfg.context
                test_server(client, port)
                test_context(client, cfg.full_prefill)
                test_tools(client)
                if cfg.llama_completion:
                    test_llama_cpp(client, cfg.llama_completion, cfg.model)
                print(f"NNT1 integration passed (configured {cfg.context:,} tokens)", flush=True)
        finally:
            proc.terminate()


if __name__ == "__main__":
    main()
