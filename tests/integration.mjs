// GPU/NNT1 integration on a built Nanite binary and its matching checkpoint.
import assert from "node:assert/strict";
import { createConnection } from "node:net";
import { parseArgs } from "node:util";
import { Flag, Frame } from "./nnt1.mjs";
import { checkedConfig, exec, withClient, withServer } from "./helpers.mjs";

const user = text => ({ role: 1, text });
const raw = text => ({ role: 4, text });

async function testContext(client, full) {
  const { context } = client.info;
  assert(await client.count(Array.from({ length: 300 }, () => user("x"))) > 300);
  const n = context - 16;
  const sample = await client.count([raw("x ".repeat(n))]);
  assert(sample >= context - 32, `Unexpected token count: ${sample}`);
  const exact = "x ".repeat(n + context - sample);
  assert.equal(await client.count([raw(exact)]), context);
  await assert.rejects(client.complete([raw(exact)], { maxTokens: 1 }), /ContextOverflow/);
  await assert.rejects(client.count([raw(exact + "x ".repeat(32))]), /PromptTooLong/);

  const messages = [user("x ".repeat(4096) + "\nReply with the word hello.")];
  const cold = await client.complete(messages, { maxTokens: 2, flags: Flag.reset });
  assert(await client.count([user("Unrelated count-only request")]) > 0);
  const warm = await client.complete(messages, { maxTokens: 2 });
  assert(cold.stats.prompt > 3072);
  assert(warm.stats.cached >= 4096, JSON.stringify(warm.stats));
  assert.equal(warm.text, cold.text);
  if (full) {
    const atLimit = [raw(exact.slice(0, -2))];
    assert.equal(await client.count(atLimit), context - 1);
    const last = await client.complete(atLimit, { maxTokens: 1, flags: Flag.reset });
    assert.equal(last.stats.prompt, context - 1);
    assert.equal(last.stats.generated, 1);
    console.log(`Generated at position ${context.toLocaleString("en-US")} (cold prefill: ${(last.stats.prefillMs / 1000).toFixed(1)}s)`);
  }
}

async function testTools(client) {
  const tools = [{ name: "save_items", description: "Save an array of numbers.", parameters: {
    type: "object", properties: { items: { type: "array", items: { type: "integer" } } },
    required: ["items"], additionalProperties: false,
  } }];
  const messages = [{ role: 0, text: "Use the provided tool to fulfill the request." }, user("Use save_items to save the array [17, 29, 31].")];
  const opts = { tools, maxTokens: 256, flags: Flag.reset | Flag.thinking };
  const first = await client.complete(messages, opts);
  assert.equal(first.stats.stop, 2);
  const calls = [];
  let call, param;
  for (const { kind, data } of first.frames) {
    switch (kind) {
      case Frame.thinking: case Frame.text: assert(!call); break;
      case Frame.call: assert(!call); call = { name: data, params: new Map() }; break;
      case Frame.key: assert(call && !param && !call.params.has(data)); call.params.set(data, param = []); break;
      case Frame.value: assert(param); param.push(data); break;
      case Frame.quote: assert.fail("Expected a native array, not a string");
      case Frame.endKey: assert(param); param = undefined; break;
      case Frame.endCall: assert(call && !param); calls.push(call); call = undefined; break;
      default: assert.fail(`Unexpected frame ${kind}`);
    }
  }
  assert(!call && !param);
  assert.equal(calls.length, 1);
  const tc = calls[0];
  assert.equal(tc.name, "save_items");
  assert.deepEqual([...tc.params.keys()], ["items"]);
  const value = tc.params.get("items").join("");
  assert.deepEqual(JSON.parse(value), [17, 29, 31]);
  const boundary = first.stats.generated - 1;
  const complete = await client.complete(messages, { ...opts, maxTokens: boundary });
  assert.equal(complete.stats.stop, 2); // complete call even without EOS
  const truncated = await client.complete(messages, { ...opts, maxTokens: boundary - 1 });
  assert.equal(truncated.stats.stop, 3);
  const answer = await client.complete([...messages,
    { role: 2, text: first.text, thinking: first.thinking, calls: [{ name: tc.name, args: [["items", value]] }] },
    { role: 3, ref: 1, text: '{"saved":true,"count":3}' },
  ], { tools, maxTokens: 256, flags: Flag.thinking });
  assert.match(answer.text, /saved/i);
}

async function testServer(client, port) {
  // EOS can leave a pre-encoded decode slot unused. Next prefill must not crash.
  const greeting = await client.complete([user("Reply with a short greeting.")], { maxTokens: 32 });
  assert.equal(greeting.stats.stop, 0);
  const cold = await client.complete([user("x ".repeat(1024) + "\nReply with hello.")], { maxTokens: 2, flags: Flag.reset });
  assert(cold.stats.prompt > 1024);
  // A second client can progress while the original socket is idle.
  await withClient(port, async other => assert(await other.count([user("Hi")]) > 0), 3000);
  await new Promise((ok, fail) => {
    const socket = createConnection({ host: "127.0.0.1", port });
    socket.on("connect", () => socket.write("POST / HTTP/1.1\r\n\r\n"));
    socket.on("data", () => socket.destroy(new Error("Nanite unexpectedly responded to HTTP")));
    socket.setTimeout(3000, () => socket.destroy(new Error("HTTP rejection timed out")));
    socket.on("error", error => { if (error.code !== "ECONNRESET") fail(error); });
    socket.on("close", ok);
  });
  await withClient(port, async abort => {
    await abort.send([user("Count from 1 to 1000, one number per line, without stopping, with no other words.")], { maxTokens: 1024, flags: Flag.reset });
    assert.equal((await abort.frame()).kind, Frame.text);
    abort.close();
  }, 30_000);
  const start = performance.now();
  assert(await client.count([user("Hi")]) > 0);
  assert(performance.now() - start < 2500, "Decode did not stop promptly after disconnect");
}

async function testLlamaCpp(client, binary, model) {
  const prompt = "The capital of France is";
  const { stdout } = await exec(binary, ["--model", model, "--ctx-size", "512", "--n-predict", "12", "--no-conversation",
    "--no-display-prompt", "--no-warmup", "--temp", "0", "--top-k", "1", "--repeat-penalty", "1",
    "--override-kv", `tokenizer.ggml.add_bos_token=bool:${client.info.arch === 1}`, "-p", prompt,
  ], { timeout: 120_000 });
  const expected = stdout.trim().replace(/\[end of text\]$/, "").trimEnd();
  const observed = await client.complete([raw(prompt)], { maxTokens: 12, flags: Flag.reset });
  assert(expected);
  assert.equal(observed.text.trim(), expected);
  console.log("Matched llama.cpp greedy raw completion");
}

const { positionals, values } = parseArgs({ allowPositionals: true, options: {
  model: { type: "string" }, context: { type: "string", default: "8192" },
  "full-prefill": { type: "boolean" }, "llama-completion": { type: "string" }, help: { type: "boolean" },
} });
if (values.help) {
  console.log("Usage: node tests/integration.mjs BINARY [--model FILE] [--context N] [--full-prefill] [--llama-completion PATH]");
} else {
  const cfg = checkedConfig(positionals, values);
  const full = values["full-prefill"], ref = values["llama-completion"];
  assert(!ref || cfg.model, "--llama-completion requires --model");
  await withServer(cfg, port => withClient(port, async client => {
    assert.equal(client.info.context, cfg.context);
    await testServer(client, port);
    await testContext(client, full);
    await testTools(client);
    if (ref) await testLlamaCpp(client, ref, cfg.model);
    console.log(`NNT1 integration passed (configured ${cfg.context.toLocaleString("en-US")} tokens)`);
  }, full ? 0 : 90_000), { announce: true });
}
