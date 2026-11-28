import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { once } from "node:events";
import { createServer } from "node:net";
import { resolve } from "node:path";
import { promisify } from "node:util";
import { Connection, encode, Flag, Frame, stats, text } from "./nnt1.mjs";

export const exec = promisify(execFile);

export function checkedConfig(positionals, values) {
  assert.equal(positionals.length, 1, "Specify the Nanite binary path");
  const context = Number(values.context);
  assert(Number.isInteger(context) && context >= 2 && context <= 262144, "Invalid --context");
  return { binary: resolve(positionals[0]), model: values.model && resolve(values.model), context };
}

async function freePort() {
  const probe = createServer();
  probe.listen(0, "127.0.0.1");
  await once(probe, "listening");
  const { port } = probe.address();
  await new Promise((ok, fail) => probe.close(err => err ? fail(err) : ok()));
  return port;
}

export async function withServer({ binary, context, model }, run, { announce = false } = {}) {
  const port = await freePort();
  const cmd = ["serve", "--port", String(port), "--max-seq", String(context)];
  if (model) cmd.push("--model", model);
  const child = spawn(binary, cmd, { stdio: ["ignore", "pipe", "pipe"] });
  const exited = new Promise(ok => child.once("close", ok));
  let logs = "";
  let ready;
  const listening = new Promise((ok, fail) => {
    ready = ok;
    child.once("error", fail);
    child.once("close", (code, signal) => fail(new Error(`Nanite exited before startup (${code ?? signal})`)));
  });
  const collect = chunk => {
    if (announce) process.stdout.write(chunk);
    logs = (logs + chunk.toString()).slice(-32_768);
    if (logs.includes("Listening on")) ready();
  };
  child.stdout.on("data", collect);
  child.stderr.on("data", collect);
  const timer = setTimeout(() => child.kill(), 30_000);
  try {
    await listening;
    clearTimeout(timer);
    return await run(port, child.pid);
  } catch (error) {
    if (!announce && logs) console.error(logs);
    throw error;
  } finally {
    clearTimeout(timer);
    if (child.exitCode === null && child.signalCode === null) child.kill();
    const kill = setTimeout(() => child.kill("SIGKILL"), 5_000);
    await exited;
    clearTimeout(kill);
  }
}

export async function withClient(port, run, timeout = 90_000) {
  const conn = new Connection(port);
  try {
    const info = await conn.info();
    conn.setTimeout(timeout);
    const send = (messages, opts) => conn.send(encode(messages, opts));
    const frame = async () => {
      const record = await conn.frame();
      if (record.kind === Frame.error) throw new Error(text(record.body));
      return record;
    };
    const complete = async (messages, opts) => {
      await send(messages, opts);
      const frames = [];
      while (true) {
        const { kind, body } = await frame();
        if (kind === Frame.done) return {
          stats: stats(body), frames,
          text: frames.filter(f => f.kind === Frame.text).map(f => f.data).join(""),
          thinking: frames.filter(f => f.kind === Frame.thinking).map(f => f.data).join(""),
        };
        frames.push({ kind, data: text(body) });
      }
    };
    const count = async messages => {
      const reply = await complete(messages, { flags: Flag.count });
      assert.equal(reply.stats.stop, 4);
      assert.equal(reply.frames.length, 0);
      assert.equal(reply.stats.generated, 0);
      return reply.stats.prompt;
    };
    return await run({ info, send, frame, complete, count, close: () => conn.close() });
  } finally {
    conn.close();
  }
}
