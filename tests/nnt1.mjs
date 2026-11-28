// Test-only codec for the NNT1 cases exercised by integration.mjs.
import assert from "node:assert/strict";
import { createConnection } from "node:net";

export const Flag = { thinking: 1, reset: 4, count: 8, extended: 16, native: 32, info: 64 };
export const Frame = { thinking: 1, text: 2, call: 3, key: 4, value: 5, endKey: 6, endCall: 7, done: 8, quote: 9, info: 10, error: 255 };
const utf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
export const text = body => utf8.decode(body);

function header(bytes, flags, maxTokens = 0) {
  const b = Buffer.alloc(24);
  b.write("NNT\x01");
  b.writeUInt32LE(bytes, 4);
  b.writeUInt32LE(maxTokens, 8);
  b.writeFloatLE(1, 16); // repetition penalty; temperature is zero
  b.writeUInt16LE(1, 20); // greedy
  b[22] = flags;
  return b;
}

export function encode(messages, { tools = [], flags = 0, maxTokens = 0 } = {}) {
  const counts = Buffer.alloc(4);
  counts.writeUInt16LE(tools.length);
  counts.writeUInt16LE(messages.length, 2);
  const chunks = [counts];
  for (const tool of tools) {
    const name = Buffer.from(tool.name), desc = Buffer.from(tool.description), schema = Buffer.from(JSON.stringify(tool.parameters));
    const h = Buffer.alloc(8);
    h.writeUInt16LE(name.length);
    h.writeUInt16LE(desc.length, 2);
    h.writeUInt32LE(schema.length, 4);
    chunks.push(h, name, desc, schema);
  }
  for (const m of messages) {
    const content = Buffer.from(m.text), thinking = Buffer.from(m.thinking ?? ""), calls = m.calls ?? [];
    const h = Buffer.alloc(12);
    h.writeUInt8(m.role);
    h.writeUInt8(calls.length, 1);
    h.writeUInt16LE(m.ref ?? 0, 2);
    h.writeUInt32LE(content.length, 4);
    h.writeUInt32LE(thinking.length, 8);
    chunks.push(h, content, thinking);
    for (const c of calls) {
      const name = Buffer.from(c.name), ch = Buffer.alloc(4);
      ch.writeUInt16LE(name.length);
      ch.writeUInt16LE(c.args.length, 2);
      chunks.push(ch, name);
      for (const [key, value] of c.args) {
        const k = Buffer.from(key), v = Buffer.from(value), ph = Buffer.alloc(6);
        ph.writeUInt16LE(k.length);
        ph.writeUInt32LE(v.length, 2);
        chunks.push(ph, k, v);
      }
    }
  }
  const bytes = chunks.reduce((n, chunk) => n + chunk.length, 0);
  return Buffer.concat([header(bytes, flags | Flag.extended | Flag.native, maxTokens), ...chunks], bytes + 24);
}

export class Connection {
  #socket;
  #chunks;
  #buf = Buffer.alloc(0);

  constructor(port) {
    this.#socket = createConnection({ host: "127.0.0.1", port });
    this.#socket.setNoDelay(true);
    this.setTimeout(3000);
    this.#socket.on("error", () => {}); // the async iterator propagates socket failures
    this.#chunks = this.#socket[Symbol.asyncIterator]();
  }
  setTimeout(ms) {
    this.#socket.setTimeout(ms);
    // Replace our listener rather than accumulating one on each timeout change.
    this.#socket.off("timeout", this.#timeout).on("timeout", this.#timeout);
  }
  #timeout = () => this.#socket.destroy(new Error("NNT1 socket timed out"));
  close() { this.#socket.destroy(); }
  send(b) {
    return new Promise((ok, fail) => this.#socket.write(b, err => err ? fail(err) : ok()));
  }
  async #exact(n) {
    const value = Buffer.allocUnsafe(n);
    let read = 0;
    while (read < n) {
      if (!this.#buf.length) {
        const chunk = await this.#chunks.next();
        if (chunk.done) throw new Error("NNT1 connection closed early");
        this.#buf = chunk.value;
      }
      const len = Math.min(n - read, this.#buf.length);
      this.#buf.copy(value, read, 0, len);
      this.#buf = this.#buf.subarray(len);
      read += len;
    }
    return value;
  }
  async frame() {
    const h = await this.#exact(4);
    assert.equal(h[1], 0, "Invalid reserved byte in NNT1 frame");
    return { kind: h[0], body: await this.#exact(h.readUInt16LE(2)) };
  }
  async info() {
    await this.send(header(0, Flag.info));
    const { kind, body } = await this.frame();
    assert.equal(kind, Frame.info);
    assert.equal(body.length, 24);
    const [arch, context, modelContext] = Array.from({ length: 3 }, (_, i) => body.readUInt32LE(i * 4));
    assert([1, 2].includes(arch) && context <= modelContext, "Invalid NNT1 capabilities");
    return { arch, context, modelContext };
  }
}

export function stats(b) {
  assert.equal(b.length, 32);
  return { prompt: b.readUInt32LE(0), cached: b.readUInt32LE(4), generated: b.readUInt32LE(8), stop: b.readUInt32LE(12),
    prefillMs: Number(b.readBigUInt64LE(16)) / 1e6, decodeMs: Number(b.readBigUInt64LE(24)) / 1e6 };
}
