// Minimal async NNT1 transport. One inference request per socket; KV survives reconnects.
import { createConnection } from "node:net";

export const Flag = { thinking: 1, preserve: 2, reset: 4, count: 8, extended: 16, native: 32, info: 64 } as const;
export const Frame = { thinking: 1, text: 2, call: 3, key: 4, value: 5, endKey: 6, endCall: 7, done: 8, quote: 9, info: 10, error: 255 } as const;
export type Info = { arch: number; context: number; modelContext: number; payloadLimit: number; messageLimit: number; toolLimit: number };
export type Tool = { name: string; description: string; parameters: object };
export type Call = { name: string; args: [string, string][] };
export type Message = { role: 0 | 1 | 2 | 3; text: string; thinking?: string; calls?: Call[]; ref?: number };
export type Request = { messages: Message[]; tools: Tool[]; flags: number; maxTokens: number; temperature: number; repeatPenalty: number; topK: number };

const magic = Buffer.from([78, 78, 84, 1]);
const utf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
export function text(body: Buffer) { return utf8.decode(body); }

export function name(s: string): Buffer {
  if (typeof s !== "string" || s.length < 1 || s.length > 256 || /[^a-zA-Z0-9_.-]/.test(s)) {
    throw new Error("Invalid NNT1 tool or parameter name");
  }
  return Buffer.from(s);
}

function header(bytes: number, flags: number, maxTokens = 0, temperature = 0, repeat = 1, topK = 1) {
  if (!Number.isInteger(maxTokens) || maxTokens < 0 || maxTokens > 262144 ||
      !Number.isInteger(flags) || flags < 0 || flags > 63 && flags !== Flag.info ||
      !Number.isInteger(topK) || topK < 0 || topK > 64 ||
      !Number.isFinite(Math.fround(temperature)) || temperature < 0 ||
      !Number.isFinite(Math.fround(repeat)) || repeat < 0) throw new Error("Invalid NNT1 request settings");
  const b = Buffer.alloc(24);
  magic.copy(b);
  b.writeUInt32LE(bytes, 4);
  b.writeUInt32LE(maxTokens, 8);
  b.writeFloatLE(temperature, 12);
  b.writeFloatLE(repeat, 16);
  b.writeUInt16LE(topK, 20);
  b[22] = flags;
  return b;
}

export function encode(req: Request, info: Info): Buffer {
  if (!req.messages.length || req.messages.length > info.messageLimit || req.tools.length > info.toolLimit) {
    throw new Error("context_length_exceeded: NNT1 transcript record limit");
  }
  const counts = Buffer.alloc(4);
  counts.writeUInt16LE(req.tools.length);
  counts.writeUInt16LE(req.messages.length, 2);
  const chunks: Buffer[] = [counts];
  let bytes = 4, calls = 0, params = 0;
  function add(...p: Buffer[]) {
    for (const b of p) {
      bytes += b.length;
      if (bytes > info.payloadLimit) throw new Error("context_length_exceeded: NNT1 payload limit");
      chunks.push(b);
    }
  }
  for (const t of req.tools) {
    const n = name(t.name), d = Buffer.from(t.description), s = Buffer.from(JSON.stringify(t.parameters));
    const h = Buffer.alloc(8);
    h.writeUInt16LE(n.length);
    h.writeUInt16LE(d.length, 2);
    h.writeUInt32LE(s.length, 4);
    add(h, n, d, s);
  }
  for (const m of req.messages) {
    const content = Buffer.from(m.text), thinking = Buffer.from(m.thinking ?? "");
    const tc = m.calls ?? [];
    if ((calls += tc.length) > 8192 || tc.length > 255) throw new Error("context_length_exceeded: NNT1 tool call limit");
    const h = Buffer.alloc(12);
    h.writeUInt8(m.role);
    h.writeUInt8(tc.length, 1);
    h.writeUInt16LE(m.ref ?? 0, 2);
    h.writeUInt32LE(content.length, 4);
    h.writeUInt32LE(thinking.length, 8);
    add(h, content, thinking);
    for (const c of tc) {
      if ((params += c.args.length) > 32768) throw new Error("context_length_exceeded: NNT1 parameter limit");
      const n = name(c.name), ch = Buffer.alloc(4);
      ch.writeUInt16LE(n.length);
      ch.writeUInt16LE(c.args.length, 2);
      add(ch, n);
      for (const [key, value] of c.args) {
        const k = name(key), v = Buffer.from(value), ph = Buffer.alloc(6);
        ph.writeUInt16LE(k.length);
        ph.writeUInt32LE(v.length, 2);
        add(ph, k, v);
      }
    }
  }
  return Buffer.concat([header(bytes, (req.flags & 15) | Flag.extended | Flag.native, req.maxTokens, req.temperature, req.repeatPenalty, req.topK), ...chunks], bytes + 24);
}

export class Connection {
  private socket;
  private chunks;
  private buf: Buffer = Buffer.alloc(0);
  private abort = () => this.socket.destroy(new Error("NNT1 request aborted"));

  constructor(port: number, private signal?: AbortSignal) {
    signal?.throwIfAborted();
    this.socket = createConnection({ host: "127.0.0.1", port });
    this.socket.setNoDelay(true);
    this.socket.setTimeout(3000, this.timeout);
    this.socket.on("error", () => {}); // the async iterator propagates socket failures
    this.chunks = this.socket[Symbol.asyncIterator]();
    signal?.addEventListener("abort", this.abort, { once: true });
  }
  private timeout = () => this.socket.destroy(new Error("NNT1 socket timed out"));
  setTimeout(ms: number) { this.socket.setTimeout(ms); }
  close() {
    this.signal?.removeEventListener("abort", this.abort);
    this.socket.destroy();
  }
  send(b: Buffer): Promise<void> {
    this.signal?.throwIfAborted();
    return new Promise((resolve, reject) => this.socket.write(b, err => err ? reject(err) : resolve()));
  }
  private async exact(n: number): Promise<Buffer> {
    if (this.buf.length >= n) {
      const value = this.buf.subarray(0, n);
      this.buf = this.buf.subarray(n);
      return value;
    }
    const value = Buffer.allocUnsafe(n);
    let read = this.buf.copy(value);
    this.buf = Buffer.alloc(0);
    while (read < n) {
      const entry = await this.chunks.next();
      if (entry.done) throw new Error("NNT1 connection closed before a terminal frame");
      const chunk: Buffer = entry.value;
      const len = Math.min(n - read, chunk.length);
      chunk.copy(value, read, 0, len);
      read += len;
      this.buf = chunk.subarray(len);
    }
    return value;
  }
  async frame() {
    const h = await this.exact(4);
    if (h[1]) throw new Error("Invalid NNT1 frame header");
    return { kind: h[0]!, body: await this.exact(h.readUInt16LE(2)) };
  }
  async info(): Promise<Info> {
    await this.send(header(0, Flag.info));
    const { kind, body } = await this.frame();
    if (kind !== Frame.info || body.length !== 24) throw new Error("Nanite server does not support NNT1 discovery");
    const info = { arch: body.readUInt32LE(0), context: body.readUInt32LE(4), modelContext: body.readUInt32LE(8),
      payloadLimit: body.readUInt32LE(12), messageLimit: body.readUInt32LE(16), toolLimit: body.readUInt32LE(20) };
    if (![1, 2].includes(info.arch) || info.context < 2 || info.context > info.modelContext || info.modelContext > 262144) {
      throw new Error("Unsupported Nanite model or context");
    }
    return info;
  }
}

export function stats(b: Buffer) {
  if (b.length !== 32) throw new Error("Invalid NNT1 completion frame");
  const s = { prompt: b.readUInt32LE(0), cached: b.readUInt32LE(4), generated: b.readUInt32LE(8), stop: b.readUInt32LE(12),
    prefillMs: Number(b.readBigUInt64LE(16)) / 1e6, decodeMs: Number(b.readBigUInt64LE(24)) / 1e6 };
  if (s.cached > s.prompt || s.stop > 4) throw new Error("Invalid NNT1 completion statistics");
  return s;
}

export function wireError(b: Buffer): Error {
  const code = text(b);
  return new Error(["ContextOverflow", "PromptTooLong", "PayloadTooLarge", "TooManyMessages"].includes(code)
    ? `context_length_exceeded: Nanite ${code}` : `Nanite: ${code}`);
}
