import { randomUUID } from "node:crypto";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
  calculateCost, collapseSystemMessages, createAssistantMessageEventStream, getCurrentSystemPrompt, getCurrentTools,
  type AssistantMessage, type Model, type Provider, type SimpleStreamOptions, type Tool, type ToolCall, type TranscriptContext,
} from "@earendil-works/pi-ai";
import { finishCall, replay } from "./arguments.ts";
import { Connection, encode, Flag, Frame, stats, text, wireError, type Info, type Message, type Request } from "./wire.ts";

const ids: Record<number, string> = { 1: "gemma4-e4b", 2: "lfm3-1.7b" };
const labels: Record<number, string> = { 1: "Gemma 4 E4B (Nanite)", 2: "LFM3 1.7B (Nanite)" };
const providerId = "nanite";
const api = "nanite-nnt1";

function portOf(endpoint: string): number {
  const url = new URL(endpoint);
  if (url.protocol !== "nnt1:" || url.hostname !== "127.0.0.1" || url.username || url.password ||
      url.pathname || url.search || url.hash || !url.port) throw new Error("Nanite requires nnt1://127.0.0.1:PORT");
  return Number(url.port);
}

function content(value: string | ReadonlyArray<{ type: string; text?: string }>) {
  if (typeof value === "string") return value;
  return value.map(b => {
    if (b.type !== "text") throw new Error("Nanite is text-only");
    return b.text ?? "";
  }).join("\n");
}

function transcript(context: TranscriptContext, model: Model<typeof api>, arch: number): Message[] {
  const out: Message[] = [{ role: 0, text: getCurrentSystemPrompt(context.messages) }];
  let lastCalls = new Map<string, number>();
  let total = 0;
  for (let i = 0; i < context.messages.length; i++) {
    const m = context.messages[i]!;
    if (m.role === "system") continue;
    if (m.role !== "toolResult") lastCalls = new Map();
    switch (m.role) {
      case "user": out.push({ role: 1, text: content(m.content) }); break;
      case "assistant": {
        if (m.stopReason === "error" || m.stopReason === "aborted") break;
        const same = m.api === model.api && m.provider === model.provider && m.model === model.id;
        const calls = [];
        const plain = [], thinking = [];
        for (const b of m.content) {
          if (b.type === "thinking" && same && !b.redacted) thinking.push(b.thinking);
          if (b.type === "text") plain.push(b.text);
          if (b.type === "toolCall" && !b.argumentsError) {
            if (lastCalls.has(b.id)) throw new Error("Duplicate tool call ID in assistant turn");
            lastCalls.set(b.id, ++total);
            calls.push({ name: b.name, args: replay(b, arch, same) });
          }
        }
        if (plain.length || thinking.length || calls.length) out.push({ role: 2, text: plain.join(""), thinking: thinking.join(""), calls });
        break;
      }
      case "toolResult": {
        const group = [m];
        while (true) {
          const next = context.messages[i + 1];
          if (next?.role !== "toolResult") break;
          group.push(next);
          i++;
        }
        const matched = group.filter(r => lastCalls.has(r.toolCallId));
        const complete = arch !== 2 || new Set(matched.map(r => r.toolCallId)).size === lastCalls.size;
        const notes = [];
        for (const r of group) {
          const ref = complete ? lastCalls.get(r.toolCallId) : undefined;
          const result = content(r.content);
          // Compacted/handoff histories may have orphaned or missing results.
          if (ref === undefined) notes.push(`Previous tool result (${r.toolName}${r.isError ? ", error" : ""}):\n${result}`);
          else {
            lastCalls.delete(r.toolCallId);
            out.push({ role: 3, text: r.isError ? `Tool error: ${result}` : result, ref });
          }
        }
        if (notes.length) out.push({ role: 1, text: notes.join("\n\n") });
        break;
      }
    }
  }
  return out;
}

function streamNanite(model: Model<typeof api>, context: TranscriptContext, options?: SimpleStreamOptions) {
  const stream = createAssistantMessageEventStream();
  const output: AssistantMessage = {
    role: "assistant", content: [], model: model.id, api: model.api, provider: model.provider,
    stopReason: "pending", timestamp: Date.now(),
    usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
  };
  let open: "thinking" | "text" | undefined;
  const closeText = () => {
    if (!open) return;
    const i = output.content.length - 1;
    const b = output.content[i]!;
    if (b.type === "text") stream.push({ type: "text_end", contentIndex: i, content: b.text, partial: output });
    if (b.type === "thinking") stream.push({ type: "thinking_end", contentIndex: i, content: b.thinking, partial: output });
    open = undefined;
  };
  function delta(kind: "text" | "thinking", data: string) {
    if (open !== kind) {
      closeText();
      open = kind;
      output.content.push(kind === "text" ? { type: "text", text: "" } : { type: "thinking", thinking: "" });
      stream.push({ type: kind === "text" ? "text_start" : "thinking_start", contentIndex: output.content.length - 1, partial: output });
    }
    const i = output.content.length - 1;
    const b = output.content[i]!;
    if (b.type === "text") b.text += data;
    else if (b.type === "thinking") b.thinking += data;
    stream.push({ type: kind === "text" ? "text_delta" : "thinking_delta", contentIndex: i, delta: data, partial: output });
  }

  void (async () => {
    let conn: Connection | undefined;
    try {
      if (options?.deferred) throw new Error("Nanite does not support deferred requests");
      conn = new Connection(portOf(model.baseUrl), options?.signal);
      const info = await conn.info();
      if (ids[info.arch] !== model.id) throw new Error("The Nanite server changed models; reload the Pi extension");
      conn.setTimeout(options?.timeoutMs ?? 0);
      const folded = collapseSystemMessages(context);
      const tools = options?.toolChoice === "none" ? [] : getCurrentTools(folded.messages);
      if (tools.some(t => t.constrainedSampling && (t.constrainedSampling.type === "grammar" || t.constrainedSampling.strict === "require"))) {
        throw new Error("Nanite does not support required tool constraints");
      }
      const thinking = Boolean(options?.reasoning);
      const initial: Request = {
        messages: transcript(folded, model, info.arch), tools,
        flags: (thinking ? Flag.thinking : 0) | (options?.cacheRetention === "none" ? Flag.reset : 0),
        maxTokens: options?.maxTokens ?? model.maxTokens,
        temperature: options?.temperature ?? 0,
        repeatPenalty: 1, topK: (options?.temperature ?? 0) > 0 ? 50 : 1,
      };
      const req = (await options?.onPayload?.(initial, model) ?? initial) as Request;
      // The server enforces the exact rendered budget. Report overflow to Pi
      // so it can compact the transcript instead of silently truncating it.
      await conn.send(encode({ ...req, flags: req.flags & ~Flag.count }, info));
      stream.push({ type: "start", partial: output });
      // onResponse is HTTP-only (NNT1 has no status line or headers).
      let call: { id: string; name: string; params: Map<string, (string | null)[]> } | undefined;
      let param: (string | null)[] | undefined;
      const complete: ToolCall[] = [];
      while (true) {
        const { kind, body } = await conn.frame();
        options?.signal?.throwIfAborted();
        if (kind === Frame.done) {
          const s = stats(body);
          await options?.onProviderStreamEvent?.({ kind, ...s }, model);
          options?.signal?.throwIfAborted();
          if (call || param || s.stop === 3) throw new Error("Nanite returned an incomplete or malformed tool call");
          if (s.stop > 2 || (s.stop === 2) !== Boolean(complete.length)) throw new Error("Inconsistent NNT1 stop reason");
          closeText();
          output.usage.input = s.prompt - s.cached;
          output.usage.cacheRead = s.cached;
          output.usage.output = s.generated;
          output.usage.totalTokens = s.prompt + s.generated;
          calculateCost(model, output.usage);
          // Make no tool executable until the entire response passed validation.
          for (const block of complete) {
            const i = output.content.length;
            output.content.push({ ...block, arguments: {} });
            stream.push({ type: "toolcall_start", contentIndex: i, partial: output });
            output.content[i] = block;
            stream.push({ type: "toolcall_delta", contentIndex: i, delta: JSON.stringify(block.arguments), partial: output });
            stream.push({ type: "toolcall_end", contentIndex: i, toolCall: block, partial: output });
          }
          output.stopReason = s.stop === 2 ? "toolUse" : s.stop === 1 ? "length" : "stop";
          stream.push({ type: "done", reason: output.stopReason, message: output });
          return;
        }
        const data = text(body);
        await options?.onProviderStreamEvent?.({ kind, data }, model);
        options?.signal?.throwIfAborted();
        if (kind === Frame.error) throw wireError(body);
        if ((kind === Frame.text || kind === Frame.thinking) && !call) delta(kind === Frame.text ? "text" : "thinking", data);
        else if (kind === Frame.call && !call) {
          closeText();
          call = { id: `call_${randomUUID().replaceAll("-", "")}`, name: data, params: new Map() };
        } else if (kind === Frame.key && call && !param && !call.params.has(data)) {
          param = [];
          call.params.set(data, param);
        } else if (kind === Frame.value && param) param.push(data);
        else if (kind === Frame.quote && param && info.arch === 1 && !data) param.push(null);
        else if (kind === Frame.endKey && param && !data) param = undefined;
        else if (kind === Frame.endCall && call && !param && !data) {
          complete.push(finishCall(info.arch, call.id, call.name, call.params, req.tools as Tool[]));
          call = undefined;
        } else throw new Error(`Unexpected NNT1 frame ${kind}`);
      }
    } catch (err) {
      closeText();
      output.stopReason = options?.signal?.aborted ? "aborted" : "error";
      output.errorMessage = output.stopReason === "aborted" ? "Nanite request aborted" : err instanceof Error ? err.message : String(err);
      stream.push({ type: "error", reason: output.stopReason, error: output });
    } finally {
      conn?.close();
      stream.end();
    }
  })();
  return stream;
}

export default async function nanite(pi: ExtensionAPI) {
  const endpoint = `nnt1://127.0.0.1:${process.env.NANITE_PORT ?? "8080"}`;
  let models: Model<typeof api>[] = [];
  async function discover(signal?: AbortSignal) {
    const conn = new Connection(portOf(endpoint), signal);
    let info: Info;
    try { info = await conn.info(); } finally { conn.close(); }
    return [{ id: ids[info.arch]!, name: labels[info.arch]!, provider: providerId, api, baseUrl: endpoint,
      reasoning: true, input: ["text"], contextWindow: info.context, maxTokens: Math.min(2048, info.context - 1),
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }] satisfies Model<typeof api>[];
  }
  try { models = await discover(); } catch { /* allow starting Pi before the server is running */ }
  const provider: Provider<typeof api> = {
    id: providerId, name: "Nanite", baseUrl: endpoint,
    auth: { apiKey: { name: "Local NNT1", async resolve() { return { auth: {}, source: "local NNT1" }; } } },
    getModels: () => models,
    async refreshModels(ctx) {
      const next = await discover(ctx.signal);
      ctx.publish({ update: () => { models = next; } });
    },
    stream: streamNanite, streamSimple: streamNanite,
  };
  pi.registerProvider(provider);
}
