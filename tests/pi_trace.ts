import { appendFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Flag, Frame, type Request } from "../clients/pi/wire.ts";

// Test-only extension. Records numeric telemetry, never prompts or tool contents.
export default function trace(pi: ExtensionAPI) {
  const path = process.env.NANITE_TRACE_FILE;
  if (!path) return;
  const abort = process.env.NANITE_TRACE_ABORT === "1";
  let turn = 0, start = 0, first: number | undefined;
  pi.on("before_provider_request", (event, ctx) => {
    if (ctx.model?.provider !== "nanite") return;
    start = performance.now();
    first = undefined;
    turn++;
    const p = event.payload as Request;
    return { ...p, maxTokens: abort ? 512 : 256, flags: p.flags | (turn === 1 ? Flag.reset : 0) };
  });
  pi.on("provider_stream_event", (event, ctx) => {
    if (event.api !== "nanite-nnt1") return;
    const { kind, ...data } = event.data as { kind: number; [key: string]: unknown };
    if (first === undefined && (kind === Frame.text || kind === Frame.thinking || kind === Frame.call)) {
      first = performance.now() - start;
      if (abort) ctx.abort();
    }
    if (kind === Frame.done) appendFileSync(path, JSON.stringify({ turn, firstMs: first ?? null, ...data }) + "\n");
  });
}
