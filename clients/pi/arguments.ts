import { type JsonObject, type JsonValue, type Tool, type ToolCall, validateToolCall } from "@earendil-works/pi-ai";
import { name } from "./wire.ts";

export const QUOTE = '<|"|>';
const signature = "nanite:nnt1:";
const bareKey = /^[a-zA-Z0-9_.-]+$/;

type Chunks = (string | null)[];

// Convert Gemma's quote events (not quote-looking text) to JSON strings.
// Bare object keys are the only remaining non-JSON syntax.
export function parseGemma(parts: Chunks): JsonValue {
  const segments: string[][] = [[]];
  for (const p of parts) {
    if (p === null) segments.push([]);
    else segments.at(-1)!.push(p);
  }
  if (segments.length % 2 === 0 || segments.some(s => s.join("").includes(QUOTE))) throw new Error("Invalid Gemma string delimiter");
  const text = segments.map((s, i) => i % 2 ? JSON.stringify(s.join("")) : s.join("")).join("");
  let pos = 0;
  const ws = () => { while (pos < text.length && /[ \t\r\n]/.test(text[pos]!)) pos++; return text[pos]; };
  function eat(expected: string) {
    if (ws() !== expected) throw new Error(`Invalid Gemma argument: expected ${expected}`);
    pos++;
  }
  const string = /"(?:[^"\\]|\\[\s\S])*"/y;
  const key = /[a-zA-Z0-9_.-]+/y;
  const literal = /(?:true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)/y;
  function match(re: RegExp) {
    re.lastIndex = pos;
    const m = re.exec(text);
    if (!m) throw new Error("Invalid Gemma argument literal");
    pos = re.lastIndex;
    return m[0];
  }
  function value(depth: number): JsonValue {
    if (depth > 64) throw new Error("Gemma argument exceeds nesting limit");
    const c = ws();
    if (c === "[") {
      pos++;
      const arr: JsonValue[] = [];
      if (ws() !== "]") {
        do {
          if (arr.length) eat(",");
          arr.push(value(depth + 1));
        } while (ws() === ",");
      }
      eat("]");
      return arr;
    }
    if (c === "{") {
      pos++;
      const obj = Object.create(null) as JsonObject;
      if (ws() !== "}") {
        while (true) {
          const k = ws() === '"' ? JSON.parse(match(string)) as string : match(key);
          if (Object.hasOwn(obj, k)) throw new Error("Duplicate Gemma argument key");
          eat(":");
          obj[k] = value(depth + 1);
          if (ws() !== ",") break;
          eat(",");
        }
      }
      eat("}");
      return { ...obj };
    }
    const val = JSON.parse(match(c === '"' ? string : literal)) as JsonValue;
    if (typeof val === "number" && !Number.isFinite(val)) throw new Error("Non-finite Gemma argument");
    return val;
  }
  const parsed = value(0);
  if (ws() !== undefined) throw new Error("Trailing Gemma argument data");
  return parsed;
}

function encodeGemma(value: JsonValue): string {
  if (typeof value === "string") {
    if (value.includes(QUOTE)) throw new Error("Cannot replay a literal Gemma string delimiter");
    return `${QUOTE}${value}${QUOTE}`;
  }
  if (Array.isArray(value)) return `[${value.map(encodeGemma).join(",")}]`;
  if (value !== null && typeof value === "object") {
    return `{${Object.entries(value).map(([k, v]) => `${bareKey.test(k) ? k : encodeGemma(k)}:${encodeGemma(v)}`).join(",")}}`;
  }
  return JSON.stringify(value);
}

export function replay(block: ToolCall, arch: number, ownModel: boolean): [string, string][] {
  const args = JSON.stringify(block.arguments);
  if (ownModel && block.thoughtSignature?.startsWith(signature)) {
    try {
      const [savedArch, savedArgs, values] = JSON.parse(block.thoughtSignature.slice(signature.length));
      if (savedArch === arch && savedArgs === args && Array.isArray(values) && values.every(
        (v: unknown) => Array.isArray(v) && v.length === 2 && typeof v[0] === "string" && typeof v[1] === "string")) return values;
    } catch { /* fall back to canonical arguments for older/cross-provider history */ }
  }
  return Object.entries(block.arguments).map(([k, v]) => [k, arch === 1 ? encodeGemma(v) : typeof v === "string" ? v : JSON.stringify(v)]);
}

function lfmValue(value: string, schema: unknown): JsonValue {
  if (!schema || typeof schema !== "object" || !("type" in schema)) return value;
  const t = schema.type;
  if (t === "string" || Array.isArray(t) && t.includes("string")) return value;
  return JSON.parse(value, (_key, v: unknown) => {
    if (typeof v === "number" && !Number.isFinite(v)) throw new Error("Non-finite LFM3 argument");
    return v;
  });
}

export function finishCall(arch: number, id: string, toolName: string, params: Map<string, Chunks>, tools: Tool[]): ToolCall {
  name(toolName);
  const tool = tools.find(t => t.name === toolName);
  if (!tool) throw new Error(`Nanite called undeclared tool ${toolName}`);
  const { properties } = tool.parameters as { properties?: Record<string, unknown> };
  const args: [string, JsonValue][] = [], native: [string, string][] = [];
  for (const [key, chunks] of params) {
    name(key);
    const string = chunks.join("");
    args.push([key, arch === 1 ? parseGemma(chunks) : lfmValue(string, Object.hasOwn(properties ?? {}, key) ? properties![key] : undefined)]);
    native.push([key, arch === 1 ? chunks.map(p => p ?? QUOTE).join("") : string]);
  }
  const block: ToolCall = { type: "toolCall", id, name: toolName, arguments: Object.fromEntries(args) };
  // Pi applies the same JSON Schema validation/coercion before tool execution.
  // Preserve the original typed arguments + wire spelling for the model's next prompt.
  validateToolCall(tools, block);
  block.thoughtSignature = signature + JSON.stringify([arch, JSON.stringify(block.arguments), native]);
  return block;
}
