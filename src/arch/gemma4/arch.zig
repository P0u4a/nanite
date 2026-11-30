const builtin = @import("builtin");

pub const gguf = @import("gguf.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const protocol = @import("protocol.zig");
pub const metal4 = if (builtin.cpu.arch == .wasm32) struct {} else @import("metal4.zig");

pub const WIRE_ARCH: u32 = 1;
pub const SUPPORTS_BATCHING: bool = false;
pub const MODEL_MAX_SEQ = gguf.MODEL_MAX_SEQ;
pub const MODEL_LABEL = "Gemma 4 E4B QAT-Q4_0";
pub const STATE_LABEL = "SWA ckpts";
pub const VOCAB_LABEL = "262K";

pub inline fn isEosToken(tid: u32) bool {
    return tid == tokenizer.TOK_TURN_END or tid == tokenizer.TOK_EOS or tid == tokenizer.TOK_TOOL_RESP_OPEN;
}
