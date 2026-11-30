const builtin = @import("builtin");

pub const gguf = @import("gguf.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const protocol = @import("protocol.zig");
pub const metal4 = if (builtin.cpu.arch == .wasm32) struct {} else @import("metal4.zig");

pub const WIRE_ARCH: u32 = 2;
pub const SUPPORTS_BATCHING: bool = true;
pub const MODEL_MAX_SEQ = gguf.MODEL_MAX_SEQ;
pub const MODEL_LABEL = "LFM3-1.7B QAD-Q4_0";
pub const STATE_LABEL = "Slot SWA+Conv";
pub const VOCAB_LABEL = "128K";

pub inline fn isEosToken(tid: u32) bool {
    return tid == tokenizer.TOK_IM_END or tid == tokenizer.TOK_EOS_TEXT;
}
