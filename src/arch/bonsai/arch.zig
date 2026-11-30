const builtin = @import("builtin");

pub const gguf = @import("gguf.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const protocol = @import("protocol.zig");
pub const metal4 = if (builtin.cpu.arch == .wasm32) struct {} else @import("metal4.zig");

pub const WIRE_ARCH: u32 = 3;
pub const SUPPORTS_BATCHING: bool = false;
pub const MODEL_MAX_SEQ = gguf.MODEL_MAX_SEQ;
pub const MODEL_LABEL = "Ternary-Bonsai-2.5-27B";
pub const STATE_LABEL = "GDN+Conv";
pub const VOCAB_LABEL = "248K";

pub inline fn isEosToken(tid: u32) bool {
    return protocol.StreamParser.isEos(tid);
}
