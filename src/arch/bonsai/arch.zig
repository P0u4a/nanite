pub const gguf = @import("gguf.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const protocol = @import("protocol.zig");

pub const MODEL_LABEL = "Ternary-Bonsai-2.5-27B";
pub const STATE_LABEL = "Hybrid GDN+KV";
pub const VOCAB_LABEL = "248K";

pub inline fn isEosToken(tid: u32) bool {
    return protocol.StreamParser.isEos(tid);
}
