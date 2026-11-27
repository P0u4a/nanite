pub const gguf = @import("gguf.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const protocol = @import("protocol.zig");
pub const metal4 = @import("metal4.zig");

pub const MODEL_LABEL = "LFM3-1.7B QAD-Q4_0";
pub const DEFAULT_MODEL_PATH: [*:0]const u8 = "/Users/pouyaamiri/.cache/huggingface/hub/lfm3-1.7b-QAD-Q4_0.gguf";
pub const STATE_LABEL = "ShortConv state+4 ckpts";
pub const VOCAB_LABEL = "128K";

pub inline fn isEosToken(tid: u32) bool {
    return tid == tokenizer.TOK_IM_END or tid == tokenizer.TOK_EOS_TEXT;
}
