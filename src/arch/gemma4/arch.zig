pub const gguf = @import("gguf.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const protocol = @import("protocol.zig");
pub const metal4 = @import("metal4.zig");

pub const MODEL_LABEL = "Gemma 4 E4B QAT-Q4_0";
pub const DEFAULT_MODEL_PATH: [*:0]const u8 =
    "/Users/pouyaamiri/.cache/huggingface/hub/" ++
    "models--google--gemma-4-E4B-it-qat-q4_0-gguf/snapshots/" ++
    "4b4a2c1d584be7264f87aac328a1bc739ce81b6c/gemma-4-E4B_q4_0-it.gguf";
pub const STATE_LABEL = "SWA ckpts";
pub const VOCAB_LABEL = "262K";

pub inline fn isEosToken(tid: u32) bool {
    return tid == tokenizer.TOK_TURN_END or tid == tokenizer.TOK_EOS;
}
