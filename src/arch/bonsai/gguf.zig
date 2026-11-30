const std = @import("std");
const c = std.c;
const common = @import("gguf_common");

pub const assert = common.assert;
pub const readLe = common.readLe;
pub const readGgufStr = common.readGgufStr;
pub const skipGgufVal = common.skipGgufVal;
pub const scalarSize = common.scalarSize;
pub const hashBytes = common.hashBytes;
pub const readAnchoredToken = common.readAnchoredToken;

pub const MAX_LAYERS: usize = 64;
pub const N_LAYERS: usize = 64;
pub const N_GDN_LAYERS: usize = 48;
pub const N_ATTN_LAYERS: usize = 16;
pub const FULL_ATTN_INTERVAL: usize = 4;

pub const D_MODEL: usize = 5120;
pub const D_FFN: usize = 17408;
pub const N_HEAD: usize = 24;
pub const N_HEAD_KV: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const ROPE_DIM: usize = 64;
pub const D_Q_OUT: usize = N_HEAD * HEAD_DIM; // 6144
pub const D_QG: usize = N_HEAD * HEAD_DIM * 2; // 12288
pub const D_KV: usize = N_HEAD_KV * HEAD_DIM; // 1024

pub const SSM_CONV_KERNEL: usize = 4;
pub const SSM_STATE_SIZE: usize = 128;
pub const SSM_GROUP_COUNT: usize = 16;
pub const SSM_TIME_STEP_RANK: usize = 48;
pub const SSM_INNER_SIZE: usize = 6144;
pub const SSM_CONV_DIM: usize = 2 * SSM_GROUP_COUNT * SSM_STATE_SIZE + SSM_INNER_SIZE; // 10240

pub const HADAMARD_BLOCK_SIZE: usize = 1024;
pub const SIGN_TOTAL_LEN: usize = D_MODEL + SSM_INNER_SIZE + D_FFN; // 28672
pub const SIGN_WORDS: usize = SIGN_TOTAL_LEN / 32; // 896 u32s = 3584 bytes

pub const N_VOCAB_MAX: usize = 248320;
pub const N_VOCAB_TOTAL: usize = 248320;
pub const N_VOCAB_NORMAL: usize = 248044;
pub const MODEL_MAX_SEQ: u32 = 262144;
pub const MAX_SIGN_VALUES: usize = 32768;

pub const LAYER_GDN: u32 = 0;
pub const LAYER_FULL_ATTN: u32 = 1;

pub const GGML_TYPE_Q2_0: u32 = 42;
pub const GGML_TYPE_PQ2_0: u32 = 142;
pub const GGML_TYPE_PTQ1_0: u32 = 143;

pub const TensorSlice = extern struct {
    offset: u64 = 0, // absolute byte offset in the GGUF file (data_start + rel_off)
    bytes: u64 = 0,
    ggml_type: u32 = 0,
    dim0: u32 = 0,
    dim1: u32 = 0,
    flags: u32 = 0, // bit 0: forward Hadamard folded, bit 1: inverse Hadamard, bit 2: gdn_v_grouped perm
};

pub const LayerDesc = extern struct {
    kind: u32 = 0, // 0 = GDN (linear), 1 = FULL_ATTN
    state_idx: u32 = 0, // 0..47 for GDN, 0..15 for FULL_ATTN
    attn_norm: TensorSlice = .{},
    post_attn_norm: TensorSlice = .{},
    ffn_gate: TensorSlice = .{},
    ffn_up: TensorSlice = .{},
    ffn_down: TensorSlice = .{},
    attn_q: TensorSlice = .{},
    attn_k: TensorSlice = .{},
    attn_v: TensorSlice = .{},
    attn_output: TensorSlice = .{},
    attn_q_norm: TensorSlice = .{},
    attn_k_norm: TensorSlice = .{},
    attn_qkv: TensorSlice = .{},
    attn_gate: TensorSlice = .{},
    ssm_conv1d: TensorSlice = .{},
    ssm_dt_bias: TensorSlice = .{},
    ssm_a: TensorSlice = .{},
    ssm_alpha: TensorSlice = .{},
    ssm_beta: TensorSlice = .{},
    ssm_norm: TensorSlice = .{},
    ssm_out: TensorSlice = .{},
};

pub const ModelInfo = extern struct {
    data_start: u64 = 0,
    file_type: u32 = 0,
    n_layers: u32 = 0,
    n_gdn_layers: u32 = 0,
    n_attn_layers: u32 = 0,
    d_model: u32 = 0,
    d_ffn: u32 = 0,
    n_vocab: u32 = 0,
    context_length: u32 = 0,
    n_head: u32 = 0,
    n_head_kv: u32 = 0,
    head_dim: u32 = 0,
    rope_dim: u32 = 0,
    full_attn_interval: u32 = 4,
    ssm_conv_kernel: u32 = 4,
    ssm_state_size: u32 = 128,
    ssm_group_count: u32 = 16,
    ssm_time_step_rank: u32 = 48,
    ssm_inner_size: u32 = 6144,
    hadamard_block_size: u32 = 1024,
    hadamard_gdn_v_grouped: u32 = 0,
    hadamard_tied_output: u32 = 0,
    sign_5120_off: u32 = 0,
    sign_6144_off: u32 = 0,
    sign_17408_off: u32 = 0,
    sign_total_len: u32 = 0,
    eos_token_id: u32 = 248046,
    bos_token_id: u32 = 248044,
    rms_eps: f32 = 1e-6,
    rope_freq_base: f32 = 10_000_000.0,
    token_embd: TensorSlice = .{},
    output_norm: TensorSlice = .{},
    output: TensorSlice = .{},
};

/// Compact 64-byte per-layer descriptor shared directly between CPU and Metal 4 kernels.
/// Every `*_off32` stores `abs_byte_offset >> 5` (32-byte alignment -> 128 GiB range).
/// For GDN:       op0=attn_qkv, op1=attn_gate, op2=ssm_conv1d, op3=ssm_dt_bias,
///                op4=ssm_a, op5=ssm_alpha, op6=ssm_beta, op7=ssm_norm, op8=ssm_out
/// For FULL_ATTN: op0=attn_q, op1=attn_k, op2=attn_v, op3=attn_output,
///                op4=attn_q_norm, op5=attn_k_norm, op6..8=0
pub const MetalLayerDesc = extern struct {
    kind: u32 = 0,
    state_idx: u32 = 0,
    attn_norm_off32: u32 = 0,
    post_attn_norm_off32: u32 = 0,
    ffn_gate_off32: u32 = 0,
    ffn_up_off32: u32 = 0,
    ffn_down_off32: u32 = 0,
    op0_off32: u32 = 0,
    op1_off32: u32 = 0,
    op2_off32: u32 = 0,
    op3_off32: u32 = 0,
    op4_off32: u32 = 0,
    op5_off32: u32 = 0,
    op6_off32: u32 = 0,
    op7_off32: u32 = 0,
    op8_off32: u32 = 0,
};

comptime {
    if (@sizeOf(TensorSlice) != 32) @compileError("TensorSlice ABI mismatch");
    if (@sizeOf(ModelInfo) != 224) @compileError("ModelInfo ABI mismatch");
    if (@sizeOf(LayerDesc) != 648) @compileError("LayerDesc ABI mismatch");
    if (@sizeOf(MetalLayerDesc) != 64) @compileError("MetalLayerDesc must be 64 bytes");
}

pub const ParsedHeader = struct {
    info: ModelInfo = .{},
    layers: [MAX_LAYERS]LayerDesc = @splat(std.mem.zeroes(LayerDesc)),
    signs_f32: [MAX_SIGN_VALUES]f32 = @splat(1.0),
    tokens_kv_off: usize = 0,
    n_tokens: u32 = 0,
    merges_kv_off: usize = 0,
    n_merges: u32 = 0,

    pub fn parse(self: *ParsedHeader, buf: []const u8) !void {
        self.info = .{};
        self.layers = @splat(std.mem.zeroes(LayerDesc));
        self.signs_f32 = @splat(1.0);
        self.tokens_kv_off = 0;
        self.n_tokens = 0;
        self.merges_kv_off = 0;
        self.n_merges = 0;

        if (buf.len < 24) return error.TruncatedGguf;
        if (!std.mem.eql(u8, buf[0..4], "GGUF")) return error.InvalidGgufMagic;
        const version = common.readLe(u32, buf, 4);
        if (version < 2 or version > 3) return error.UnsupportedGgufVersion;

        const n_tensors = common.readLe(u64, buf, 8);
        const n_kv = common.readLe(u64, buf, 16);
        var pos: usize = 24;

        var sign_widths: [8]u32 = @splat(0);
        var n_sign_widths: usize = 0;
        var sign_values_off: usize = 0;
        var sign_values_len: usize = 0;
        var has_hadamard_weights = false;
        var has_inv_token_embd = false;
        var alignment: usize = 32;

        var kv_i: u64 = 0;
        while (kv_i < n_kv) : (kv_i += 1) {
            const key = common.readGgufStr(buf, &pos);
            const vtype = common.readLe(u32, buf, pos);
            pos += 4;

            if (std.mem.eql(u8, key, "general.alignment") and vtype == 4) {
                alignment = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "general.file_type") and vtype == 4) {
                self.info.file_type = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.block_count") and vtype == 4) {
                self.info.n_layers = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.context_length") and vtype == 4) {
                self.info.context_length = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.embedding_length") and vtype == 4) {
                self.info.d_model = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.feed_forward_length") and vtype == 4) {
                self.info.d_ffn = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.attention.head_count") and vtype == 4) {
                self.info.n_head = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.attention.head_count_kv") and vtype == 4) {
                self.info.n_head_kv = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.attention.key_length") and vtype == 4) {
                self.info.head_dim = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.rope.dimension_count") and vtype == 4) {
                self.info.rope_dim = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.rope.freq_base") and vtype == 6) {
                self.info.rope_freq_base = @bitCast(common.readLe(u32, buf, pos));
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.attention.layer_norm_rms_epsilon") and vtype == 6) {
                self.info.rms_eps = @bitCast(common.readLe(u32, buf, pos));
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.full_attention_interval") and vtype == 4) {
                self.info.full_attn_interval = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.conv_kernel") and vtype == 4) {
                self.info.ssm_conv_kernel = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.state_size") and vtype == 4) {
                self.info.ssm_state_size = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.group_count") and vtype == 4) {
                self.info.ssm_group_count = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.time_step_rank") and vtype == 4) {
                self.info.ssm_time_step_rank = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.inner_size") and vtype == 4) {
                self.info.ssm_inner_size = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "prism.hadamard.block_size") and vtype == 4) {
                self.info.hadamard_block_size = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "prism.hadamard.gdn_v_grouped") and vtype == 7) {
                self.info.hadamard_gdn_v_grouped = if (buf[pos] != 0) 1 else 0;
                pos += 1;
            } else if (std.mem.eql(u8, key, "prism.hadamard.tied_output") and vtype == 7) {
                self.info.hadamard_tied_output = if (buf[pos] != 0) 1 else 0;
                pos += 1;
            } else if (std.mem.eql(u8, key, "prism.hadamard.weight_names") and vtype == 9) {
                const atype = common.readLe(u32, buf, pos);
                const alen: usize = @intCast(common.readLe(u64, buf, pos + 4));
                pos += 12;
                if (atype == 8 and alen > 0) has_hadamard_weights = true;
                for (0..alen) |_| _ = common.readGgufStr(buf, &pos);
            } else if (std.mem.eql(u8, key, "prism.hadamard.inverse_weight_names") and vtype == 9) {
                const atype = common.readLe(u32, buf, pos);
                const alen: usize = @intCast(common.readLe(u64, buf, pos + 4));
                pos += 12;
                for (0..alen) |_| {
                    if (atype == 8) {
                        const s = common.readGgufStr(buf, &pos);
                        if (std.mem.eql(u8, s, "token_embd.weight")) has_inv_token_embd = true;
                    }
                }
            } else if (std.mem.eql(u8, key, "prism.hadamard.sign_widths") and vtype == 9) {
                const atype = common.readLe(u32, buf, pos);
                const alen: usize = @intCast(common.readLe(u64, buf, pos + 4));
                pos += 12;
                const esz = common.scalarSize(atype);
                for (0..alen) |j| {
                    if (j < sign_widths.len and (atype == 4 or atype == 5)) {
                        sign_widths[j] = common.readLe(u32, buf, pos);
                        n_sign_widths = j + 1;
                    }
                    pos += esz;
                }
            } else if (std.mem.eql(u8, key, "prism.hadamard.sign_values") and vtype == 9) {
                const atype = common.readLe(u32, buf, pos);
                const alen: usize = @intCast(common.readLe(u64, buf, pos + 4));
                pos += 12;
                const esz = common.scalarSize(atype);
                if ((atype == 5 or atype == 4) and alen <= MAX_SIGN_VALUES) {
                    sign_values_off = pos;
                    sign_values_len = alen;
                }
                pos += alen * esz;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id") and vtype == 4) {
                self.info.eos_token_id = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.bos_token_id") and vtype == 4) {
                self.info.bos_token_id = common.readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
                const atype = common.readLe(u32, buf, pos);
                const alen: usize = @intCast(common.readLe(u64, buf, pos + 4));
                pos += 12;
                if (atype != 8) return error.InvalidTokenTable;
                self.tokens_kv_off = pos;
                self.n_tokens = @intCast(alen);
                self.info.n_vocab = @intCast(alen);
                for (0..alen) |_| _ = common.readGgufStr(buf, &pos);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.merges") and vtype == 9) {
                const atype = common.readLe(u32, buf, pos);
                const alen: usize = @intCast(common.readLe(u64, buf, pos + 4));
                pos += 12;
                if (atype != 8) return error.InvalidMergeTable;
                self.merges_kv_off = pos;
                self.n_merges = @intCast(alen);
                for (0..alen) |_| _ = common.readGgufStr(buf, &pos);
            } else {
                common.skipGgufVal(buf, &pos, vtype);
            }
        }

        if (self.info.n_layers == 0 or self.info.n_layers > MAX_LAYERS) return error.UnsupportedLayerCount;

        if (sign_values_len > 0) {
            for (0..sign_values_len) |i| {
                const v: i32 = @bitCast(common.readLe(u32, buf, sign_values_off + i * 4));
                self.signs_f32[i] = @floatFromInt(v);
            }
            self.info.sign_total_len = @intCast(sign_values_len);
            var cur_off: u32 = 0;
            for (0..n_sign_widths) |wi| {
                const w = sign_widths[wi];
                if (w == self.info.d_model) self.info.sign_5120_off = cur_off;
                if (w == self.info.ssm_inner_size) self.info.sign_6144_off = cur_off;
                if (w == self.info.d_ffn) self.info.sign_17408_off = cur_off;
                cur_off += w;
            }
        }

        const interval = if (self.info.full_attn_interval > 0) self.info.full_attn_interval else 4;
        var gdn_idx: u32 = 0;
        var attn_idx: u32 = 0;
        for (0..self.info.n_layers) |il| {
            if ((il + 1) % interval == 0) {
                self.layers[il].kind = LAYER_FULL_ATTN;
                self.layers[il].state_idx = attn_idx;
                attn_idx += 1;
            } else {
                self.layers[il].kind = LAYER_GDN;
                self.layers[il].state_idx = gdn_idx;
                gdn_idx += 1;
            }
        }
        self.info.n_gdn_layers = gdn_idx;
        self.info.n_attn_layers = attn_idx;

        const n_tensors_usize: usize = @intCast(n_tensors);
        const tensor_dir_pos = pos;
        for (0..n_tensors_usize) |_| {
            _ = common.readGgufStr(buf, &pos);
            const n_dims = common.readLe(u32, buf, pos);
            pos += 4 + @as(usize, n_dims) * 8 + 12;
        }
        const data_start: u64 = std.mem.alignForward(u64, @intCast(pos), alignment);
        self.info.data_start = data_start;

        pos = tensor_dir_pos;
        const fwd_flag: u32 = if (has_hadamard_weights) 1 else 0;
        for (0..n_tensors_usize) |_| {
            const name = common.readGgufStr(buf, &pos);
            const n_dims = common.readLe(u32, buf, pos);
            pos += 4;
            var ne0: u64 = 1;
            var ne_rows: u64 = 1;
            for (0..n_dims) |d| {
                const dim_val = common.readLe(u64, buf, pos);
                pos += 8;
                if (d == 0) ne0 = dim_val else ne_rows *= dim_val;
            }
            const ggml_type = common.readLe(u32, buf, pos);
            const rel_off = common.readLe(u64, buf, pos + 4);
            pos += 12;

            const byte_len = common.ggmlTensorBytes(ggml_type, ne0, ne_rows) catch 0;
            const ts = TensorSlice{
                .offset = data_start + rel_off,
                .bytes = byte_len,
                .ggml_type = ggml_type,
                .dim0 = @intCast(ne0),
                .dim1 = @intCast(ne_rows),
                .flags = 0,
            };

            if (std.mem.eql(u8, name, "token_embd.weight")) {
                var t = ts;
                if (has_inv_token_embd) t.flags |= 2;
                self.info.token_embd = t;
            } else if (std.mem.eql(u8, name, "output_norm.weight")) {
                self.info.output_norm = ts;
            } else if (std.mem.eql(u8, name, "output.weight")) {
                var t = ts;
                t.flags |= fwd_flag;
                self.info.output = t;
            } else if (std.mem.startsWith(u8, name, "blk.")) {
                const rest = name[4..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const il = std.fmt.parseUnsigned(usize, rest[0..dot], 10) catch continue;
                if (il >= self.info.n_layers) continue;
                const suffix = rest[dot + 1 ..];
                var ld = &self.layers[il];

                if (std.mem.eql(u8, suffix, "attn_norm.weight")) {
                    ld.attn_norm = ts;
                } else if (std.mem.eql(u8, suffix, "post_attention_norm.weight")) {
                    ld.post_attn_norm = ts;
                } else if (std.mem.eql(u8, suffix, "ffn_gate.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.ffn_gate = t;
                } else if (std.mem.eql(u8, suffix, "ffn_up.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.ffn_up = t;
                } else if (std.mem.eql(u8, suffix, "ffn_down.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.ffn_down = t;
                } else if (std.mem.eql(u8, suffix, "attn_q.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.attn_q = t;
                } else if (std.mem.eql(u8, suffix, "attn_k.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.attn_k = t;
                } else if (std.mem.eql(u8, suffix, "attn_v.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.attn_v = t;
                } else if (std.mem.eql(u8, suffix, "attn_output.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.attn_output = t;
                } else if (std.mem.eql(u8, suffix, "attn_q_norm.weight")) {
                    ld.attn_q_norm = ts;
                } else if (std.mem.eql(u8, suffix, "attn_k_norm.weight")) {
                    ld.attn_k_norm = ts;
                } else if (std.mem.eql(u8, suffix, "attn_qkv.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.attn_qkv = t;
                } else if (std.mem.eql(u8, suffix, "attn_gate.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    ld.attn_gate = t;
                } else if (std.mem.eql(u8, suffix, "ssm_conv1d.weight")) {
                    ld.ssm_conv1d = ts;
                } else if (std.mem.eql(u8, suffix, "ssm_dt.bias")) {
                    ld.ssm_dt_bias = ts;
                } else if (std.mem.eql(u8, suffix, "ssm_a")) {
                    ld.ssm_a = ts;
                } else if (std.mem.eql(u8, suffix, "ssm_alpha.weight")) {
                    ld.ssm_alpha = ts;
                } else if (std.mem.eql(u8, suffix, "ssm_beta.weight")) {
                    ld.ssm_beta = ts;
                } else if (std.mem.eql(u8, suffix, "ssm_norm.weight")) {
                    ld.ssm_norm = ts;
                } else if (std.mem.eql(u8, suffix, "ssm_out.weight")) {
                    var t = ts;
                    t.flags |= fwd_flag;
                    if (self.info.hadamard_gdn_v_grouped != 0) t.flags |= 4;
                    ld.ssm_out = t;
                }
            }
        }
    }
};

/// Native zero-copy memory-mapped Ternary-Bonsai-2.5-27B GGUF loader for Metal 4.
pub const MappedModel = struct {
    mmap_ptr: [*]align(16384) const u8,
    file_size: usize,
    mapped_size: usize,
    data_start: usize,
    tokens_kv_off: usize,
    n_tokens: u32,
    weight_type: u32,
    embed_type: u32,
    output_type: u32,
    token_embd_off32: u32,
    output_norm_off32: u32,
    output_off32: u32,
    hadamard_gdn_v_grouped: u32,
    inv_token_embd: u32,
    sign_5120_off: u32,
    sign_6144_off: u32,
    sign_17408_off: u32,
    rms_eps: f32,
    rope_freq_base: f32,
    signs_bits: [SIGN_WORDS]u32, // bit i = 1 iff sign[i] < 0 (-1.0), 0 iff +1.0
    layers: [N_LAYERS]MetalLayerDesc,

    pub fn open(path_z: ?[*:0]const u8) !MappedModel {
        var fallback_buf: [512]u8 = undefined;
        const path = path_z orelse
            common.resolveHfSnapshot(&fallback_buf, "models--prism-ml--Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PQ2_0.gguf") orelse
            common.resolveHfSnapshot(&fallback_buf, "models--prism-ml--Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf") orelse
            common.resolveHfSnapshot(&fallback_buf, "models--prism-ml--Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-Q2_0.gguf") orelse
            return error.ModelFileNotFound;

        const fd = c.open(path, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
        if (fd < 0) return error.ModelFileNotFound;
        defer _ = c.close(fd);

        const end_off = c.lseek(fd, 0, c.SEEK.END);
        if (end_off <= 64) return error.InvalidGguf;
        const file_size: usize = @intCast(end_off);
        const mapped_size: usize = (file_size + 16383) & ~@as(usize, 16383);
        assert(mapped_size >= file_size);

        const raw = c.mmap(
            null,
            mapped_size,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            fd,
            0,
        );
        if (raw == c.MAP_FAILED) return error.MmapFailed;
        const aligned_raw: *align(16384) anyopaque = @alignCast(raw);
        const base: [*]align(16384) const u8 = @ptrCast(aligned_raw);

        var m = MappedModel{
            .mmap_ptr = base,
            .file_size = file_size,
            .mapped_size = mapped_size,
            .data_start = 0,
            .tokens_kv_off = 0,
            .n_tokens = 0,
            .weight_type = 0,
            .embed_type = 0,
            .output_type = 0,
            .token_embd_off32 = 0,
            .output_norm_off32 = 0,
            .output_off32 = 0,
            .hadamard_gdn_v_grouped = 0,
            .inv_token_embd = 0,
            .sign_5120_off = 0,
            .sign_6144_off = D_MODEL,
            .sign_17408_off = D_MODEL + SSM_INNER_SIZE,
            .rms_eps = 1e-6,
            .rope_freq_base = 10_000_000.0,
            .signs_bits = @splat(0),
            .layers = @splat(std.mem.zeroes(MetalLayerDesc)),
        };
        errdefer m.deinit();

        try m.parseAndValidate(base[0..file_size]);
        return m;
    }

    pub fn deinit(self: *MappedModel) void {
        assert(self.mapped_size > 0);
        const rc = c.munmap(@ptrCast(@constCast(self.mmap_ptr)), self.mapped_size);
        assert(rc == 0);
    }

    fn parseAndValidate(self: *MappedModel, buf: []const u8) !void {
        if (buf.len < 24) return error.TruncatedGguf;
        if (!std.mem.eql(u8, buf[0..4], "GGUF")) return error.InvalidGgufMagic;
        const version = readLe(u32, buf, 4);
        if (version < 2 or version > 3) return error.UnsupportedGgufVersion;

        const n_tensors = readLe(u64, buf, 8);
        const n_kv = readLe(u64, buf, 16);
        var pos: usize = 24;

        var alignment: usize = 32;
        var sign_widths: [8]u32 = @splat(0);
        var n_sign_widths: usize = 0;
        var sign_values_off: usize = 0;
        var sign_values_len: usize = 0;
        var n_layers: u32 = 0;
        var d_model: u32 = 0;
        var d_ffn: u32 = 0;
        var n_head: u32 = 0;
        var n_head_kv: u32 = 0;
        var head_dim: u32 = 0;
        var rope_dim: u32 = 0;
        var full_attn_interval: u32 = 4;
        var ssm_conv_kernel: u32 = 4;
        var ssm_state_size: u32 = 128;
        var ssm_group_count: u32 = 16;
        var ssm_time_step_rank: u32 = 48;
        var ssm_inner_size: u32 = 6144;
        var hadamard_block_size: u32 = 1024;

        var kv_i: u64 = 0;
        while (kv_i < n_kv) : (kv_i += 1) {
            const key = readGgufStr(buf, &pos);
            const vtype = readLe(u32, buf, pos);
            pos += 4;

            if (std.mem.eql(u8, key, "general.architecture") and vtype == 8) {
                const arch_name = readGgufStr(buf, &pos);
                if (!std.mem.eql(u8, arch_name, "qwen35")) return error.UnsupportedModelArchitecture;
            } else if (std.mem.eql(u8, key, "general.alignment") and vtype == 4) {
                alignment = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.block_count") and vtype == 4) {
                n_layers = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.embedding_length") and vtype == 4) {
                d_model = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.feed_forward_length") and vtype == 4) {
                d_ffn = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.attention.head_count") and vtype == 4) {
                n_head = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.attention.head_count_kv") and vtype == 4) {
                n_head_kv = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.attention.key_length") and vtype == 4) {
                head_dim = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.rope.dimension_count") and vtype == 4) {
                rope_dim = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.rope.freq_base") and vtype == 6) {
                self.rope_freq_base = @bitCast(readLe(u32, buf, pos));
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.attention.layer_norm_rms_epsilon") and vtype == 6) {
                self.rms_eps = @bitCast(readLe(u32, buf, pos));
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.full_attention_interval") and vtype == 4) {
                full_attn_interval = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.conv_kernel") and vtype == 4) {
                ssm_conv_kernel = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.state_size") and vtype == 4) {
                ssm_state_size = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.group_count") and vtype == 4) {
                ssm_group_count = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.time_step_rank") and vtype == 4) {
                ssm_time_step_rank = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "qwen35.ssm.inner_size") and vtype == 4) {
                ssm_inner_size = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "prism.hadamard.block_size") and vtype == 4) {
                hadamard_block_size = readLe(u32, buf, pos);
                pos += 4;
            } else if (std.mem.eql(u8, key, "prism.hadamard.gdn_v_grouped") and vtype == 7) {
                self.hadamard_gdn_v_grouped = if (buf[pos] != 0) 1 else 0;
                pos += 1;
            } else if (std.mem.eql(u8, key, "prism.hadamard.inverse_weight_names") and vtype == 9) {
                const atype = readLe(u32, buf, pos);
                const alen: usize = @intCast(readLe(u64, buf, pos + 4));
                pos += 12;
                for (0..alen) |_| {
                    if (atype == 8) {
                        const s = readGgufStr(buf, &pos);
                        if (std.mem.eql(u8, s, "token_embd.weight")) self.inv_token_embd = 1;
                    }
                }
            } else if (std.mem.eql(u8, key, "prism.hadamard.sign_widths") and vtype == 9) {
                const atype = readLe(u32, buf, pos);
                const alen: usize = @intCast(readLe(u64, buf, pos + 4));
                pos += 12;
                const esz = scalarSize(atype);
                for (0..alen) |j| {
                    if (j < sign_widths.len and (atype == 4 or atype == 5)) {
                        sign_widths[j] = readLe(u32, buf, pos);
                        n_sign_widths = j + 1;
                    }
                    pos += esz;
                }
            } else if (std.mem.eql(u8, key, "prism.hadamard.sign_values") and vtype == 9) {
                const atype = readLe(u32, buf, pos);
                const alen: usize = @intCast(readLe(u64, buf, pos + 4));
                pos += 12;
                const esz = scalarSize(atype);
                if ((atype == 5 or atype == 4) and alen == SIGN_TOTAL_LEN) {
                    sign_values_off = pos;
                    sign_values_len = alen;
                }
                pos += alen * esz;
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
                const atype = readLe(u32, buf, pos);
                const alen: usize = @intCast(readLe(u64, buf, pos + 4));
                pos += 12;
                if (atype != 8) return error.InvalidTokenTable;
                self.tokens_kv_off = pos;
                self.n_tokens = @intCast(alen);
                for (0..alen) |_| _ = readGgufStr(buf, &pos);
            } else {
                skipGgufVal(buf, &pos, vtype);
            }
        }

        if (alignment != 32 or n_layers != N_LAYERS or d_model != D_MODEL or d_ffn != D_FFN or
            n_head != N_HEAD or n_head_kv != N_HEAD_KV or head_dim != HEAD_DIM or rope_dim != ROPE_DIM or
            full_attn_interval != FULL_ATTN_INTERVAL or ssm_conv_kernel != SSM_CONV_KERNEL or
            ssm_state_size != SSM_STATE_SIZE or ssm_group_count != SSM_GROUP_COUNT or
            ssm_time_step_rank != SSM_TIME_STEP_RANK or ssm_inner_size != SSM_INNER_SIZE or
            hadamard_block_size != HADAMARD_BLOCK_SIZE or self.n_tokens != N_VOCAB_TOTAL or
            sign_values_len != SIGN_TOTAL_LEN)
        {
            return error.UnsupportedModelLayout;
        }
        if (!std.math.isFinite(self.rms_eps) or self.rms_eps <= 0.0 or
            !std.math.isFinite(self.rope_freq_base) or self.rope_freq_base <= 0.0)
        {
            return error.UnsupportedGgufMetadata;
        }

        // Pack 28,672 Hadamard signs (±1) into 896 u32 bitwords (3,584 bytes total!).
        self.signs_bits = @splat(0);
        for (0..SIGN_TOTAL_LEN) |i| {
            const v: i32 = @bitCast(readLe(u32, buf, sign_values_off + i * 4));
            if (v != 1 and v != -1) return error.UnsupportedGgufMetadata;
            if (v < 0) {
                self.signs_bits[i >> 5] |= (@as(u32, 1) << @intCast(i & 31));
            }
        }
        var cur_off: u32 = 0;
        for (0..n_sign_widths) |wi| {
            const w = sign_widths[wi];
            if (w == D_MODEL) self.sign_5120_off = cur_off;
            if (w == SSM_INNER_SIZE) self.sign_6144_off = cur_off;
            if (w == D_FFN) self.sign_17408_off = cur_off;
            cur_off += w;
        }

        var gdn_idx: u32 = 0;
        var attn_idx: u32 = 0;
        for (0..N_LAYERS) |il| {
            if ((il + 1) % FULL_ATTN_INTERVAL == 0) {
                self.layers[il].kind = LAYER_FULL_ATTN;
                self.layers[il].state_idx = attn_idx;
                attn_idx += 1;
            } else {
                self.layers[il].kind = LAYER_GDN;
                self.layers[il].state_idx = gdn_idx;
                gdn_idx += 1;
            }
        }
        assert(gdn_idx == N_GDN_LAYERS and attn_idx == N_ATTN_LAYERS);

        const n_tensors_usize: usize = @intCast(n_tensors);
        const tensor_dir_pos = pos;
        for (0..n_tensors_usize) |_| {
            _ = readGgufStr(buf, &pos);
            const n_dims = readLe(u32, buf, pos);
            pos += 4 + @as(usize, n_dims) * 8 + 12;
        }
        const data_start: usize = std.mem.alignForward(usize, pos, 32);
        if (data_start >= buf.len) return error.TruncatedGguf;
        self.data_start = data_start;

        pos = tensor_dir_pos;
        for (0..n_tensors_usize) |_| {
            const name = readGgufStr(buf, &pos);
            const n_dims = readLe(u32, buf, pos);
            pos += 4;
            var ne0: u64 = 1;
            var ne_rows: u64 = 1;
            for (0..n_dims) |d| {
                const dim_val = readLe(u64, buf, pos);
                pos += 8;
                if (d == 0) ne0 = dim_val else ne_rows *= dim_val;
            }
            const ggml_type = readLe(u32, buf, pos);
            const rel_off = readLe(u64, buf, pos + 4);
            pos += 12;

            const byte_len = try common.ggmlTensorBytes(ggml_type, ne0, ne_rows);
            const abs_off: usize = data_start + @as(usize, @intCast(rel_off));
            if ((abs_off & 31) != 0) return error.InvalidTensorOffset;
            if (abs_off + @as(usize, @intCast(byte_len)) > buf.len) return error.TruncatedGguf;
            const off32: u32 = @intCast(abs_off >> 5);

            try self.assignTensor(name, ggml_type, off32);
        }

        // Handle tied output if checkpoint omitted output.weight
        if (self.output_off32 == 0) {
            self.output_off32 = self.token_embd_off32;
            self.output_type = self.embed_type;
        }

        try self.validateLoaded();
    }

    fn isSupportedQuant(ggml_type: u32) bool {
        return ggml_type == GGML_TYPE_PQ2_0 or ggml_type == GGML_TYPE_PTQ1_0 or ggml_type == GGML_TYPE_Q2_0;
    }

    fn recordQuantType(self: *MappedModel, ggml_type: u32) !void {
        if (!isSupportedQuant(ggml_type)) return error.UnsupportedTensorType;
        if (self.weight_type == 0) {
            self.weight_type = ggml_type;
        } else if (self.weight_type != ggml_type) {
            return error.UnsupportedTensorType;
        }
    }

    fn assignTensor(self: *MappedModel, name: []const u8, ggml_type: u32, off32: u32) !void {
        if (std.mem.eql(u8, name, "token_embd.weight")) {
            if (!isSupportedQuant(ggml_type)) return error.UnsupportedTensorType;
            self.embed_type = ggml_type;
            self.token_embd_off32 = off32;
        } else if (std.mem.eql(u8, name, "output_norm.weight")) {
            if (ggml_type != 0) return error.UnsupportedTensorType;
            self.output_norm_off32 = off32;
        } else if (std.mem.eql(u8, name, "output.weight")) {
            if (!isSupportedQuant(ggml_type)) return error.UnsupportedTensorType;
            self.output_type = ggml_type;
            self.output_off32 = off32;
        } else if (std.mem.startsWith(u8, name, "blk.")) {
            const rest = name[4..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return;
            const il = std.fmt.parseUnsigned(usize, rest[0..dot], 10) catch return;
            if (il >= N_LAYERS) return;
            const suffix = rest[dot + 1 ..];
            var ld = &self.layers[il];

            if (std.mem.eql(u8, suffix, "attn_norm.weight")) {
                ld.attn_norm_off32 = off32;
            } else if (std.mem.eql(u8, suffix, "post_attention_norm.weight")) {
                ld.post_attn_norm_off32 = off32;
            } else if (std.mem.eql(u8, suffix, "ffn_gate.weight")) {
                try self.recordQuantType(ggml_type);
                ld.ffn_gate_off32 = off32;
            } else if (std.mem.eql(u8, suffix, "ffn_up.weight")) {
                try self.recordQuantType(ggml_type);
                ld.ffn_up_off32 = off32;
            } else if (std.mem.eql(u8, suffix, "ffn_down.weight")) {
                try self.recordQuantType(ggml_type);
                ld.ffn_down_off32 = off32;
            } else if (ld.kind == LAYER_GDN) {
                if (std.mem.eql(u8, suffix, "attn_qkv.weight")) {
                    try self.recordQuantType(ggml_type);
                    ld.op0_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "attn_gate.weight")) {
                    try self.recordQuantType(ggml_type);
                    ld.op1_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "ssm_conv1d.weight")) {
                    ld.op2_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "ssm_dt.bias")) {
                    ld.op3_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "ssm_a")) {
                    ld.op4_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "ssm_alpha.weight")) {
                    ld.op5_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "ssm_beta.weight")) {
                    ld.op6_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "ssm_norm.weight")) {
                    ld.op7_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "ssm_out.weight")) {
                    try self.recordQuantType(ggml_type);
                    ld.op8_off32 = off32;
                }
            } else {
                if (std.mem.eql(u8, suffix, "attn_q.weight")) {
                    try self.recordQuantType(ggml_type);
                    ld.op0_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "attn_k.weight")) {
                    try self.recordQuantType(ggml_type);
                    ld.op1_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "attn_v.weight")) {
                    try self.recordQuantType(ggml_type);
                    ld.op2_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "attn_output.weight")) {
                    try self.recordQuantType(ggml_type);
                    ld.op3_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "attn_q_norm.weight")) {
                    ld.op4_off32 = off32;
                } else if (std.mem.eql(u8, suffix, "attn_k_norm.weight")) {
                    ld.op5_off32 = off32;
                }
            }
        }
    }

    fn validateLoaded(self: *const MappedModel) !void {
        if (self.weight_type == 0 or self.embed_type == 0 or self.output_type == 0) return error.UnsupportedModelLayout;
        if (self.embed_type != self.weight_type or self.output_type != self.weight_type) return error.UnsupportedModelLayout;
        if (self.token_embd_off32 == 0 or self.output_norm_off32 == 0 or self.output_off32 == 0) return error.UnsupportedModelLayout;
        for (self.layers) |ld| {
            if (ld.attn_norm_off32 == 0 or ld.post_attn_norm_off32 == 0 or
                ld.ffn_gate_off32 == 0 or ld.ffn_up_off32 == 0 or ld.ffn_down_off32 == 0)
                return error.UnsupportedModelLayout;
            if (ld.kind == LAYER_GDN) {
                if (ld.op0_off32 == 0 or ld.op1_off32 == 0 or ld.op2_off32 == 0 or
                    ld.op3_off32 == 0 or ld.op4_off32 == 0 or ld.op5_off32 == 0 or
                    ld.op6_off32 == 0 or ld.op7_off32 == 0 or ld.op8_off32 == 0)
                    return error.UnsupportedModelLayout;
            } else {
                if (ld.op0_off32 == 0 or ld.op1_off32 == 0 or ld.op2_off32 == 0 or
                    ld.op3_off32 == 0 or ld.op4_off32 == 0 or ld.op5_off32 == 0)
                    return error.UnsupportedModelLayout;
            }
        }
    }
};
