const std = @import("std");
const common = @import("gguf_common");

pub const MAX_LAYERS: usize = 64;
pub const N_VOCAB_MAX: usize = 248320;
pub const MAX_SIGN_VALUES: usize = 32768; // 5120 + 6144 + 17408 = 28672

pub const LAYER_GDN: u32 = 0;
pub const LAYER_FULL_ATTN: u32 = 1;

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

comptime {
    if (@sizeOf(TensorSlice) != 32) @compileError("TensorSlice ABI mismatch");
    if (@sizeOf(ModelInfo) != 224) @compileError("ModelInfo ABI mismatch");
    if (@sizeOf(LayerDesc) != 648) @compileError("LayerDesc ABI mismatch");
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
