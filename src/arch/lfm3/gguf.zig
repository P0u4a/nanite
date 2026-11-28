const std = @import("std");
const c = std.c;
const common = @import("gguf_common");

pub const assert = common.assert;
pub const scalarSize = common.scalarSize;
pub const readLe = common.readLe;
pub const readGgufStr = common.readGgufStr;
pub const skipGgufVal = common.skipGgufVal;
pub const hashBytes = common.hashBytes;
pub const readAnchoredToken = common.readAnchoredToken;

pub const MODEL_MAX_SEQ: u32 = 262144;
pub const N_LAYERS: usize = 24;
pub const N_CONV_LAYERS: usize = 13;
pub const N_ATTN_LAYERS: usize = 11; // 6 global + 5 sliding-window
pub const N_GLOBAL_LAYERS: usize = 6;
pub const N_SWA_LAYERS: usize = 5;
pub const SWA_RING_CAP: usize = 512; // Power-of-2 ring buffer for w=256 SWA layers
pub const D_MODEL: usize = 2048;
pub const D_FFN: usize = 7680;
pub const N_HEAD: usize = 16;
pub const N_HEAD_KV: usize = 4;
pub const HEAD_DIM: usize = 128;
pub const CONV_K: usize = 7;
pub const CONV_STATE_LEN: usize = 6;
pub const SWA_WINDOW: usize = 256;
pub const N_VOCAB_TOTAL: usize = 128000;
pub const N_VOCAB_ACTIVE: usize = 125033; // 125033..127999 are unused [PAD...]
pub const N_VOCAB_NORMAL: usize = 124893;

pub const LAYER_SHORTCONV: u32 = 0;
pub const LAYER_ATTN_GLOBAL: u32 = 1;
pub const LAYER_ATTN_SWA: u32 = 2;

/// 64-byte flat descriptor shared directly between CPU and Metal 4 kernel.
/// All *_off fields are byte offsets from the page-aligned mmap base.
pub const LayerDesc = extern struct {
    kind: u32,
    state_idx: u32,
    attn_norm_off: u32,
    post_attn_norm_off: u32,
    ffn_norm_off: u32,
    post_ffn_norm_off: u32,
    ffn_gate_off: u32,
    ffn_up_off: u32,
    ffn_down_off: u32,
    op0_off: u32, // shortconv.in_proj  | attn_q
    op1_off: u32, // shortconv.conv     | attn_k
    op2_off: u32, // shortconv.out_proj | attn_v
    op3_off: u32, // 0                  | attn_output
    op4_off: u32, // 0                  | attn_gate
    op5_off: u32, // 0                  | attn_q_norm
    op6_off: u32, // 0                  | attn_k_norm
};

comptime {
    if (@sizeOf(LayerDesc) != 64) @compileError("LayerDesc must be 64 bytes");
}

pub const MappedModel = struct {
    mmap_ptr: [*]align(16384) const u8,
    file_size: usize,
    mapped_size: usize,
    data_start: u32,
    tokens_kv_off: usize,
    n_tokens: u32,
    token_embd_off: u32,
    output_norm_off: u32,
    rope_freqs_off: u32,
    rms_eps: f32,
    rope_base: f32,
    rope_base_swa: f32,
    layers: [N_LAYERS]LayerDesc,

    pub fn open(path_z: ?[*:0]const u8) !MappedModel {
        var fallback_buf: [512]u8 = undefined;
        const path = path_z orelse common.resolveHfSnapshot(&fallback_buf, "models--LiquidAI--LFM3-1.7B-GGUF", "LFM3-1.7B-QAD-Q4_0.gguf") orelse return error.ModelFileNotFound;
        const fd = c.open(path, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
        if (fd < 0) return error.ModelFileNotFound;
        defer _ = c.close(fd);

        const end_off = c.lseek(fd, 0, c.SEEK.END);
        if (end_off <= 64) return error.InvalidGguf;
        const file_size: usize = @intCast(end_off);
        const mapped_size: usize = (file_size + 16383) & ~@as(usize, 16383);

        const raw = c.mmap(
            null,
            mapped_size,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            fd,
            0,
        );
        if (raw == c.MAP_FAILED) return error.MmapFailed;
        // Advise sequential/willneed for fast page table prefault
        const aligned_raw: *align(16384) anyopaque = @alignCast(raw);
        const base: [*]align(16384) const u8 = @ptrCast(aligned_raw);
        var m = MappedModel{
            .mmap_ptr = base,
            .file_size = file_size,
            .mapped_size = mapped_size,
            .data_start = 0,
            .tokens_kv_off = 0,
            .n_tokens = 0,
            .token_embd_off = 0,
            .output_norm_off = 0,
            .rope_freqs_off = 0,
            .rms_eps = 1e-5,
            .rope_base = 1000000.0,
            .rope_base_swa = 10000.0,
            .layers = @splat(std.mem.zeroes(LayerDesc)),
        };
        errdefer m.deinit();

        if (file_size > std.math.maxInt(u32)) return error.UnsupportedModelLayout;
        try common.validateLayout(base[0..file_size], "lfm3", MODEL_MAX_SEQ, N_VOCAB_TOTAL, "41769771710dcbbe53f5e28d6c4110783f3da4d7753564c61e549a06c0b6c994");
        try m.parseHeader();
        _ = c.madvise(aligned_raw, file_size, c.MADV.WILLNEED);
        return m;
    }

    pub fn deinit(self: *MappedModel) void {
        const rc = c.munmap(@ptrCast(@constCast(self.mmap_ptr)), self.mapped_size);
        if (rc != 0) @panic("nanite lfm3 munmap failed");
    }

    fn parseHeader(self: *MappedModel) !void {
        const buf = self.mmap_ptr[0..self.file_size];
        if (!std.mem.eql(u8, buf[0..4], "GGUF")) return error.InvalidGgufMagic;
        const version = readLe(u32, buf, 4);
        if (version < 2 or version > 3) return error.UnsupportedGgufVersion;

        const n_tensors = readLe(u64, buf, 8);
        const n_kv = readLe(u64, buf, 16);
        var pos: usize = 24;

        var swa_flags: [N_LAYERS]bool = @splat(false);
        var kv_heads: [N_LAYERS]u32 = @splat(0);

        var kv_i: u64 = 0;
        while (kv_i < n_kv) : (kv_i += 1) {
            const key = readGgufStr(buf, &pos);
            const vtype = readLe(u32, buf, pos);
            pos += 4;

            if (std.mem.eql(u8, key, "lfm3.attention.layer_norm_rms_epsilon") and vtype == 6) {
                self.rms_eps = @bitCast(readLe(u32, buf, pos));
                pos += 4;
            } else if (std.mem.eql(u8, key, "lfm3.rope.freq_base") and vtype == 6) {
                self.rope_base = @bitCast(readLe(u32, buf, pos));
                pos += 4;
            } else if (std.mem.eql(u8, key, "lfm3.rope.freq_base_swa") and vtype == 6) {
                self.rope_base_swa = @bitCast(readLe(u32, buf, pos));
                pos += 4;
            } else if (std.mem.eql(u8, key, "lfm3.attention.head_count_kv") and vtype == 9) {
                const atype = readLe(u32, buf, pos);
                const alen = readLe(u64, buf, pos + 4);
                pos += 12;
                var j: usize = 0;
                while (j < alen) : (j += 1) {
                    const h: u32 = if (atype == 4 or atype == 5) readLe(u32, buf, pos) else 0;
                    if (j < N_LAYERS) kv_heads[j] = h;
                    pos += scalarSize(atype);
                }
            } else if (std.mem.eql(u8, key, "lfm3.attention.sliding_window_pattern") and vtype == 9) {
                const atype = readLe(u32, buf, pos);
                const alen = readLe(u64, buf, pos + 4);
                pos += 12;
                var j: usize = 0;
                while (j < alen) : (j += 1) {
                    if (j < N_LAYERS and atype == 7) swa_flags[j] = buf[pos] != 0;
                    pos += scalarSize(atype);
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
                const atype = readLe(u32, buf, pos);
                const alen = readLe(u64, buf, pos + 4);
                pos += 12;
                if (atype != 8) return error.InvalidTokenTable;
                self.tokens_kv_off = pos;
                self.n_tokens = @intCast(alen);
                var j: u64 = 0;
                while (j < alen) : (j += 1) {
                    _ = readGgufStr(buf, &pos);
                }
            } else {
                skipGgufVal(buf, &pos, vtype);
            }
        }

        // Assign layer kinds and compact state indices (Global 0..5, SWA ring 0..4, ShortConv 0..12)
        var conv_idx: u32 = 0;
        var global_idx: u32 = 0;
        var swa_idx: u32 = 0;
        for (0..N_LAYERS) |il| {
            if (kv_heads[il] == 0) {
                self.layers[il].kind = LAYER_SHORTCONV;
                self.layers[il].state_idx = conv_idx;
                conv_idx += 1;
            } else if (swa_flags[il]) {
                self.layers[il].kind = LAYER_ATTN_SWA;
                self.layers[il].state_idx = swa_idx;
                swa_idx += 1;
            } else {
                self.layers[il].kind = LAYER_ATTN_GLOBAL;
                self.layers[il].state_idx = global_idx;
                global_idx += 1;
            }
        }

        // First pass: remember tensor metadata start, advance to find data_start, then resolve offsets
        const tensor_dir_pos = pos;
        var ti: u64 = 0;
        while (ti < n_tensors) : (ti += 1) {
            _ = readGgufStr(buf, &pos);
            const n_dims = readLe(u32, buf, pos);
            pos += 4 + @as(usize, n_dims) * 8 + 12;
        }
        const data_start: usize = (pos + 31) & ~@as(usize, 31);
        self.data_start = @intCast(data_start);

        pos = tensor_dir_pos;
        ti = 0;
        while (ti < n_tensors) : (ti += 1) {
            const name = readGgufStr(buf, &pos);
            const n_dims = readLe(u32, buf, pos);
            pos += 4 + @as(usize, n_dims) * 8;
            _ = readLe(u32, buf, pos); // ggml_type
            const rel_off = readLe(u64, buf, pos + 4);
            pos += 12;

            const abs_off: u32 = @intCast(data_start + @as(usize, @intCast(rel_off)));
            if (std.mem.eql(u8, name, "token_embd.weight")) {
                self.token_embd_off = abs_off;
            } else if (std.mem.eql(u8, name, "output_norm.weight")) {
                self.output_norm_off = abs_off;
            } else if (std.mem.eql(u8, name, "rope_freqs.weight")) {
                self.rope_freqs_off = abs_off;
            } else if (std.mem.startsWith(u8, name, "blk.")) {
                const rest = name[4..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const il = std.fmt.parseUnsigned(usize, rest[0..dot], 10) catch continue;
                if (il >= N_LAYERS) continue;
                const suffix = rest[dot + 1 ..];
                var ld = &self.layers[il];

                if (std.mem.eql(u8, suffix, "attn_norm.weight")) {
                    ld.attn_norm_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "post_attention_norm.weight")) {
                    ld.post_attn_norm_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "ffn_norm.weight")) {
                    ld.ffn_norm_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "post_ffw_norm.weight")) {
                    ld.post_ffn_norm_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "ffn_gate.weight")) {
                    ld.ffn_gate_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "ffn_up.weight")) {
                    ld.ffn_up_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "ffn_down.weight")) {
                    ld.ffn_down_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "shortconv.in_proj.weight") or std.mem.eql(u8, suffix, "attn_q.weight")) {
                    ld.op0_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "shortconv.conv.weight") or std.mem.eql(u8, suffix, "attn_k.weight")) {
                    ld.op1_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "shortconv.out_proj.weight") or std.mem.eql(u8, suffix, "attn_v.weight")) {
                    ld.op2_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "attn_output.weight")) {
                    ld.op3_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "attn_gate.weight")) {
                    ld.op4_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "attn_q_norm.weight")) {
                    ld.op5_off = abs_off;
                } else if (std.mem.eql(u8, suffix, "attn_k_norm.weight")) {
                    ld.op6_off = abs_off;
                }
            }
        }
    }
};
