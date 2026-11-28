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

pub const MODEL_MAX_SEQ: u32 = 131072;
pub const N_LAYERS: usize = 42;
pub const N_GLOBAL_KV_LAYERS: usize = 4; // layers 5, 11, 17, 23
pub const N_SWA_KV_LAYERS: usize = 20; // layers 0..4, 6..10, 12..16, 18..22
pub const N_SHARED_KV_LAYERS: usize = 18; // layers 24..41

pub const D_MODEL: usize = 2560;
pub const D_FFN: usize = 10240;
pub const D_PLE: usize = 256;
pub const N_HEAD: usize = 8;
pub const N_HEAD_KV: usize = 2;
pub const HEAD_DIM_SWA: usize = 256;
pub const HEAD_DIM_GLOBAL: usize = 512;
pub const D_Q_SWA: usize = N_HEAD * HEAD_DIM_SWA; // 2048
pub const D_KV_SWA: usize = N_HEAD_KV * HEAD_DIM_SWA; // 512
pub const D_Q_GLOBAL: usize = N_HEAD * HEAD_DIM_GLOBAL; // 4096
pub const D_KV_GLOBAL: usize = N_HEAD_KV * HEAD_DIM_GLOBAL; // 1024
pub const SWA_WINDOW: usize = 512;
pub const SWA_RING_CAP: usize = 1024;
pub const N_VOCAB_TOTAL: usize = 262144;

pub const FLAG_GLOBAL: u32 = 1 << 0;
pub const FLAG_SHARED_KV: u32 = 1 << 1;

/// 80-byte flat descriptor shared directly between CPU and Metal 4 kernels.
/// Every `*_off32` field stores `abs_byte_offset >> 5` (32-byte alignment -> 128 GiB).
pub const LayerDesc = extern struct {
    flags: u32,
    kv_slot: u32,
    layer_scale: f32,
    attn_norm_off32: u32,
    post_attn_norm_off32: u32,
    ffn_norm_off32: u32,
    post_ffn_norm_off32: u32,
    post_norm_off32: u32,
    attn_q_off32: u32,
    attn_k_off32: u32,
    attn_v_off32: u32,
    attn_out_off32: u32,
    attn_q_norm_off32: u32,
    attn_k_norm_off32: u32,
    ffn_gate_off32: u32,
    ffn_up_off32: u32,
    ffn_down_off32: u32,
    inp_gate_off32: u32,
    proj_off32: u32,
    _pad: u32,
};

comptime {
    if (@sizeOf(LayerDesc) != 80) @compileError("LayerDesc must be 80 bytes");
    if (N_GLOBAL_KV_LAYERS + N_SWA_KV_LAYERS + N_SHARED_KV_LAYERS != N_LAYERS) {
        @compileError("Layer partition must sum to N_LAYERS");
    }
    if ((SWA_RING_CAP & (SWA_RING_CAP - 1)) != 0) {
        @compileError("SWA_RING_CAP must be a power of two");
    }
}

pub const MappedModel = struct {
    mmap_ptr: [*]align(16384) const u8,
    file_size: usize,
    mapped_size: usize,
    data_start: usize,
    tokens_kv_off: usize,
    n_tokens: u32,
    token_embd_off32: u32,
    output_norm_off32: u32,
    per_layer_token_embd_off32: u32,
    per_layer_model_proj_off32: u32,
    per_layer_proj_norm_off32: u32,
    rope_freqs_off32: u32,
    rms_eps: f32,
    rope_base: f32,
    rope_base_swa: f32,
    final_logit_softcap: f32,
    layers: [N_LAYERS]LayerDesc,

    pub fn open(path_z: ?[*:0]const u8) !MappedModel {
        var fallback_buf: [512]u8 = undefined;
        const path = path_z orelse common.resolveHfSnapshot(&fallback_buf, "models--google--gemma-4-E4B-it-qat-q4_0-gguf", "gemma-4-E4B_q4_0-it.gguf") orelse return error.ModelFileNotFound;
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
        // Skip MADV_WILLNEED on 4.8 GiB GGUF (>2s stall); Metal faults pages lazily.

        const base: [*]align(16384) const u8 = @ptrCast(aligned_raw);
        var m = MappedModel{
            .mmap_ptr = base,
            .file_size = file_size,
            .mapped_size = mapped_size,
            .data_start = 0,
            .tokens_kv_off = 0,
            .n_tokens = 0,
            .token_embd_off32 = 0,
            .output_norm_off32 = 0,
            .per_layer_token_embd_off32 = 0,
            .per_layer_model_proj_off32 = 0,
            .per_layer_proj_norm_off32 = 0,
            .rope_freqs_off32 = 0,
            .rms_eps = 1e-6,
            .rope_base = 1000000.0,
            .rope_base_swa = 10000.0,
            .final_logit_softcap = 30.0,
            .layers = @splat(std.mem.zeroes(LayerDesc)),
        };
        errdefer m.deinit();

        try common.validateLayout(base[0..file_size], "gemma4", MODEL_MAX_SEQ, N_VOCAB_TOTAL, "d37881335f32ed68548152e1516a6be8aa3b6d4ed8893ad27fadea2261b92ffd");
        try m.parseHeader();
        m.validateLoadedModel();
        return m;
    }

    pub fn deinit(self: *MappedModel) void {
        assert(self.mapped_size > 0);
        const rc = c.munmap(@ptrCast(@constCast(self.mmap_ptr)), self.mapped_size);
        assert(rc == 0);
    }

    fn parseHeader(self: *MappedModel) !void {
        const buf = self.mmap_ptr[0..self.file_size];
        if (!std.mem.eql(u8, buf[0..4], "GGUF")) return error.InvalidGgufMagic;
        const version = readLe(u32, buf, 4);
        if (version < 2 or version > 3) return error.UnsupportedGgufVersion;

        const n_tensors = readLe(u64, buf, 8);
        const n_kv = readLe(u64, buf, 16);
        var pos: usize = 24;

        var swa_flags: [N_LAYERS]bool = @splat(true);
        const shared_kv = try self.parseKvEntries(buf, &pos, n_kv, &swa_flags);
        self.assignLayerSlots(&swa_flags, shared_kv);
        self.parseTensorOffsets(buf, &pos, n_tensors);
    }

    fn parseKvEntries(
        self: *MappedModel,
        buf: []const u8,
        pos: *usize,
        n_kv: u64,
        swa_flags: *[N_LAYERS]bool,
    ) !u32 {
        assert(pos.* <= buf.len);
        var shared_kv_layers: u32 = N_SHARED_KV_LAYERS;

        var kv_i: u64 = 0;
        while (kv_i < n_kv) : (kv_i += 1) {
            const key = readGgufStr(buf, pos);
            const vtype = readLe(u32, buf, pos.*);
            pos.* += 4;

            if (std.mem.eql(u8, key, "gemma4.attention.layer_norm_rms_epsilon") and
                vtype == 6)
            {
                self.rms_eps = @bitCast(readLe(u32, buf, pos.*));
                pos.* += 4;
            } else if (std.mem.eql(u8, key, "gemma4.rope.freq_base") and vtype == 6) {
                self.rope_base = @bitCast(readLe(u32, buf, pos.*));
                pos.* += 4;
            } else if (std.mem.eql(u8, key, "gemma4.rope.freq_base_swa") and vtype == 6) {
                self.rope_base_swa = @bitCast(readLe(u32, buf, pos.*));
                pos.* += 4;
            } else if (std.mem.eql(u8, key, "gemma4.final_logit_softcapping") and
                vtype == 6)
            {
                self.final_logit_softcap = @bitCast(readLe(u32, buf, pos.*));
                pos.* += 4;
            } else if (std.mem.eql(u8, key, "gemma4.attention.shared_kv_layers") and
                (vtype == 4 or vtype == 5))
            {
                shared_kv_layers = readLe(u32, buf, pos.*);
                pos.* += 4;
            } else if (std.mem.eql(u8, key, "gemma4.attention.sliding_window_pattern") and
                vtype == 9)
            {
                const atype = readLe(u32, buf, pos.*);
                const alen = readLe(u64, buf, pos.* + 4);
                pos.* += 12;
                var j: usize = 0;
                while (j < alen) : (j += 1) {
                    if (j < N_LAYERS and atype == 7) swa_flags[j] = buf[pos.*] != 0;
                    pos.* += scalarSize(atype);
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
                const atype = readLe(u32, buf, pos.*);
                const alen = readLe(u64, buf, pos.* + 4);
                pos.* += 12;
                if (atype != 8) return error.InvalidTokenTable;
                self.tokens_kv_off = pos.*;
                self.n_tokens = @intCast(alen);
                var j: u64 = 0;
                while (j < alen) : (j += 1) {
                    _ = readGgufStr(buf, pos);
                }
            } else {
                skipGgufVal(buf, pos, vtype);
            }
        }
        return shared_kv_layers;
    }

    fn assignLayerSlots(
        self: *MappedModel,
        swa_flags: *const [N_LAYERS]bool,
        shared_kv_layers: u32,
    ) void {
        assert(shared_kv_layers <= N_LAYERS);
        const first_shared: usize = N_LAYERS - @as(usize, shared_kv_layers);
        var swa_idx: u32 = 0;
        var global_idx: u32 = 0;
        var last_swa_slot: u32 = 0;
        var last_global_slot: u32 = 0;

        for (0..N_LAYERS) |il| {
            const is_global = !swa_flags[il];
            const is_shared = (il >= first_shared);
            var fl: u32 = 0;
            if (is_global) fl |= FLAG_GLOBAL;
            if (is_shared) fl |= FLAG_SHARED_KV;
            self.layers[il].flags = fl;
            self.layers[il].layer_scale = 1.0;

            if (!is_shared) {
                if (is_global) {
                    self.layers[il].kv_slot = global_idx;
                    last_global_slot = global_idx;
                    global_idx += 1;
                } else {
                    self.layers[il].kv_slot = swa_idx;
                    last_swa_slot = swa_idx;
                    swa_idx += 1;
                }
            } else {
                self.layers[il].kv_slot = if (is_global) last_global_slot else last_swa_slot;
            }
        }
        assert(global_idx == N_GLOBAL_KV_LAYERS);
        assert(swa_idx == N_SWA_KV_LAYERS);
    }

    fn parseTensorOffsets(self: *MappedModel, buf: []const u8, pos: *usize, n_tensors: u64) void {
        assert(n_tensors > 0);
        const tensor_dir_pos = pos.*;
        var ti: u64 = 0;
        while (ti < n_tensors) : (ti += 1) {
            _ = readGgufStr(buf, pos);
            const n_dims = readLe(u32, buf, pos.*);
            pos.* += 4 + @as(usize, n_dims) * 8 + 12;
        }
        const data_start: usize = (pos.* + 31) & ~@as(usize, 31);
        assert(data_start < buf.len);
        self.data_start = data_start;

        pos.* = tensor_dir_pos;
        ti = 0;
        while (ti < n_tensors) : (ti += 1) {
            const name = readGgufStr(buf, pos);
            const n_dims = readLe(u32, buf, pos.*);
            pos.* += 4 + @as(usize, n_dims) * 8;
            _ = readLe(u32, buf, pos.*); // ggml_type
            const rel_off = readLe(u64, buf, pos.* + 4);
            pos.* += 12;

            const abs_off: usize = data_start + @as(usize, @intCast(rel_off));
            assert((abs_off & 31) == 0);
            assert(abs_off < buf.len);
            const off32: u32 = @intCast(abs_off >> 5);
            self.recordTensorOffset(buf, name, abs_off, off32);
        }
    }

    fn recordTensorOffset(
        self: *MappedModel,
        buf: []const u8,
        name: []const u8,
        abs_off: usize,
        off32: u32,
    ) void {
        if (std.mem.eql(u8, name, "token_embd.weight")) {
            self.token_embd_off32 = off32;
        } else if (std.mem.eql(u8, name, "output_norm.weight")) {
            self.output_norm_off32 = off32;
        } else if (std.mem.eql(u8, name, "per_layer_token_embd.weight")) {
            self.per_layer_token_embd_off32 = off32;
        } else if (std.mem.eql(u8, name, "per_layer_model_proj.weight")) {
            self.per_layer_model_proj_off32 = off32;
        } else if (std.mem.eql(u8, name, "per_layer_proj_norm.weight")) {
            self.per_layer_proj_norm_off32 = off32;
        } else if (std.mem.eql(u8, name, "rope_freqs.weight")) {
            self.rope_freqs_off32 = off32;
        } else if (std.mem.startsWith(u8, name, "blk.")) {
            const rest = name[4..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return;
            const il = std.fmt.parseUnsigned(usize, rest[0..dot], 10) catch return;
            if (il >= N_LAYERS) return;
            assignBlockTensor(buf, &self.layers[il], rest[dot + 1 ..], abs_off, off32);
        }
    }

    fn validateLoadedModel(self: *const MappedModel) void {
        assert(self.n_tokens == N_VOCAB_TOTAL);
        assert(self.token_embd_off32 != 0);
        assert(self.output_norm_off32 != 0);
        assert(self.per_layer_token_embd_off32 != 0);
        assert(self.per_layer_model_proj_off32 != 0);
        assert(self.per_layer_proj_norm_off32 != 0);
        assert(self.rms_eps > 0.0);
        for (self.layers) |ld| {
            assert(ld.attn_q_off32 != 0);
            assert(ld.attn_out_off32 != 0);
            assert(ld.ffn_gate_off32 != 0);
            assert(ld.ffn_up_off32 != 0);
            assert(ld.ffn_down_off32 != 0);
            assert(ld.inp_gate_off32 != 0);
            assert(ld.proj_off32 != 0);
            assert(std.math.isFinite(ld.layer_scale));
            if ((ld.flags & FLAG_SHARED_KV) == 0) {
                assert(ld.attn_k_off32 != 0);
                assert(ld.attn_v_off32 != 0);
            }
        }
    }
};

fn assignBlockTensor(
    buf: []const u8,
    ld: *LayerDesc,
    suffix: []const u8,
    abs_off: usize,
    off32: u32,
) void {
    if (std.mem.eql(u8, suffix, "attn_norm.weight")) {
        ld.attn_norm_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "post_attention_norm.weight")) {
        ld.post_attn_norm_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "ffn_norm.weight")) {
        ld.ffn_norm_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "post_ffw_norm.weight")) {
        ld.post_ffn_norm_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "post_norm.weight")) {
        ld.post_norm_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "attn_q.weight")) {
        ld.attn_q_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "attn_k.weight")) {
        ld.attn_k_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "attn_v.weight")) {
        ld.attn_v_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "attn_output.weight")) {
        ld.attn_out_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "attn_q_norm.weight")) {
        ld.attn_q_norm_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "attn_k_norm.weight")) {
        ld.attn_k_norm_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "ffn_gate.weight")) {
        ld.ffn_gate_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "ffn_up.weight")) {
        ld.ffn_up_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "ffn_down.weight")) {
        ld.ffn_down_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "inp_gate.weight")) {
        ld.inp_gate_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "proj.weight")) {
        ld.proj_off32 = off32;
    } else if (std.mem.eql(u8, suffix, "layer_output_scale.weight")) {
        ld.layer_scale = @bitCast(readLe(u32, buf, abs_off));
    }
}
