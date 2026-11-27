const std = @import("std");
const c = std.c;
const gguf = @import("gguf.zig");
const m4 = @import("metal4_common");

const assert = m4.assert;
const Id = m4.Id;
const RAW_MSL: [:0]const u8 = @embedFile("kernels.metal");

pub const PREFILL_MAX_B: usize = 4;
pub const EPH_MAX_B: usize = 256;
pub const EPH_THRESHOLD_B: usize = 1;
pub const MAX_CHUNKS_PER_CB: usize = 1;

// Permanent Unified Scratch: 8 KiB ctrl + 40 KiB res/emb0/ple + 20 KiB norm + 156 KiB work
// = 229,376 B (224.0 KiB total).
pub const SCRATCH_BYTES: usize = 8192 + 40960 + 20480 + 159744;
pub const LAYER_IDS_OFFSET: usize = 4608; // 42 * 16 B = 672 B [4608..5280)
pub const CHUNK_CTRL_OFFSET: usize = 5280; // 2 banks * 1 * 48 B = 96 B [5280..5376)

pub const N_CHECKPOINTS: usize = 3;
pub const SWA_LIVE_HALFS: usize =
    gguf.N_SWA_KV_LAYERS * 2 * gguf.SWA_RING_CAP * gguf.D_KV_SWA;
pub const SWA_CKPT_HALFS: usize =
    gguf.N_SWA_KV_LAYERS * 2 * gguf.SWA_WINDOW * gguf.D_KV_SWA;

pub const KernelCtrl = extern struct {
    token_ids: [4]u32,
    base_pos: u32,
    batch_len: u32,
    max_seq: u32,
    top_k: u32,
    temp: f32,
    repeat_penalty: f32,
    rms_eps: f32,
    final_softcap: f32,
    rng_seed: u32,
    n_recent: u32,
    sample_last: u32,
    out_token: u32,
    tok_embd_off32: u32,
    out_norm_off32: u32,
    ple_tok_embd_off32: u32,
    ple_model_proj_off32: u32,
    ple_proj_norm_off32: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    recent_tokens: [64]u32,
    inv_freq_global: [64]f32,
    inv_freq_swa: [128]f32,
    layers: [gguf.N_LAYERS]gguf.LayerDesc,
};

pub const ChunkCtrl = extern struct {
    token_ids: [8]u32,
    base_pos: u32,
    batch_len: u32,
    sample_last: u32,
    eph_info: u32 = 0,
};

comptime {
    if (@sizeOf(KernelCtrl) != 4480) @compileError("KernelCtrl ABI size mismatch");
    if (@sizeOf(KernelCtrl) > LAYER_IDS_OFFSET) @compileError("KernelCtrl overlaps layer_ids");
    if (@sizeOf(ChunkCtrl) != 48) @compileError("ChunkCtrl ABI size mismatch");
    if (CHUNK_CTRL_OFFSET + 2 * MAX_CHUNKS_PER_CB * @sizeOf(ChunkCtrl) > 8192) {
        @compileError("ChunkCtrl overflows 8192B ctrl page");
    }
    // Exact zero-shadowing Top-K: 256 TGs x 64 pairs x 8 B = 131,072 B <= 151,552 B OFF_WORK.
    if (256 * 64 * 8 > (221184 - 69632)) {
        @compileError("Exact Top-K candidate buffer overflows OFF_WORK");
    }
}

pub const SwaCheckpoint = struct {
    valid: bool = false,
    pos: u32 = 0,
    tag: u8 = 0,
};

pub const TopKAudit = struct {
    matched: u32,
    shadowed_in_old: u32,
    sampled_in_topk: bool,
    max_logit_diff: f32,
};

const TopKPair = extern struct {
    val: f32,
    id: u32,
};

pub const Metal4Engine = struct {
    device: Id,
    queue: Id,
    allocators: [2]Id,
    cmd_bufs: [2]Id,
    arg_tables: [2][gguf.N_LAYERS]Id,
    residency_set: Id,
    eph_residency_set: Id,
    shared_event: Id,

    // Decode (B=1) PSOs
    pso_dec_embed: Id,
    pso_dec_ple_prepare: Id,
    pso_dec_attn_qkv: Id,
    pso_dec_attn_fused: Id,
    pso_dec_attn_gqa_split_swa: Id,
    pso_dec_attn_gqa_split: Id,
    pso_dec_attn_gqa_reduce: Id,
    pso_dec_attn_out: Id,
    pso_dec_post_attn: Id,
    pso_dec_geglu: Id,
    pso_dec_ffn_down: Id,
    pso_dec_post_ffn: Id,
    pso_dec_ple_gate: Id,
    pso_dec_ple_proj: Id,
    pso_dec_post_ple: Id,
    pso_dec_lmhead: Id,
    pso_dec_sample: Id,

    // Ephemeral (B<=256) 2D-Tiled MMA Prefill PSOs
    pso_eph_embed: Id,
    pso_eph_attn_qkv: Id,
    pso_eph_attn_qkvnorm: Id,
    pso_eph_attn_causal_swa: Id,
    pso_eph_attn_causal: Id,
    pso_eph_attn_out: Id,
    pso_eph_post_attn: Id,
    pso_eph_geglu: Id,
    pso_eph_ffn_down: Id,
    pso_eph_post_ffn: Id,
    pso_eph_ple_pg: Id,
    pso_eph_ple_comb: Id,
    pso_eph_ple_proj: Id,
    pso_eph_post_ple: Id,

    gguf_mtl_buf: Id,
    scratch_mtl_buf: Id,
    kv_mtl_buf: Id,

    gguf_ptr: [*]const u8,
    scratch_ptr: [*]align(16) u8,
    ctrl: *KernelCtrl,
    chunk_ctrls: *[2]ChunkCtrl,
    kv_ptr: [*]u16,

    eph_ptr: ?[*]align(16384) u8,
    eph_len: usize,
    eph_buf: Id,
    eph_b_stride: u32,

    event_counter: u64,
    rng_counter: u32,
    max_seq: u32,
    global_kv_halfs: usize,
    kv_bytes: usize,
    conv_total_bytes: usize,

    cached_tokens: [3072]u32,
    cached_len: u32,
    ckpts: [N_CHECKPOINTS]SwaCheckpoint,
    next_ckpt_slot: usize,
    layer_flags: [gguf.N_LAYERS]u32,

    pub fn initInPlace(
        self: *Metal4Engine,
        model: *const gguf.MappedModel,
        max_seq: u32,
    ) !void {
        assert(max_seq > 0);
        assert(model.mapped_size >= model.file_size);

        const dev = m4.MTLCreateSystemDefaultDevice() orelse return error.NoMetalDevice;
        self.device = dev;
        self.max_seq = max_seq;
        self.event_counter = 0;
        self.rng_counter = 0xC0FFEE42;
        self.cached_len = 0;
        self.ckpts = @splat(.{});
        self.next_ckpt_slot = 0;
        self.eph_ptr = null;
        self.eph_len = 0;
        self.eph_buf = null;
        self.eph_b_stride = 0;
        for (0..gguf.N_LAYERS) |il| self.layer_flags[il] = model.layers[il].flags;

        try self.compilePipelines(dev);
        try self.initQueueAndBuffers(dev, model, max_seq);
        try self.initResidencyAndArgTables(dev);
        self.initModelCtrl(model, max_seq);
    }

    fn compilePipelines(self: *Metal4Engine, dev: Id) !void {
        const comp_desc = m4.allocInit("MTL4CompilerDescriptor");
        var ns_err: Id = null;
        const compiler = m4.msg2(
            Id,
            dev,
            "newCompilerWithDescriptor:error:",
            comp_desc,
            &ns_err,
        ) orelse {
            m4.printNsError("MTL4Compiler", ns_err);
            return error.Metal4CompilerFailed;
        };
        defer m4.msg0(void, compiler, "release");
        defer m4.msg0(void, comp_desc, "release");

        const opts = m4.allocInit("MTLCompileOptions");
        defer m4.msg0(void, opts, "release");
        m4.msg1(void, opts, "setLanguageVersion:", m4.MTLLanguageVersion4_0);
        m4.msg1(void, opts, "setMathMode:", m4.MTLMathModeFast);

        const lib_desc = m4.allocInit("MTL4LibraryDescriptor");
        defer m4.msg0(void, lib_desc, "release");
        m4.msg1(void, lib_desc, "setSource:", m4.nsString(RAW_MSL.ptr));
        m4.msg1(void, lib_desc, "setOptions:", opts);

        const lib = m4.msg2(
            Id,
            compiler,
            "newLibraryWithDescriptor:error:",
            lib_desc,
            &ns_err,
        ) orelse {
            m4.printNsError("MSL 4.0 compile", ns_err);
            return error.ShaderCompileFailed;
        };
        defer m4.msg0(void, lib, "release");

        try self.buildDecodePsos(compiler, lib);
        try self.buildPrefillPsos(compiler, lib);
    }

    fn buildDecodePsos(self: *Metal4Engine, compiler: Id, lib: Id) !void {
        self.pso_dec_embed = try m4.buildPso(compiler, lib, "k_dec_embed_prenorm", 320);
        self.pso_dec_ple_prepare = try m4.buildPso(compiler, lib, "k_dec_ple_prepare", 256);
        self.pso_dec_attn_qkv = try m4.buildPso(compiler, lib, "k_dec_attn_qkv", 64);
        self.pso_dec_attn_fused = try m4.buildPso(compiler, lib, "k_dec_attn_fused", 256);
        self.pso_dec_attn_gqa_split_swa =
            try m4.buildPso(compiler, lib, "k_dec_attn_gqa_split_swa", 128);
        self.pso_dec_attn_gqa_split =
            try m4.buildPso(compiler, lib, "k_dec_attn_gqa_split", 128);
        self.pso_dec_attn_gqa_reduce =
            try m4.buildPso(compiler, lib, "k_dec_attn_gqa_reduce", 32);
        self.pso_dec_attn_out = try m4.buildPso(compiler, lib, "k_dec_attn_out", 64);
        self.pso_dec_post_attn =
            try m4.buildPso(compiler, lib, "k_dec_post_attn_prenorm", 320);
        self.pso_dec_geglu = try m4.buildPso(compiler, lib, "k_dec_geglu_gate_up", 64);
        self.pso_dec_ffn_down = try m4.buildPso(compiler, lib, "k_dec_ffn_down", 64);
        self.pso_dec_post_ffn =
            try m4.buildPso(compiler, lib, "k_dec_post_ffn_prescale", 320);
        self.pso_dec_ple_gate = try m4.buildPso(compiler, lib, "k_dec_ple_gate", 64);
        self.pso_dec_ple_proj = try m4.buildPso(compiler, lib, "k_dec_ple_proj", 64);
        self.pso_dec_post_ple =
            try m4.buildPso(compiler, lib, "k_dec_post_ple_prenorm", 320);
        self.pso_dec_lmhead = try m4.buildPso(compiler, lib, "k_dec_q6k_lmhead", 128);
        self.pso_dec_sample = try m4.buildPso(compiler, lib, "k_dec_sample_topk", 256);
    }

    fn buildPrefillPsos(self: *Metal4Engine, compiler: Id, lib: Id) !void {
        self.pso_eph_embed = try m4.buildPso(compiler, lib, "k_eph_embed_prenorm", 320);
        self.pso_eph_attn_qkv = try m4.buildPso(compiler, lib, "k_eph_attn_qkv_mm", 128);
        self.pso_eph_attn_qkvnorm =
            try m4.buildPso(compiler, lib, "k_eph_attn_qkvnorm_rope", 256);
        self.pso_eph_attn_causal_swa =
            try m4.buildPso(compiler, lib, "k_eph_attn_causal_swa", 128);
        self.pso_eph_attn_causal = try m4.buildPso(compiler, lib, "k_eph_attn_causal", 128);
        self.pso_eph_attn_out = try m4.buildPso(compiler, lib, "k_eph_attn_out_mm", 128);
        self.pso_eph_post_attn =
            try m4.buildPso(compiler, lib, "k_eph_post_attn_prenorm", 320);
        self.pso_eph_geglu = try m4.buildPso(compiler, lib, "k_eph_geglu_mm", 128);
        self.pso_eph_ffn_down = try m4.buildPso(compiler, lib, "k_eph_ffn_down_mm", 128);
        self.pso_eph_post_ffn = try m4.buildPso(compiler, lib, "k_eph_post_ffn_res_t", 320);
        self.pso_eph_ple_pg =
            try m4.buildPso(compiler, lib, "k_eph_ple_proj_and_gate_mm", 128);
        self.pso_eph_ple_comb = try m4.buildPso(compiler, lib, "k_eph_ple_combine", 256);
        self.pso_eph_ple_proj = try m4.buildPso(compiler, lib, "k_eph_ple_proj_mm", 128);
        self.pso_eph_post_ple =
            try m4.buildPso(compiler, lib, "k_eph_post_ple_prenorm", 320);
    }

    fn initQueueAndBuffers(
        self: *Metal4Engine,
        dev: Id,
        model: *const gguf.MappedModel,
        max_seq: u32,
    ) !void {
        self.queue = m4.msg0(Id, dev, "newMTL4CommandQueue") orelse
            return error.Metal4QueueFailed;
        self.allocators[0] = m4.msg0(Id, dev, "newCommandAllocator") orelse
            return error.Metal4AllocatorFailed;
        self.allocators[1] = m4.msg0(Id, dev, "newCommandAllocator") orelse
            return error.Metal4AllocatorFailed;
        self.cmd_bufs[0] = m4.msg0(Id, dev, "newCommandBuffer") orelse
            return error.Metal4CmdBufFailed;
        self.cmd_bufs[1] = m4.msg0(Id, dev, "newCommandBuffer") orelse
            return error.Metal4CmdBufFailed;
        self.shared_event = m4.msg0(Id, dev, "newSharedEvent") orelse
            return error.SharedEventFailed;

        self.gguf_ptr = model.mmap_ptr;
        self.gguf_mtl_buf = m4.msg4(
            Id,
            dev,
            "newBufferWithBytesNoCopy:length:options:deallocator:",
            @as(*anyopaque, @ptrCast(@constCast(model.mmap_ptr))),
            model.mapped_size,
            m4.MTLResourceStorageModeShared,
            @as(?*anyopaque, null),
        ) orelse return error.ZeroCopyMmapBufferFailed;

        self.scratch_mtl_buf = m4.msg2(
            Id,
            dev,
            "newBufferWithLength:options:",
            SCRATCH_BYTES,
            m4.MTLResourceStorageModeShared,
        ) orelse return error.ScratchAllocFailed;

        self.global_kv_halfs =
            gguf.N_GLOBAL_KV_LAYERS * 2 * @as(usize, max_seq) * gguf.D_KV_GLOBAL;
        const ckpt_halfs = N_CHECKPOINTS * SWA_CKPT_HALFS;
        const total_kv_halfs = self.global_kv_halfs + SWA_LIVE_HALFS + ckpt_halfs;
        self.kv_bytes = (self.global_kv_halfs + SWA_LIVE_HALFS) * @sizeOf(u16);
        self.conv_total_bytes = ckpt_halfs * @sizeOf(u16);
        self.kv_mtl_buf = m4.msg2(
            Id,
            dev,
            "newBufferWithLength:options:",
            total_kv_halfs * @sizeOf(u16),
            m4.MTLResourceStorageModeShared,
        ) orelse return error.KvAllocFailed;

        const raw_scratch = m4.msg0([*]align(16) u8, self.scratch_mtl_buf, "contents");
        @memset(raw_scratch[0..8192], 0);
        self.scratch_ptr = raw_scratch;
        self.ctrl = @ptrCast(raw_scratch);
        self.chunk_ctrls = @ptrCast(@alignCast(raw_scratch + CHUNK_CTRL_OFFSET));
        for (0..gguf.N_LAYERS) |il| {
            const p: *u32 = @ptrCast(@alignCast(raw_scratch + LAYER_IDS_OFFSET + il * 16));
            p.* = @intCast(il);
        }
        self.kv_ptr = @ptrCast(@alignCast(m4.msg0([*]u8, self.kv_mtl_buf, "contents")));
    }

    fn initResidencyAndArgTables(self: *Metal4Engine, dev: Id) !void {
        var ns_err: Id = null;
        const res_desc = m4.allocInit("MTLResidencySetDescriptor");
        defer m4.msg0(void, res_desc, "release");

        m4.msg1(void, res_desc, "setInitialCapacity:", @as(usize, 4));
        self.residency_set = m4.msg2(
            Id,
            dev,
            "newResidencySetWithDescriptor:error:",
            res_desc,
            &ns_err,
        ) orelse return error.ResidencyFailed;

        m4.msg1(void, res_desc, "setInitialCapacity:", @as(usize, 2));
        self.eph_residency_set = m4.msg2(
            Id,
            dev,
            "newResidencySetWithDescriptor:error:",
            res_desc,
            &ns_err,
        ) orelse return error.ResidencyFailed;

        var allocs = [3]Id{ self.gguf_mtl_buf, self.scratch_mtl_buf, self.kv_mtl_buf };
        m4.msg2(
            void,
            self.residency_set,
            "addAllocations:count:",
            @as(*const [3]Id, &allocs),
            @as(usize, 3),
        );
        m4.msg0(void, self.residency_set, "commit");
        m4.msg1(void, self.queue, "addResidencySet:", self.residency_set);
        m4.msg0(void, self.eph_residency_set, "commit");
        m4.msg1(void, self.queue, "addResidencySet:", self.eph_residency_set);

        const gguf_gpu = m4.msg0(u64, self.gguf_mtl_buf, "gpuAddress");
        const scratch_gpu = m4.msg0(u64, self.scratch_mtl_buf, "gpuAddress");
        const kv_gpu = m4.msg0(u64, self.kv_mtl_buf, "gpuAddress");

        const arg_desc = m4.allocInit("MTL4ArgumentTableDescriptor");
        defer m4.msg0(void, arg_desc, "release");
        m4.msg1(void, arg_desc, "setMaxBufferBindCount:", @as(usize, 7));

        for (0..2) |bank| {
            const ch_gpu = scratch_gpu + CHUNK_CTRL_OFFSET + @as(u64, bank * @sizeOf(ChunkCtrl));
            for (0..gguf.N_LAYERS) |il| {
                const at = m4.msg2(
                    Id,
                    dev,
                    "newArgumentTableWithDescriptor:error:",
                    arg_desc,
                    &ns_err,
                ) orelse return error.ArgTableFailed;
                m4.msg2(void, at, "setAddress:atIndex:", gguf_gpu, @as(usize, 0));
                m4.msg2(void, at, "setAddress:atIndex:", scratch_gpu, @as(usize, 1));
                m4.msg2(void, at, "setAddress:atIndex:", kv_gpu, @as(usize, 2));
                m4.msg2(void, at, "setAddress:atIndex:", scratch_gpu, @as(usize, 3));
                const il_gpu = scratch_gpu + LAYER_IDS_OFFSET + @as(u64, il * 16);
                m4.msg2(void, at, "setAddress:atIndex:", il_gpu, @as(usize, 4));
                m4.msg2(void, at, "setAddress:atIndex:", ch_gpu, @as(usize, 5));
                m4.msg2(void, at, "setAddress:atIndex:", scratch_gpu, @as(usize, 6));
                self.arg_tables[bank][il] = at;
            }
        }
    }

    fn initModelCtrl(
        self: *Metal4Engine,
        model: *const gguf.MappedModel,
        max_seq: u32,
    ) void {
        self.ctrl.max_seq = max_seq;
        self.ctrl.rms_eps = model.rms_eps;
        self.ctrl.final_softcap = model.final_logit_softcap;
        self.ctrl.tok_embd_off32 = model.token_embd_off32;
        self.ctrl.out_norm_off32 = model.output_norm_off32;
        self.ctrl.ple_tok_embd_off32 = model.per_layer_token_embd_off32;
        self.ctrl.ple_model_proj_off32 = model.per_layer_model_proj_off32;
        self.ctrl.ple_proj_norm_off32 = model.per_layer_proj_norm_off32;
        self.ctrl.layers = model.layers;

        for (0..64) |i| {
            const exp_arg: f64 = -@as(f64, @floatFromInt(2 * i)) / 512.0;
            self.ctrl.inv_freq_global[i] =
                @floatCast(std.math.pow(f64, @as(f64, model.rope_base), exp_arg));
        }
        for (0..128) |i| {
            const exp_arg: f64 = -@as(f64, @floatFromInt(2 * i)) / 256.0;
            self.ctrl.inv_freq_swa[i] =
                @floatCast(std.math.pow(f64, @as(f64, model.rope_base_swa), exp_arg));
        }
    }

    pub fn resetCache(self: *Metal4Engine) void {
        self.cached_len = 0;
        self.ckpts = @splat(.{});
        self.next_ckpt_slot = 0;
    }

    pub fn saveConvCheckpoint(self: *Metal4Engine, pos: u32, tag: u8) void {
        assert(pos <= self.max_seq);
        var slot: usize = self.next_ckpt_slot;
        for (0..N_CHECKPOINTS) |i| {
            if (self.ckpts[i].valid and (self.ckpts[i].pos == pos or self.ckpts[i].tag == tag)) {
                slot = i;
                break;
            }
        }
        const replace_slot = !self.ckpts[slot].valid or
            (self.ckpts[slot].pos != pos and self.ckpts[slot].tag != tag);
        if (replace_slot) {
            self.next_ckpt_slot = (slot + 1) % N_CHECKPOINTS;
        }
        self.ckpts[slot] = .{ .valid = true, .pos = pos, .tag = tag };

        const win_len: usize = @min(@as(usize, pos), gguf.SWA_WINDOW);
        if (win_len == 0) return;
        const start_p: usize = @as(usize, pos) - win_len;
        const swa_live_base = self.kv_ptr + self.global_kv_halfs;
        const swa_ckpt_base = swa_live_base + SWA_LIVE_HALFS + slot * SWA_CKPT_HALFS;
        for (0..(gguf.N_SWA_KV_LAYERS * 2)) |plane| {
            const src_plane = swa_live_base + plane * (gguf.SWA_RING_CAP * gguf.D_KV_SWA);
            const dst_plane = swa_ckpt_base + plane * (gguf.SWA_WINDOW * gguf.D_KV_SWA);
            for (0..win_len) |wi| {
                const ring_slot = (start_p + wi) & (gguf.SWA_RING_CAP - 1);
                @memcpy(
                    dst_plane[wi * gguf.D_KV_SWA .. (wi + 1) * gguf.D_KV_SWA],
                    src_plane[ring_slot * gguf.D_KV_SWA .. (ring_slot + 1) * gguf.D_KV_SWA],
                );
            }
        }
    }

    pub fn preparePrefixReuse(self: *Metal4Engine, prompt: []const u32) u32 {
        if (prompt.len == 0) return 0;
        const max_reusable =
            @min(@as(usize, self.cached_len), @min(prompt.len - 1, self.cached_tokens.len));
        var lcp: usize = 0;
        while (lcp + 8 <= max_reusable) : (lcp += 8) {
            const a: @Vector(8, u32) = self.cached_tokens[lcp..][0..8].*;
            const b: @Vector(8, u32) = prompt[lcp..][0..8].*;
            if (!@reduce(.And, a == b)) break;
        }
        while (lcp < max_reusable and self.cached_tokens[lcp] == prompt[lcp]) : (lcp += 1) {}

        const lcp_u32: u32 = @intCast(lcp);
        if (lcp_u32 > 0 and (self.cached_len - lcp_u32) <= (gguf.SWA_RING_CAP - gguf.SWA_WINDOW)) {
            self.cached_len = lcp_u32;
            for (0..N_CHECKPOINTS) |i| {
                if (self.ckpts[i].valid and self.ckpts[i].pos > lcp_u32) {
                    self.ckpts[i].valid = false;
                }
            }
            return lcp_u32;
        }

        var best_pos: u32 = 0;
        var best_slot: ?usize = null;
        for (0..N_CHECKPOINTS) |i| {
            if (self.ckpts[i].valid and self.ckpts[i].pos <= lcp_u32 and
                self.ckpts[i].pos > best_pos)
            {
                best_pos = self.ckpts[i].pos;
                best_slot = i;
            }
            if (self.ckpts[i].valid and self.ckpts[i].pos > lcp_u32) {
                self.ckpts[i].valid = false;
            }
        }
        if (best_slot) |s| {
            self.restoreSwaCheckpoint(s, best_pos);
            self.cached_len = best_pos;
            return best_pos;
        }
        self.cached_len = 0;
        return 0;
    }

    fn restoreSwaCheckpoint(self: *Metal4Engine, slot: usize, best_pos: u32) void {
        assert(slot < N_CHECKPOINTS);
        const win_len: usize = @min(@as(usize, best_pos), gguf.SWA_WINDOW);
        if (win_len == 0) return;
        const start_p: usize = @as(usize, best_pos) - win_len;
        const swa_live_base = self.kv_ptr + self.global_kv_halfs;
        const swa_ckpt_base = swa_live_base + SWA_LIVE_HALFS + slot * SWA_CKPT_HALFS;
        for (0..(gguf.N_SWA_KV_LAYERS * 2)) |plane| {
            const dst_plane = swa_live_base + plane * (gguf.SWA_RING_CAP * gguf.D_KV_SWA);
            const src_plane = swa_ckpt_base + plane * (gguf.SWA_WINDOW * gguf.D_KV_SWA);
            for (0..win_len) |wi| {
                const ring_slot = (start_p + wi) & (gguf.SWA_RING_CAP - 1);
                @memcpy(
                    dst_plane[ring_slot * gguf.D_KV_SWA .. (ring_slot + 1) * gguf.D_KV_SWA],
                    src_plane[wi * gguf.D_KV_SWA .. (wi + 1) * gguf.D_KV_SWA],
                );
            }
        }
    }

    pub fn recordToken(self: *Metal4Engine, pos: u32, tok: u32) void {
        assert(pos < self.max_seq);
        assert(tok < gguf.N_VOCAB_TOTAL);
        if (pos < self.cached_tokens.len) {
            self.cached_tokens[pos] = tok;
        }
        self.cached_len = pos + 1;
    }

    fn populateSamplingCtrl(
        self: *Metal4Engine,
        pos: u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) void {
        assert(repeat_penalty > 0.0);
        self.ctrl.temp = temp;
        self.ctrl.top_k = if (top_k == 0) 64 else @min(top_k, 64);
        self.ctrl.repeat_penalty = repeat_penalty;
        self.rng_counter +%= 0x9E3779B9;
        self.ctrl.rng_seed = self.rng_counter ^ pos;

        const tracked_hist: usize = @min(@as(usize, self.cached_len), self.cached_tokens.len);
        const n_rec: usize = @min(tracked_hist, 64);
        self.ctrl.n_recent = @intCast(n_rec);
        const start_hist = tracked_hist - n_rec;
        for (0..n_rec) |ri| {
            self.ctrl.recent_tokens[ri] = self.cached_tokens[start_hist + ri];
        }
    }

    /// Map page-aligned anonymous unified memory ONLY during multi-token prefill.
    pub fn acquireEphemeralScratch(self: *Metal4Engine, total_uncached: usize) bool {
        assert(total_uncached > 0);
        if (self.eph_buf != null) self.releaseEphemeralScratch();
        const b_cap: usize = @min((total_uncached + 31) & ~@as(usize, 31), EPH_MAX_B);
        const raw_bytes: usize = 4096 + b_cap * 45056;
        const map_bytes: usize = (raw_bytes + 16383) & ~@as(usize, 16383);

        const raw = c.mmap(
            null,
            map_bytes,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        if (raw == c.MAP_FAILED) return false;
        const aligned_ptr: [*]align(16384) u8 = @ptrCast(@alignCast(raw));

        const buf = m4.msg4(
            Id,
            self.device,
            "newBufferWithBytesNoCopy:length:options:deallocator:",
            @as(*anyopaque, @ptrCast(aligned_ptr)),
            map_bytes,
            m4.MTLResourceStorageModeShared,
            @as(?*anyopaque, null),
        ) orelse {
            const rc = c.munmap(@alignCast(raw), map_bytes);
            assert(rc == 0);
            return false;
        };

        var one = [1]Id{buf};
        m4.msg2(
            void,
            self.eph_residency_set,
            "addAllocations:count:",
            @as(*const [1]Id, &one),
            @as(usize, 1),
        );
        m4.msg0(void, self.eph_residency_set, "commit");
        m4.msg0(void, self.eph_residency_set, "requestResidency");

        const eph_gpu = m4.msg0(u64, buf, "gpuAddress");
        for (0..2) |bank| {
            for (0..gguf.N_LAYERS) |il| {
                m4.msg2(
                    void,
                    self.arg_tables[bank][il],
                    "setAddress:atIndex:",
                    eph_gpu,
                    @as(usize, 6),
                );
            }
        }

        self.eph_ptr = aligned_ptr;
        self.eph_len = map_bytes;
        self.eph_buf = buf;
        self.eph_b_stride = @intCast(b_cap);
        return true;
    }

    pub fn releaseEphemeralScratch(self: *Metal4Engine) void {
        if (self.eph_buf) |buf| {
            const scratch_gpu = m4.msg0(u64, self.scratch_mtl_buf, "gpuAddress");
            for (0..2) |bank| {
                for (0..gguf.N_LAYERS) |il| {
                    m4.msg2(
                        void,
                        self.arg_tables[bank][il],
                        "setAddress:atIndex:",
                        scratch_gpu,
                        @as(usize, 6),
                    );
                }
            }
            var one = [1]Id{buf};
            m4.msg2(
                void,
                self.eph_residency_set,
                "removeAllocations:count:",
                @as(*const [1]Id, &one),
                @as(usize, 1),
            );
            m4.msg0(void, self.eph_residency_set, "commit");
            _ = m4.msg1(usize, buf, "setPurgeableState:", m4.MTLPurgeableStateEmpty);
            m4.msg0(void, buf, "release");
            if (self.eph_ptr) |ptr| {
                const rc = c.munmap(@ptrCast(ptr), self.eph_len);
                assert(rc == 0);
            }
            self.eph_buf = null;
            self.eph_ptr = null;
            self.eph_len = 0;
            self.eph_b_stride = 0;
        }
    }

    fn submitEphPrefillAsync(
        self: *Metal4Engine,
        slot: usize,
        batch_len: usize,
        do_sample: bool,
    ) u64 {
        assert(slot < 2);
        assert(batch_len > 0);
        assert(batch_len <= @as(usize, self.eph_b_stride));

        const nt32 = (batch_len + 31) / 32;
        m4.msg0(void, self.allocators[slot], "reset");
        m4.msg1(
            void,
            self.cmd_bufs[slot],
            "beginCommandBufferWithAllocator:",
            self.allocators[slot],
        );
        const enc = m4.msg0(Id, self.cmd_bufs[slot], "computeCommandEncoder");
        m4.msg3(
            void,
            enc,
            "barrierAfterQueueStages:beforeStages:visibilityOptions:",
            m4.MTLStageDispatch,
            m4.MTLStageDispatch,
            m4.MTL4VisibilityOptionDevice | m4.MTL4VisibilityOptionResourceAlias,
        );

        m4.encDispatch(enc, self.pso_eph_embed, self.arg_tables[slot][0], batch_len, 320);
        m4.encBarrier(enc);

        for (0..gguf.N_LAYERS) |il| {
            self.encodeEphLayer(enc, slot, il, batch_len, nt32, do_sample);
        }

        if (do_sample) {
            m4.encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[0][0], 256, 128);
            m4.encBarrier(enc);
            m4.encDispatch(enc, self.pso_dec_sample, self.arg_tables[0][0], 1, 256);
        }

        m4.msg0(void, enc, "endEncoding");
        m4.msg0(void, self.cmd_bufs[slot], "endCommandBuffer");
        return self.commitAndSignal(slot);
    }

    fn encodeEphLayer(
        self: *Metal4Engine,
        enc: Id,
        slot: usize,
        il: usize,
        batch_len: usize,
        nt32: usize,
        do_sample: bool,
    ) void {
        const at = self.arg_tables[slot][il];
        const fl = self.layer_flags[il];
        const is_global = (fl & gguf.FLAG_GLOBAL) != 0;
        const is_shared = (fl & gguf.FLAG_SHARED_KV) != 0;
        const qkv_tgs: usize = if (is_global)
            (if (is_shared) 64 else 96)
        else
            (if (is_shared) 32 else 48);

        m4.encDispatch2D(enc, self.pso_eph_attn_qkv, at, qkv_tgs, nt32, 128);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_eph_attn_qkvnorm, at, batch_len, 256);
        m4.encBarrier(enc);
        const attn_pso = if (is_global) self.pso_eph_attn_causal else self.pso_eph_attn_causal_swa;
        m4.encDispatch(enc, attn_pso, at, ((batch_len + 3) / 4) * 2, 128);
        m4.encBarrier(enc);
        m4.encDispatch2D(enc, self.pso_eph_attn_out, at, 40, nt32, 128);
        m4.encBarrier(enc);

        m4.encDispatch(enc, self.pso_eph_post_attn, at, batch_len, 320);
        m4.encBarrier(enc);
        m4.encDispatch2D(enc, self.pso_eph_geglu, at, 320, nt32, 128);
        m4.encBarrier(enc);
        m4.encDispatch2D(enc, self.pso_eph_ffn_down, at, 40, nt32, 128);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_eph_post_ffn, at, batch_len, 320);
        m4.encBarrier(enc);

        m4.encDispatch2D(enc, self.pso_eph_ple_pg, at, 12, nt32, 128);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_eph_ple_comb, at, batch_len, 256);
        m4.encBarrier(enc);
        m4.encDispatch2D(enc, self.pso_eph_ple_proj, at, 40, nt32, 128);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_eph_post_ple, at, batch_len, 320);
        if (il + 1 < gguf.N_LAYERS or do_sample) {
            m4.encBarrier(enc);
        }
    }

    fn commitAndSignal(self: *Metal4Engine, slot: usize) u64 {
        assert(slot < 2);
        var bufs = [1]Id{self.cmd_bufs[slot]};
        m4.msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));
        self.event_counter += 1;
        const target_val = self.event_counter;
        m4.msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    pub fn prefillEphAsync(
        self: *Metal4Engine,
        slot: usize,
        base_pos: u32,
        toks: []const u32,
    ) u64 {
        assert(slot < 2);
        assert(self.eph_ptr != null);
        assert(toks.len >= 1);
        assert(toks.len <= @as(usize, self.eph_b_stride));

        const dst_toks: [*]u32 = @ptrCast(@alignCast(self.eph_ptr.? + slot * 1024));
        for (0..toks.len) |i| {
            dst_toks[i] = toks[i];
            self.recordToken(base_pos + @as(u32, @intCast(i)), toks[i]);
        }
        self.chunk_ctrls[slot].base_pos = base_pos;
        self.chunk_ctrls[slot].batch_len = @intCast(toks.len);
        self.chunk_ctrls[slot].sample_last = 0;
        self.chunk_ctrls[slot].eph_info = self.eph_b_stride | (@as(u32, @intCast(slot)) << 16);
        return self.submitEphPrefillAsync(slot, toks.len, false);
    }

    pub fn prefillEphSampleSlot(
        self: *Metal4Engine,
        slot: usize,
        base_pos: u32,
        toks: []const u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u32 {
        assert(slot < 2);
        assert(self.eph_ptr != null);
        assert(toks.len >= 1);
        assert(toks.len <= @as(usize, self.eph_b_stride));

        const dst_toks: [*]u32 = @ptrCast(@alignCast(self.eph_ptr.? + slot * 1024));
        for (0..toks.len) |i| {
            dst_toks[i] = toks[i];
            self.recordToken(base_pos + @as(u32, @intCast(i)), toks[i]);
        }
        self.chunk_ctrls[slot].base_pos = base_pos;
        self.chunk_ctrls[slot].batch_len = @intCast(toks.len);
        self.chunk_ctrls[slot].sample_last = 1;
        self.chunk_ctrls[slot].eph_info = self.eph_b_stride | (@as(u32, @intCast(slot)) << 16);
        self.populateSamplingCtrl(
            base_pos + @as(u32, @intCast(toks.len - 1)),
            temp,
            top_k,
            repeat_penalty,
        );

        const ev = self.submitEphPrefillAsync(slot, toks.len, true);
        self.waitEvent(ev);
        const out_tok = self.ctrl.out_token;
        assert(out_tok < gguf.N_VOCAB_TOTAL);
        return out_tok;
    }

    pub fn prefillMultiAsync(
        self: *Metal4Engine,
        _: usize,
        bases: []const u32,
        slices: []const []const u32,
    ) u64 {
        assert(bases.len == slices.len);
        for (0..slices.len) |ci| {
            for (0..slices[ci].len) |i| {
                _ = self.decodeStep(
                    bases[ci] + @as(u32, @intCast(i)),
                    slices[ci][i],
                    0.0,
                    1,
                    1.0,
                );
            }
        }
        return self.event_counter;
    }

    pub fn prefillMultiSampleSlot(
        self: *Metal4Engine,
        _: usize,
        bases: []const u32,
        slices: []const []const u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u32 {
        assert(bases.len == slices.len);
        var tok: u32 = 0;
        for (0..slices.len) |ci| {
            for (0..slices[ci].len) |i| {
                tok = self.decodeStep(
                    bases[ci] + @as(u32, @intCast(i)),
                    slices[ci][i],
                    temp,
                    top_k,
                    repeat_penalty,
                );
            }
        }
        return tok;
    }

    pub fn waitEvent(self: *Metal4Engine, target_val: u64) void {
        if (target_val == 0) return;
        assert(target_val <= self.event_counter);
        const signaled = m4.msg2(
            i8,
            self.shared_event,
            "waitUntilSignaledValue:timeoutMS:",
            target_val,
            @as(u64, 30000),
        );
        assert(signaled != 0);
    }

    /// Pre-encode all 42 layers + PLE + LM-Head + Sampler into `cmd_bufs[slot]`.
    pub fn preEncodeDecode(self: *Metal4Engine, slot: usize, pos: u32) void {
        assert(slot < 2);
        assert(pos < self.max_seq);

        m4.msg0(void, self.allocators[slot], "reset");
        m4.msg1(
            void,
            self.cmd_bufs[slot],
            "beginCommandBufferWithAllocator:",
            self.allocators[slot],
        );
        const enc = m4.msg0(Id, self.cmd_bufs[slot], "computeCommandEncoder");
        m4.msg3(
            void,
            enc,
            "barrierAfterQueueStages:beforeStages:visibilityOptions:",
            m4.MTLStageDispatch,
            m4.MTLStageDispatch,
            m4.MTL4VisibilityOptionDevice | m4.MTL4VisibilityOptionResourceAlias,
        );

        m4.encDispatch(enc, self.pso_dec_embed, self.arg_tables[0][0], 1, 320);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_ple_prepare, self.arg_tables[0][0], gguf.N_LAYERS, 256);
        m4.encBarrier(enc);

        for (0..gguf.N_LAYERS) |il| {
            self.encodeDecLayer(enc, il, pos);
        }

        m4.encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[0][0], 256, 128);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_sample, self.arg_tables[0][0], 1, 256);

        m4.msg0(void, enc, "endEncoding");
        m4.msg0(void, self.cmd_bufs[slot], "endCommandBuffer");
    }

    fn encodeDecLayer(self: *Metal4Engine, enc: Id, il: usize, pos: u32) void {
        const at = self.arg_tables[0][il];
        const fl = self.layer_flags[il];
        const is_global = (fl & gguf.FLAG_GLOBAL) != 0;
        const is_shared = (fl & gguf.FLAG_SHARED_KV) != 0;
        const qkv_tgs: usize = if (is_global)
            (if (is_shared) 512 else 768)
        else
            (if (is_shared) 256 else 384);

        m4.encDispatch(enc, self.pso_dec_attn_qkv, at, qkv_tgs, 64);
        m4.encBarrier(enc);

        if (pos >= 96) {
            const split_pso =
                if (is_global) self.pso_dec_attn_gqa_split else self.pso_dec_attn_gqa_split_swa;
            m4.encDispatch(enc, split_pso, at, 16, 128);
            m4.encBarrier(enc);
            m4.encDispatch(enc, self.pso_dec_attn_gqa_reduce, at, 8, 32);
            m4.encBarrier(enc);
        } else {
            m4.encDispatch(enc, self.pso_dec_attn_fused, at, 8, 256);
            m4.encBarrier(enc);
        }

        m4.encDispatch(enc, self.pso_dec_attn_out, at, 320, 64);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_post_attn, at, 1, 320);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_geglu, at, 1280, 64);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_ffn_down, at, 160, 64);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_post_ffn, at, 1, 320);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_ple_gate, at, 64, 64);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_ple_proj, at, 160, 64);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_post_ple, at, 1, 320);
        m4.encBarrier(enc);
    }

    pub fn submitPreEncodedDecode(
        self: *Metal4Engine,
        slot: usize,
        pos: u32,
        token_id: u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u64 {
        assert(slot < 2);
        assert(pos < self.max_seq);
        assert(token_id < gguf.N_VOCAB_TOTAL);

        // Prefault this token's PLE embedding row (8,820 B = 1-2 OS pages) before GPU submit.
        const ple_off: usize =
            (@as(usize, self.ctrl.ple_tok_embd_off32) << 5) + @as(usize, token_id) * 8820;
        const p0: *const volatile u8 = @ptrCast(self.gguf_ptr + ple_off);
        const p1: *const volatile u8 = @ptrCast(self.gguf_ptr + ple_off + 8819);
        _ = p0.*;
        _ = p1.*;

        self.recordToken(pos, token_id);
        self.ctrl.token_ids[0] = token_id;
        self.ctrl.base_pos = pos;
        self.ctrl.batch_len = 1;
        self.ctrl.sample_last = 1;
        self.populateSamplingCtrl(pos, temp, top_k, repeat_penalty);
        return self.commitAndSignal(slot);
    }

    pub fn waitDecode(self: *Metal4Engine, target_val: u64) u32 {
        assert(target_val > 0);
        self.waitEvent(target_val);
        const out_tok = self.ctrl.out_token;
        assert(out_tok < gguf.N_VOCAB_TOTAL);
        return out_tok;
    }

    pub fn decodeStep(
        self: *Metal4Engine,
        pos: u32,
        token_id: u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u32 {
        self.preEncodeDecode(0, pos);
        const ev = self.submitPreEncodedDecode(0, pos, token_id, temp, top_k, repeat_penalty);
        return self.waitDecode(ev);
    }

    /// Brute-force CPU ground-truth audit of the last `temp > 0, top_k = K` LM-head Top-K.
    pub fn auditLastTopK(self: *const Metal4Engine, k_req: u32) TopKAudit {
        const k: usize = @min(@max(@as(usize, k_req), 1), 64);
        var gpu_top: [64]TopKPair = @splat(.{ .val = -1e30, .id = 0 });
        var cpu_top: [64]TopKPair = @splat(.{ .val = -1e30, .id = 0 });

        self.reduceGpuTopK(k, &gpu_top);
        self.computeCpuTopK(k, &cpu_top);

        var matched: u32 = 0;
        var max_diff: f32 = 0.0;
        var sampled_in = false;
        const sampled = self.ctrl.out_token;
        for (0..k) |i| {
            if (cpu_top[i].id == sampled) sampled_in = true;
            for (0..k) |j| {
                if (gpu_top[j].id == cpu_top[i].id) {
                    matched += 1;
                    const diff = @abs(gpu_top[j].val - cpu_top[i].val);
                    if (diff > max_diff) max_diff = diff;
                    break;
                }
            }
        }
        var shadowed: u32 = 0;
        for (0..k) |i| {
            const sg_i = (cpu_top[i].id >> 2) & 1023;
            for (0..i) |prev| {
                if (((cpu_top[prev].id >> 2) & 1023) == sg_i) {
                    shadowed += 1;
                    break;
                }
            }
        }
        return .{
            .matched = matched,
            .shadowed_in_old = shadowed,
            .sampled_in_topk = sampled_in,
            .max_logit_diff = max_diff,
        };
    }

    fn reduceGpuTopK(self: *const Metal4Engine, k: usize, out: *[64]TopKPair) void {
        const cands: [*]const TopKPair = @ptrCast(@alignCast(self.scratch_ptr + 69632));
        for (0..(256 * k)) |ci| {
            insertTopKDesc(out, k, cands[ci]);
        }
    }

    fn computeCpuTopK(self: *const Metal4Engine, k: usize, out: *[64]TopKPair) void {
        const sx_h: [*]const f16 = @ptrCast(@alignCast(self.scratch_ptr + 221184));
        var sx_f: [gguf.D_MODEL]f32 = undefined;
        for (0..gguf.D_MODEL) |d| sx_f[d] = @floatCast(sx_h[d]);

        const emb_base = self.gguf_ptr + (@as(usize, self.ctrl.tok_embd_off32) << 5);
        const softcap = self.ctrl.final_softcap;
        const inv_cap: f32 = if (softcap > 0.0) 1.0 / softcap else 0.0;

        for (0..gguf.N_VOCAB_TOTAL) |vid| {
            var acc = dotQ6KRow(emb_base + vid * 2100, &sx_f);
            if (inv_cap > 0.0) acc = softcap * std.math.tanh(acc * inv_cap);
            insertTopKDesc(out, k, .{ .val = acc, .id = @intCast(vid) });
        }
    }
};

fn insertTopKDesc(top: *[64]TopKPair, k: usize, p: TopKPair) void {
    if (p.val <= top[k - 1].val) return;
    var ins: usize = k - 1;
    while (ins > 0 and p.val > top[ins - 1].val) : (ins -= 1) {
        top[ins] = top[ins - 1];
    }
    top[ins] = p;
}

fn dotQ6KRow(row: [*]const u8, sx_f: *const [gguf.D_MODEL]f32) f32 {
    var acc: f32 = 0.0;
    for (0..10) |sb| {
        const blk = row + sb * 210;
        const ql = blk[0..128];
        const qh = blk[128..192];
        const sc: [*]const i8 = @ptrCast(blk + 192);
        const d_bits: u16 = @as(u16, blk[208]) | (@as(u16, blk[209]) << 8);
        const d_val: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
        var sb_sum: f32 = 0.0;
        for (0..2) |half_idx| {
            const x_base = sb * 256 + half_idx * 128;
            const ql_h = ql[half_idx * 64 ..];
            const qh_h = qh[half_idx * 32 ..];
            const sc_h = sc + half_idx * 8;
            for (0..32) |l| {
                const is_idx = l >> 4;
                const q1: i32 =
                    @as(i32, @intCast((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4))) - 32;
                const q2: i32 =
                    @as(i32, @intCast((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4))) - 32;
                const q3: i32 =
                    @as(i32, @intCast((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4))) - 32;
                const q4: i32 =
                    @as(i32, @intCast((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4))) - 32;
                sb_sum += @as(f32, @floatFromInt(sc_h[is_idx + 0])) *
                    @as(f32, @floatFromInt(q1)) * sx_f[x_base + l + 0];
                sb_sum += @as(f32, @floatFromInt(sc_h[is_idx + 2])) *
                    @as(f32, @floatFromInt(q2)) * sx_f[x_base + l + 32];
                sb_sum += @as(f32, @floatFromInt(sc_h[is_idx + 4])) *
                    @as(f32, @floatFromInt(q3)) * sx_f[x_base + l + 64];
                sb_sum += @as(f32, @floatFromInt(sc_h[is_idx + 6])) *
                    @as(f32, @floatFromInt(q4)) * sx_f[x_base + l + 96];
            }
        }
        acc += d_val * sb_sum;
    }
    return acc;
}
