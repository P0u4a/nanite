const std = @import("std");
const Prefix = @import("prefix").Prefix;
const c = std.c;
const gguf = @import("gguf.zig");
const m4 = @import("metal4_common");

const arena = m4.arena;

const Id = m4.Id;
const MTLCreateSystemDefaultDevice = m4.MTLCreateSystemDefaultDevice;
const MTLResourceStorageModeShared = m4.MTLResourceStorageModeShared;
const MTLPurgeableStateEmpty = m4.MTLPurgeableStateEmpty;
const MTLLanguageVersion4_0 = m4.MTLLanguageVersion4_0;
const MTLMathModeFast = m4.MTLMathModeFast;
const MTLStageDispatch = m4.MTLStageDispatch;
const MTL4VisibilityOptionDevice = m4.MTL4VisibilityOptionDevice;
const MTL4VisibilityOptionResourceAlias = m4.MTL4VisibilityOptionResourceAlias;
const assert = m4.assert;
const msg0 = m4.msg0;
const msg1 = m4.msg1;
const msg2 = m4.msg2;
const msg3 = m4.msg3;
const msg4 = m4.msg4;
const nsString = m4.nsString;
const allocInit = m4.allocInit;
const buildPso = m4.buildPso;
const encDispatch = m4.encDispatch;
const encDispatch2D = m4.encDispatch2D;
const encBarrier = m4.encBarrier;
const printNsError = m4.printNsError;

pub const PREFILL_MAX_B: usize = 32;
pub const EPH_MAX_B: usize = 256;
pub const EPH_THRESHOLD_B: usize = 64;
pub const MAX_CHUNKS_PER_CB: usize = 5;

// Recurrent ShortConv State Size: 13 layers x 6 taps x 2048 floats = 638,976 B (624 KB)
pub const CONV_STATE_FLOATS: usize = gguf.N_CONV_LAYERS * gguf.CONV_STATE_LEN * gguf.D_MODEL;
pub const CONV_STATE_BYTES: usize = CONV_STATE_FLOATS * @sizeOf(f32);
pub const N_CONV_CHECKPOINTS: usize = 4;

// Ring-Buffered SWA KV Cache: 5 layers x 2(K,V) x 512 ring slots x 512 dims (FP16) = 5.00 MiB (+ 4 x 2.50 MiB checkpoints)
pub const D_KV: usize = gguf.N_HEAD_KV * gguf.HEAD_DIM;
pub const SWA_LIVE_HALFS: usize = gguf.N_SWA_LAYERS * 2 * gguf.SWA_RING_CAP * D_KV;
pub const SWA_CKPT_HALFS: usize = gguf.N_SWA_LAYERS * 2 * gguf.SWA_WINDOW * D_KV;

pub const KernelCtrl = extern struct {
    token_ids: [4]u32,
    base_pos: u32,
    batch_len: u32,
    max_seq: u32,
    top_k: u32,
    temp: f32,
    repeat_penalty: f32,
    rms_eps: f32,
    rng_seed: u32,
    n_recent: u32,
    sample_last: u32,
    out_token: u32,
    tok_embd_off: u32,
    out_norm_off: u32,
    _pad0: u32,
    recent_tokens: [64]u32,
    inv_freq_global: [32]f32,
    inv_freq_swa: [64]f32,
    layers: [gguf.N_LAYERS]gguf.LayerDesc,
};

pub const ChunkCtrl = extern struct {
    token_ids: [32]u32,
    base_pos: u32,
    batch_len: u32,
    sample_last: u32,
    eph_info: u32 = 0,
};

const control = arena.control(@sizeOf(KernelCtrl), gguf.N_LAYERS, MAX_CHUNKS_PER_CB, @sizeOf(ChunkCtrl), 16, 4096);
const LAYER_IDS_OFFSET = control.offsets[1];
const CHUNK_CTRL_OFFSET = control.offsets[2];
const half_row = gguf.D_MODEL * @sizeOf(f16);
const batch_plane = PREFILL_MAX_B * half_row;
const layer_work = 2 * batch_plane; // two static prefill planes; also contains Q8_0 FFN intermediate
// Phase 0: decode and static-prefill layer work. Phase 1: LM head + sampler.
const work = arena.plan(&.{
    .{ .bytes = layer_work, .first = 0, .last = 0 },
    .{ .bytes = arena.candidate_bytes, .first = 1, .last = 1 },
    .{ .bytes = half_row, .first = 1, .last = 1, .floor = layer_work - 8192 },
}, 4096);
const scratch = arena.plan(&.{
    .{ .bytes = control.bytes },
    .{ .bytes = batch_plane },
    .{ .bytes = batch_plane },
    .{ .bytes = work.bytes },
}, 4096);
pub const SCRATCH_BYTES = scratch.bytes;
const sxh = scratch.offsets[3] + work.offsets[2];
const eph = arena.plan(&.{
    .{ .bytes = half_row }, // residual
    .{ .bytes = half_row }, // norm / attention
    .{ .bytes = @max(3 * half_row, gguf.D_FFN * @sizeOf(f16)) },
    .{ .bytes = half_row }, // FFN output
}, 16);
const RAW_MSL: [:0]const u8 = arena.msl(.{
    .OFF_RES = scratch.offsets[1],
    .OFF_NORM = scratch.offsets[2],
    .OFF_WORK = scratch.offsets[3],
    .OFF_LM_SXH = sxh,
    .STATIC_CONV_PLANE = batch_plane,
    .EPH_HEADER = arena.eph_header,
    .EPH_TOKEN_SLOT = arena.eph_token_slot,
    .EPH_RES = eph.offsets[0],
    .EPH_NORM = eph.offsets[1],
    .EPH_WORK = eph.offsets[2],
    .EPH_FF = eph.offsets[3],
}) ++ @embedFile("kernels.metal");

comptime {
    if (@sizeOf(KernelCtrl) != 2248 or @sizeOf(ChunkCtrl) != 144) @compileError("Metal control ABI size changed");
    if (EPH_MAX_B * @sizeOf(u32) != arena.eph_token_slot) @compileError("ephemeral token bank size mismatch");
    if (PREFILL_MAX_B * (gguf.D_FFN / 32) * 34 > layer_work) @compileError("Q8_0 FFN exceeds LFM layer scratch");
    if (LAYER_IDS_OFFSET != 2256 or CHUNK_CTRL_OFFSET != 2640 or !std.mem.eql(usize, &scratch.offsets, &.{ 0, 4096, 135168, 266240 }) or
        sxh != 520192 or SCRATCH_BYTES != 528384 or !std.mem.eql(usize, &eph.offsets, &.{ 0, 4096, 8192, 23552 }) or eph.bytes != 27648)
        @compileError("LFM arena changed: audit the dispatch lifetimes and rerun performance tests");
}

pub const ConvCheckpoint = struct {
    digest: [16]u8 = undefined,
    valid: bool = false,
    pos: u32 = 0,
    tag: u8 = 0, // 1=system_end, 2=think_start, 3=turn_end
};

/// Native Metal 4 Single-Command-Buffer Fused Pipeline Engine
pub const Metal4Engine = struct {
    device: Id,
    queue: Id,
    allocators: [2]Id,
    cmd_bufs: [2]Id,
    arg_tables: [2][MAX_CHUNKS_PER_CB][gguf.N_LAYERS]Id,
    residency_set: Id,
    shared_event: Id,

    // Decode (B=1) Zero-SRAM 8-Row Shift-Free PSOs
    pso_dec_embed: Id,
    pso_dec_sc_in: Id,
    pso_dec_sc_state: Id,
    pso_dec_lin_out: Id,
    pso_dec_attn_qkvg: Id,
    pso_dec_attn_fused: Id,
    pso_dec_attn_gqa_split: Id,
    pso_dec_attn_gqa_reduce: Id,
    pso_dec_post_attn: Id,
    pso_dec_swiglu: Id,
    pso_dec_ffn_down: Id,
    pso_dec_post_ffn: Id,
    pso_dec_lmhead: Id,
    pso_dec_sample: Id,

    // Prefill (B<=32) Static 516 KiB MMA PSOs
    pso_pre_embed: Id,
    pso_pre_sc_in: Id,
    pso_pre_sc_state: Id,
    pso_pre_lin_out: Id,
    pso_pre_attn_qkvg: Id,
    pso_pre_attn_qknorm: Id,
    pso_pre_attn_short: Id,
    pso_pre_attn_causal: Id,
    pso_pre_post_attn: Id,
    pso_pre_swiglu: Id,
    pso_pre_ffn_down: Id,
    pso_pre_post_ffn: Id,

    // Ephemeral (B<=256) 2D-Tiled Long-Prefill PSOs
    pso_eph_embed: Id,
    pso_eph_sc_in: Id,
    pso_eph_sc_state: Id,
    pso_eph_lin_out: Id,
    pso_eph_attn_qkvg: Id,
    pso_eph_attn_qknorm: Id,
    pso_eph_attn_causal: Id,
    pso_eph_post_attn: Id,
    pso_eph_swiglu: Id,
    pso_eph_ffn_down: Id,
    pso_eph_post_ffn: Id,

    gguf_mtl_buf: Id,
    gguf_ptr: [*]const u8,
    scratch_mtl_buf: Id,
    kv_mtl_buf: Id,
    conv_mtl_buf: Id,

    scratch_ptr: [*]align(16) u8,
    ctrl: *KernelCtrl,
    chunk_ctrls: *[2][MAX_CHUNKS_PER_CB]ChunkCtrl,
    kv_ptr: [*]u16,
    conv_ptr: [*]f32,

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

    prefix: Prefix,
    ckpts: [N_CONV_CHECKPOINTS]ConvCheckpoint,
    next_ckpt_slot: usize,
    layer_kinds: [gguf.N_LAYERS]u32,

    pub fn initInPlace(self: *Metal4Engine, model: *const gguf.MappedModel, max_seq: u32) !void {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        const dev = MTLCreateSystemDefaultDevice() orelse return error.NoMetalDevice;
        self.device = dev;
        self.max_seq = max_seq;
        self.event_counter = 0;
        self.rng_counter = 0xC0FFEE42;
        self.prefix.len = 0;
        self.ckpts = @splat(.{});
        self.next_ckpt_slot = 0;
        self.eph_ptr = null;
        self.eph_len = 0;
        self.eph_buf = null;
        self.eph_b_stride = 0;
        for (0..gguf.N_LAYERS) |il| self.layer_kinds[il] = model.layers[il].kind;

        // Metal 4 Compiler + MSL 4.0 Fused Kernels Compilation (releasing temporary compiler AST/IR heap once built)
        const comp_desc = allocInit("MTL4CompilerDescriptor");
        var ns_err: Id = null;
        const compiler = msg2(Id, dev, "newCompilerWithDescriptor:error:", comp_desc, &ns_err) orelse {
            printNsError("MTL4Compiler", ns_err);
            return error.Metal4CompilerFailed;
        };

        const opts = allocInit("MTLCompileOptions");
        msg1(void, opts, "setLanguageVersion:", MTLLanguageVersion4_0);
        msg1(void, opts, "setMathMode:", MTLMathModeFast);

        const lib_desc = allocInit("MTL4LibraryDescriptor");
        msg1(void, lib_desc, "setSource:", nsString(RAW_MSL.ptr));
        msg1(void, lib_desc, "setOptions:", opts);

        const lib = msg2(Id, compiler, "newLibraryWithDescriptor:error:", lib_desc, &ns_err) orelse {
            printNsError("MSL 4.0 compile", ns_err);
            return error.ShaderCompileFailed;
        };

        self.pso_dec_embed = try buildPso(compiler, lib, "k_dec_embed_prenorm", 256);
        self.pso_dec_sc_in = try buildPso(compiler, lib, "k_dec_shortconv_in", 64);
        self.pso_dec_sc_state = try buildPso(compiler, lib, "k_dec_shortconv_state", 64);
        self.pso_dec_lin_out = try buildPso(compiler, lib, "k_dec_linear_out", 64);
        self.pso_dec_attn_qkvg = try buildPso(compiler, lib, "k_dec_attn_qkvg", 64);
        self.pso_dec_attn_fused = try buildPso(compiler, lib, "k_dec_attn_fused", 256);
        self.pso_dec_attn_gqa_split = try buildPso(compiler, lib, "k_dec_attn_gqa_split", 128);
        self.pso_dec_attn_gqa_reduce = try buildPso(compiler, lib, "k_dec_attn_gqa_reduce", 256);
        self.pso_dec_post_attn = try buildPso(compiler, lib, "k_dec_post_attn_prenorm", 256);
        self.pso_dec_swiglu = try buildPso(compiler, lib, "k_dec_swiglu_gate_up", 64);
        self.pso_dec_ffn_down = try buildPso(compiler, lib, "k_dec_ffn_down", 64);
        self.pso_dec_post_ffn = try buildPso(compiler, lib, "k_dec_post_ffn_prenorm", 256);
        self.pso_dec_lmhead = try buildPso(compiler, lib, "k_dec_q6k_lmhead", 128);
        self.pso_dec_sample = try buildPso(compiler, lib, "k_dec_sample_topk", 256);

        self.pso_pre_embed = try buildPso(compiler, lib, "k_pre_embed_prenorm", 256);
        self.pso_pre_sc_in = try buildPso(compiler, lib, "k_pre_shortconv_in_mm", 128);
        self.pso_pre_sc_state = self.pso_pre_sc_in; // Fused directly into k_pre_shortconv_in_mm!
        self.pso_pre_lin_out = try buildPso(compiler, lib, "k_pre_linear_out_mm", 128);
        self.pso_pre_attn_qkvg = try buildPso(compiler, lib, "k_pre_attn_qkvg_mm", 128);
        self.pso_pre_attn_qknorm = try buildPso(compiler, lib, "k_pre_attn_qknorm_rope_kv", 256);
        self.pso_pre_attn_short = try buildPso(compiler, lib, "k_pre_attn_short", 256);
        self.pso_pre_attn_causal = try buildPso(compiler, lib, "k_pre_attn_causal", 128);
        self.pso_pre_post_attn = try buildPso(compiler, lib, "k_pre_post_attn_prenorm", 256);
        self.pso_pre_swiglu = try buildPso(compiler, lib, "k_pre_swiglu_mm", 128);
        self.pso_pre_ffn_down = try buildPso(compiler, lib, "k_pre_ffn_down_mm", 128);
        self.pso_pre_post_ffn = try buildPso(compiler, lib, "k_pre_post_ffn_prenorm", 256);

        self.pso_eph_embed = try buildPso(compiler, lib, "k_eph_embed_prenorm", 256);
        self.pso_eph_sc_in = try buildPso(compiler, lib, "k_eph_shortconv_in_mm", 128);
        self.pso_eph_sc_state = try buildPso(compiler, lib, "k_eph_shortconv_state", 32);
        self.pso_eph_lin_out = try buildPso(compiler, lib, "k_eph_linear_out_mm", 128);
        self.pso_eph_attn_qkvg = try buildPso(compiler, lib, "k_eph_attn_qkvg_mm", 128);
        self.pso_eph_attn_qknorm = try buildPso(compiler, lib, "k_eph_attn_qknorm_rope_kv", 256);
        self.pso_eph_attn_causal = try buildPso(compiler, lib, "k_eph_attn_causal", 128);
        self.pso_eph_post_attn = try buildPso(compiler, lib, "k_eph_post_attn_prenorm", 256);
        self.pso_eph_swiglu = try buildPso(compiler, lib, "k_eph_swiglu_mm", 128);
        self.pso_eph_ffn_down = try buildPso(compiler, lib, "k_eph_ffn_down_mm", 128);
        self.pso_eph_post_ffn = try buildPso(compiler, lib, "k_eph_post_ffn_prenorm", 256);

        msg0(void, lib, "release");
        msg0(void, lib_desc, "release");
        msg0(void, opts, "release");
        msg0(void, compiler, "release");
        msg0(void, comp_desc, "release");

        // Metal 4 Queue, Double-Buffered Command Allocators & Command Buffers, Shared Event
        self.queue = msg0(Id, dev, "newMTL4CommandQueue") orelse return error.Metal4QueueFailed;
        self.allocators[0] = msg0(Id, dev, "newCommandAllocator") orelse return error.Metal4AllocatorFailed;
        self.allocators[1] = msg0(Id, dev, "newCommandAllocator") orelse return error.Metal4AllocatorFailed;
        self.cmd_bufs[0] = msg0(Id, dev, "newCommandBuffer") orelse return error.Metal4CmdBufFailed;
        self.cmd_bufs[1] = msg0(Id, dev, "newCommandBuffer") orelse return error.Metal4CmdBufFailed;
        self.shared_event = msg0(Id, dev, "newSharedEvent") orelse return error.SharedEventFailed;

        // Zero-copy wrap of page-aligned read-only MAP_SHARED GGUF weights)
        self.gguf_ptr = model.mmap_ptr;
        self.gguf_mtl_buf = msg4(
            Id,
            dev,
            "newBufferWithBytesNoCopy:length:options:deallocator:",
            @as(*anyopaque, @ptrCast(@constCast(model.mmap_ptr))),
            model.mapped_size,
            MTLResourceStorageModeShared,
            @as(?*anyopaque, null),
        ) orelse return error.ZeroCopyMmapBufferFailed;

        // Unified Scratch Buffer (516.0 KiB)
        self.scratch_mtl_buf = msg2(Id, dev, "newBufferWithLength:options:", SCRATCH_BYTES, MTLResourceStorageModeShared) orelse return error.ScratchAllocFailed;

        // Compact Hybrid KV Cache: 6 Global layers (max_seq) + 5 SWA Ring layers (512) + 4 SWA Checkpoints (256)
        self.global_kv_halfs = gguf.N_GLOBAL_LAYERS * 2 * @as(usize, max_seq) * D_KV;
        const total_kv_halfs = self.global_kv_halfs + SWA_LIVE_HALFS + N_CONV_CHECKPOINTS * SWA_CKPT_HALFS;
        self.kv_bytes = total_kv_halfs * @sizeOf(u16);
        self.kv_mtl_buf = msg2(Id, dev, "newBufferWithLength:options:", self.kv_bytes, MTLResourceStorageModeShared) orelse return error.KvAllocFailed;

        // Recurrent ShortConv Buffer
        self.conv_total_bytes = CONV_STATE_BYTES * (1 + N_CONV_CHECKPOINTS);
        self.conv_mtl_buf = msg2(Id, dev, "newBufferWithLength:options:", self.conv_total_bytes, MTLResourceStorageModeShared) orelse return error.ConvAllocFailed;

        const raw_scratch = msg0([*]align(16) u8, self.scratch_mtl_buf, "contents");
        @memset(raw_scratch[0..control.bytes], 0);
        self.scratch_ptr = raw_scratch;
        self.ctrl = @ptrCast(raw_scratch);
        self.chunk_ctrls = @ptrCast(@alignCast(raw_scratch + CHUNK_CTRL_OFFSET));

        for (0..gguf.N_LAYERS) |il| {
            const p: *u32 = @ptrCast(@alignCast(raw_scratch + LAYER_IDS_OFFSET + il * 16));
            p.* = @intCast(il);
        }

        self.kv_ptr = @ptrCast(@alignCast(msg0([*]u8, self.kv_mtl_buf, "contents")));

        const raw_conv = msg0([*]u8, self.conv_mtl_buf, "contents");
        @memset(raw_conv[0..CONV_STATE_BYTES], 0);
        self.conv_ptr = @ptrCast(@alignCast(raw_conv));

        // Residency Set. pin all 4 permanent buffers on the Metal 4 Command Queue (capacity 8 allows transient prefill pin)
        const res_desc = allocInit("MTLResidencySetDescriptor");
        msg1(void, res_desc, "setInitialCapacity:", @as(usize, 8));
        self.residency_set = msg2(Id, dev, "newResidencySetWithDescriptor:error:", res_desc, &ns_err) orelse return error.ResidencyFailed;
        msg0(void, res_desc, "release");
        var allocs = [4]Id{ self.gguf_mtl_buf, self.scratch_mtl_buf, self.kv_mtl_buf, self.conv_mtl_buf };
        msg2(void, self.residency_set, "addAllocations:count:", @as(*const [4]Id, &allocs), @as(usize, 4));
        msg0(void, self.residency_set, "commit");
        msg1(void, self.queue, "addResidencySet:", self.residency_set);
        msg0(void, self.residency_set, "requestResidency");

        // Immutable Metal 4 Argument Tables (2 double-buffered banks x 5 chunk slots x 24 layers)
        const gguf_gpu = msg0(u64, self.gguf_mtl_buf, "gpuAddress");
        const scratch_gpu = msg0(u64, self.scratch_mtl_buf, "gpuAddress");
        const kv_gpu = msg0(u64, self.kv_mtl_buf, "gpuAddress");
        const conv_gpu = msg0(u64, self.conv_mtl_buf, "gpuAddress");

        const arg_desc = allocInit("MTL4ArgumentTableDescriptor");
        msg1(void, arg_desc, "setMaxBufferBindCount:", @as(usize, 7));
        for (0..2) |bank| {
            for (0..MAX_CHUNKS_PER_CB) |ci| {
                const flat_ci = bank * MAX_CHUNKS_PER_CB + ci;
                const ch_gpu = scratch_gpu + CHUNK_CTRL_OFFSET + @as(u64, flat_ci * @sizeOf(ChunkCtrl));
                for (0..gguf.N_LAYERS) |il| {
                    const at = msg2(Id, dev, "newArgumentTableWithDescriptor:error:", arg_desc, &ns_err) orelse return error.ArgTableFailed;
                    msg2(void, at, "setAddress:atIndex:", gguf_gpu, @as(usize, 0));
                    msg2(void, at, "setAddress:atIndex:", scratch_gpu, @as(usize, 1));
                    msg2(void, at, "setAddress:atIndex:", kv_gpu, @as(usize, 2));
                    msg2(void, at, "setAddress:atIndex:", conv_gpu, @as(usize, 3));
                    msg2(void, at, "setAddress:atIndex:", scratch_gpu + LAYER_IDS_OFFSET + @as(u64, il * 16), @as(usize, 4));
                    msg2(void, at, "setAddress:atIndex:", ch_gpu, @as(usize, 5));
                    msg2(void, at, "setAddress:atIndex:", scratch_gpu, @as(usize, 6));
                    self.arg_tables[bank][ci][il] = at;
                }
            }
        }
        msg0(void, arg_desc, "release");

        // Populate immutable model descriptors & exact IEEE-754 FP32 RoPE inverse frequencies
        self.ctrl.max_seq = max_seq;
        self.ctrl.rms_eps = model.rms_eps;
        self.ctrl.tok_embd_off = model.token_embd_off;
        self.ctrl.out_norm_off = model.output_norm_off;
        self.ctrl.layers = model.layers;

        for (0..32) |i| {
            const exp_arg: f64 = -@as(f64, @floatFromInt(2 * i)) / 128.0;
            self.ctrl.inv_freq_global[i] = @floatCast(std.math.pow(f64, @as(f64, model.rope_base), exp_arg));
        }
        for (0..64) |i| {
            const exp_arg: f64 = -@as(f64, @floatFromInt(2 * i)) / 128.0;
            self.ctrl.inv_freq_swa[i] = @floatCast(std.math.pow(f64, @as(f64, model.rope_base_swa), exp_arg));
        }
    }

    pub fn resetCache(self: *Metal4Engine) void {
        self.prefix.len = 0;
        self.ckpts = @splat(.{});
        self.next_ckpt_slot = 0;
        @memset(self.conv_ptr[0..CONV_STATE_FLOATS], 0.0);
    }

    pub fn saveConvCheckpoint(self: *Metal4Engine, pos: u32, tag: u8) void {
        var slot: usize = self.next_ckpt_slot;
        for (0..N_CONV_CHECKPOINTS) |i| {
            if (self.ckpts[i].valid and (self.ckpts[i].pos == pos or self.ckpts[i].tag == tag)) {
                slot = i;
                break;
            }
        }
        if (!self.ckpts[slot].valid or (self.ckpts[slot].pos != pos and self.ckpts[slot].tag != tag)) {
            self.next_ckpt_slot = (slot + 1) % N_CONV_CHECKPOINTS;
        }
        assert(pos == self.prefix.len);
        self.ckpts[slot] = .{ .valid = true, .pos = pos, .tag = tag, .digest = self.prefix.checkpoint() };

        const dst_conv = self.conv_ptr[(1 + slot) * CONV_STATE_FLOATS .. (2 + slot) * CONV_STATE_FLOATS];
        @memcpy(dst_conv, self.conv_ptr[0..CONV_STATE_FLOATS]);

        const win_len: usize = @min(@as(usize, pos), gguf.SWA_WINDOW);
        if (win_len > 0) {
            const start_p: usize = @as(usize, pos) - win_len;
            const swa_live_base = self.kv_ptr + self.global_kv_halfs;
            const swa_ckpt_base = swa_live_base + SWA_LIVE_HALFS + slot * SWA_CKPT_HALFS;
            for (0..(gguf.N_SWA_LAYERS * 2)) |plane| {
                const src_plane = swa_live_base + plane * (gguf.SWA_RING_CAP * D_KV);
                const dst_plane = swa_ckpt_base + plane * (gguf.SWA_WINDOW * D_KV);
                for (0..win_len) |wi| {
                    const ring_slot = (start_p + wi) & (gguf.SWA_RING_CAP - 1);
                    @memcpy(dst_plane[wi * D_KV .. (wi + 1) * D_KV], src_plane[ring_slot * D_KV .. (ring_slot + 1) * D_KV]);
                }
            }
        }
    }

    pub fn preparePrefixReuse(self: *Metal4Engine, prompt: []const u32) u32 {
        if (prompt.len == 0) return 0;
        const matched = self.prefix.match(prompt);
        var lcp_u32 = matched;
        for (self.ckpts) |ck| {
            if (ck.valid and Prefix.matchCheckpoint(prompt, matched, ck.pos, ck.digest)) lcp_u32 = @max(lcp_u32, ck.pos);
        }
        if (lcp_u32 == self.prefix.len and lcp_u32 > 0) {
            return lcp_u32;
        }

        var best_pos: u32 = 0;
        var best_slot: ?usize = null;
        for (0..N_CONV_CHECKPOINTS) |i| {
            if (self.ckpts[i].valid and self.ckpts[i].pos <= lcp_u32 and self.ckpts[i].pos > best_pos) {
                best_pos = self.ckpts[i].pos;
                best_slot = i;
            }
        }

        for (0..N_CONV_CHECKPOINTS) |i| {
            if (self.ckpts[i].valid and self.ckpts[i].pos > lcp_u32) {
                self.ckpts[i].valid = false;
            }
        }

        if (best_slot) |s| {
            const src_conv = self.conv_ptr[(1 + s) * CONV_STATE_FLOATS .. (2 + s) * CONV_STATE_FLOATS];
            @memcpy(self.conv_ptr[0..CONV_STATE_FLOATS], src_conv);

            const win_len: usize = @min(@as(usize, best_pos), gguf.SWA_WINDOW);
            if (win_len > 0) {
                const start_p: usize = @as(usize, best_pos) - win_len;
                const swa_live_base = self.kv_ptr + self.global_kv_halfs;
                const swa_ckpt_base = swa_live_base + SWA_LIVE_HALFS + s * SWA_CKPT_HALFS;
                for (0..(gguf.N_SWA_LAYERS * 2)) |plane| {
                    const dst_plane = swa_live_base + plane * (gguf.SWA_RING_CAP * D_KV);
                    const src_plane = swa_ckpt_base + plane * (gguf.SWA_WINDOW * D_KV);
                    for (0..win_len) |wi| {
                        const ring_slot = (start_p + wi) & (gguf.SWA_RING_CAP - 1);
                        @memcpy(dst_plane[ring_slot * D_KV .. (ring_slot + 1) * D_KV], src_plane[wi * D_KV .. (wi + 1) * D_KV]);
                    }
                }
            }

            self.prefix.rewind(best_pos, prompt);
            return best_pos;
        }

        @memset(self.conv_ptr[0..CONV_STATE_FLOATS], 0.0);
        self.prefix.len = 0;
        return 0;
    }

    pub fn recordToken(self: *Metal4Engine, pos: u32, tok: u32) void {
        self.prefix.record(pos, tok);
    }

    fn populateSamplingCtrl(self: *Metal4Engine, pos: u32, temp: f32, top_k: u32, repeat_penalty: f32) void {
        self.ctrl.temp = temp;
        self.ctrl.top_k = if (top_k == 0) 50 else @min(top_k, 64);
        self.ctrl.repeat_penalty = repeat_penalty;
        self.rng_counter +%= 0x9E3779B9;
        self.ctrl.rng_seed = self.rng_counter ^ pos;

        self.ctrl.n_recent = self.prefix.recent(&self.ctrl.recent_tokens);
    }

    /// Map page-aligned anonymous unified memory directly via XNU `mmap` and zero-copy pin into Metal 4
    /// ONLY for the duration of a long prefill (`uncached > 64`).
    pub fn acquireEphemeralScratch(self: *Metal4Engine, total_uncached: usize) bool {
        if (self.eph_buf != null) self.releaseEphemeralScratch();
        const b_cap: usize = @min((total_uncached + 31) & ~@as(usize, 31), EPH_MAX_B);
        const raw_bytes = arena.eph_header + b_cap * eph.bytes;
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

        const buf = msg4(
            Id,
            self.device,
            "newBufferWithBytesNoCopy:length:options:deallocator:",
            @as(*anyopaque, @ptrCast(aligned_ptr)),
            map_bytes,
            MTLResourceStorageModeShared,
            @as(?*anyopaque, null),
        ) orelse {
            const rc = c.munmap(@alignCast(raw), map_bytes);
            assert(rc == 0);
            return false;
        };

        var one = [1]Id{buf};
        msg2(void, self.residency_set, "addAllocations:count:", @as(*const [1]Id, &one), @as(usize, 1));
        msg0(void, self.residency_set, "commit");
        msg0(void, self.residency_set, "requestResidency");

        const eph_gpu = msg0(u64, buf, "gpuAddress");
        for (0..2) |bank| {
            for (0..gguf.N_LAYERS) |il| {
                msg2(void, self.arg_tables[bank][0][il], "setAddress:atIndex:", eph_gpu, @as(usize, 6));
            }
        }

        self.eph_ptr = aligned_ptr;
        self.eph_len = map_bytes;
        self.eph_buf = buf;
        self.eph_b_stride = @intCast(b_cap);
        return true;
    }

    /// Immediately evict transient Metal buffer + `munmap` XNU pages (`0 B` retained in `phys_footprint`).
    pub fn releaseEphemeralScratch(self: *Metal4Engine) void {
        if (self.eph_buf) |buf| {
            const scratch_gpu = msg0(u64, self.scratch_mtl_buf, "gpuAddress");
            for (0..2) |bank| {
                for (0..gguf.N_LAYERS) |il| {
                    msg2(void, self.arg_tables[bank][0][il], "setAddress:atIndex:", scratch_gpu, @as(usize, 6));
                }
            }
            var one = [1]Id{buf};
            msg2(void, self.residency_set, "removeAllocations:count:", @as(*const [1]Id, &one), @as(usize, 1));
            msg0(void, self.residency_set, "commit");
            _ = msg1(usize, buf, "setPurgeableState:", MTLPurgeableStateEmpty);
            msg0(void, buf, "release");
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

    fn submitEphPrefillAsync(self: *Metal4Engine, slot: usize, batch_len: usize, do_sample: bool) u64 {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        const nt32 = (batch_len + 31) / 32;
        msg0(void, self.allocators[slot], "reset");
        msg1(void, self.cmd_bufs[slot], "beginCommandBufferWithAllocator:", self.allocators[slot]);
        const enc = msg0(Id, self.cmd_bufs[slot], "computeCommandEncoder");
        msg3(
            void,
            enc,
            "barrierAfterQueueStages:beforeStages:visibilityOptions:",
            MTLStageDispatch,
            MTLStageDispatch,
            MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias,
        );

        encDispatch(enc, self.pso_eph_embed, self.arg_tables[slot][0][0], batch_len, 256);
        encBarrier(enc);

        for (0..gguf.N_LAYERS) |il| {
            const at = self.arg_tables[slot][0][il];

            if (self.layer_kinds[il] == gguf.LAYER_SHORTCONV) {
                encDispatch2D(enc, self.pso_eph_sc_in, at, 96, nt32, 128);
                encBarrier(enc);
                encDispatch(enc, self.pso_eph_sc_state, at, 64, 32);
                encBarrier(enc);
                encDispatch2D(enc, self.pso_eph_lin_out, at, 32, nt32, 128);
                encBarrier(enc);
            } else {
                encDispatch2D(enc, self.pso_eph_attn_qkvg, at, 49, nt32, 128);
                encBarrier(enc);
                encDispatch(enc, self.pso_eph_attn_qknorm, at, batch_len, 256);
                encBarrier(enc);
                encDispatch(enc, self.pso_eph_attn_causal, at, ((batch_len + 3) / 4) * 4, 128);
                encBarrier(enc);
                encDispatch2D(enc, self.pso_eph_lin_out, at, 32, nt32, 128);
                encBarrier(enc);
            }

            encDispatch(enc, self.pso_eph_post_attn, at, batch_len, 256);
            encBarrier(enc);
            encDispatch2D(enc, self.pso_eph_swiglu, at, 240, nt32, 128);
            encBarrier(enc);
            encDispatch2D(enc, self.pso_eph_ffn_down, at, 32, nt32, 128);
            encBarrier(enc);
            encDispatch(enc, self.pso_eph_post_ffn, at, batch_len, 256);
            if (il + 1 < gguf.N_LAYERS or do_sample) {
                encBarrier(enc);
            }
        }

        if (do_sample) {
            encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[0][0][0], 256, 128);
            encBarrier(enc);
            encDispatch(enc, self.pso_dec_sample, self.arg_tables[0][0][0], 1, 256);
        }

        msg0(void, enc, "endEncoding");
        msg0(void, self.cmd_bufs[slot], "endCommandBuffer");

        var bufs = [1]Id{self.cmd_bufs[slot]};
        msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));

        self.event_counter += 1;
        const target_val = self.event_counter;
        msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    fn writePrefillTokens(self: *Metal4Engine, slot: usize, base_pos: u32, toks: []const u32) void {
        const dst: [*]u32 = @ptrCast(@alignCast(self.eph_ptr.? + slot * arena.eph_token_slot));
        for (toks, 0..) |tok, i| {
            dst[i] = tok;
            self.recordToken(base_pos + @as(u32, @intCast(i)), tok);
        }
    }

    pub fn prefillEphAsync(self: *Metal4Engine, slot: usize, base_pos: u32, toks: []const u32) u64 {
        std.debug.assert(toks.len >= 1 and toks.len <= @as(usize, self.eph_b_stride));
        self.writePrefillTokens(slot, base_pos, toks);
        self.chunk_ctrls[slot][0].base_pos = base_pos;
        self.chunk_ctrls[slot][0].batch_len = @intCast(toks.len);
        self.chunk_ctrls[slot][0].sample_last = 0;
        self.chunk_ctrls[slot][0].eph_info = self.eph_b_stride | (@as(u32, @intCast(slot)) << 16);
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
        std.debug.assert(toks.len >= 1 and toks.len <= @as(usize, self.eph_b_stride));
        self.writePrefillTokens(slot, base_pos, toks);
        self.chunk_ctrls[slot][0].base_pos = base_pos;
        self.chunk_ctrls[slot][0].batch_len = @intCast(toks.len);
        self.chunk_ctrls[slot][0].sample_last = 1;
        self.chunk_ctrls[slot][0].eph_info = self.eph_b_stride | (@as(u32, @intCast(slot)) << 16);
        self.populateSamplingCtrl(base_pos + @as(u32, @intCast(toks.len - 1)), temp, top_k, repeat_penalty);

        const ev = self.submitEphPrefillAsync(slot, toks.len, true);
        self.waitEvent(ev);
        return self.ctrl.out_token;
    }

    fn submitMultiPrefillAsync(self: *Metal4Engine, slot: usize, bases: []const u32, slices: []const []const u32, sample_last: bool) u64 {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        msg0(void, self.allocators[slot], "reset");
        msg1(void, self.cmd_bufs[slot], "beginCommandBufferWithAllocator:", self.allocators[slot]);
        const enc = msg0(Id, self.cmd_bufs[slot], "computeCommandEncoder");
        msg3(
            void,
            enc,
            "barrierAfterQueueStages:beforeStages:visibilityOptions:",
            MTLStageDispatch,
            MTLStageDispatch,
            MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias,
        );

        for (0..slices.len) |ci| {
            const base_pos = bases[ci];
            const batch_len = slices[ci].len;
            const is_final = (ci + 1 == slices.len);
            const do_sample = is_final and sample_last;
            const short_ctx = (@as(usize, base_pos) + batch_len <= 64);

            if (ci > 0) encBarrier(enc);
            encDispatch(enc, self.pso_pre_embed, self.arg_tables[slot][ci][0], batch_len, 256);
            encBarrier(enc);

            for (0..gguf.N_LAYERS) |il| {
                const at = self.arg_tables[slot][ci][il];

                if (self.layer_kinds[il] == gguf.LAYER_SHORTCONV) {
                    encDispatch(enc, self.pso_pre_sc_in, at, 128, 128);
                    encBarrier(enc);
                    encDispatch(enc, self.pso_pre_lin_out, at, 128, 128);
                    encBarrier(enc);
                } else {
                    encDispatch(enc, self.pso_pre_attn_qkvg, at, 97, 128);
                    encBarrier(enc);
                    encDispatch(enc, self.pso_pre_attn_qknorm, at, batch_len, 256);
                    encBarrier(enc);
                    if (short_ctx) {
                        encDispatch(enc, self.pso_pre_attn_short, at, batch_len * 2, 256);
                    } else {
                        encDispatch(enc, self.pso_pre_attn_causal, at, ((batch_len + 3) / 4) * 4, 128);
                    }
                    encBarrier(enc);
                    encDispatch(enc, self.pso_pre_lin_out, at, 128, 128);
                    encBarrier(enc);
                }

                encDispatch(enc, self.pso_pre_post_attn, at, batch_len, 256);
                encBarrier(enc);
                encDispatch(enc, self.pso_pre_swiglu, at, 240, 128);
                encBarrier(enc);
                encDispatch(enc, self.pso_pre_ffn_down, at, 128, 128);
                encBarrier(enc);
                encDispatch(enc, self.pso_pre_post_ffn, at, batch_len, 256);
                if (il + 1 < gguf.N_LAYERS or do_sample) {
                    encBarrier(enc);
                }
            }

            if (do_sample) {
                encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[0][0][0], 256, 128);
                encBarrier(enc);
                encDispatch(enc, self.pso_dec_sample, self.arg_tables[0][0][0], 1, 256);
            }
        }

        msg0(void, enc, "endEncoding");
        msg0(void, self.cmd_bufs[slot], "endCommandBuffer");

        var bufs = [1]Id{self.cmd_bufs[slot]};
        msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));

        self.event_counter += 1;
        const target_val = self.event_counter;
        msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    pub fn waitEvent(self: *Metal4Engine, target_val: u64) void {
        if (target_val == 0) return;
        assert(target_val <= self.event_counter);
        const signaled = msg2(
            i8,
            self.shared_event,
            "waitUntilSignaledValue:timeoutMS:",
            target_val,
            @as(u64, 30000),
        );
        assert(signaled != 0);
    }

    pub fn prefillMultiAsync(self: *Metal4Engine, slot: usize, bases: []const u32, slices: []const []const u32) u64 {
        std.debug.assert(slices.len >= 1 and slices.len <= MAX_CHUNKS_PER_CB);
        for (0..slices.len) |ci| {
            const toks = slices[ci];
            const bpos = bases[ci];
            std.debug.assert(toks.len >= 1 and toks.len <= PREFILL_MAX_B);
            for (0..toks.len) |i| {
                self.chunk_ctrls[slot][ci].token_ids[i] = toks[i];
                self.recordToken(bpos + @as(u32, @intCast(i)), toks[i]);
            }
            self.chunk_ctrls[slot][ci].base_pos = bpos;
            self.chunk_ctrls[slot][ci].batch_len = @intCast(toks.len);
            self.chunk_ctrls[slot][ci].sample_last = 0;
        }
        return self.submitMultiPrefillAsync(slot, bases, slices, false);
    }

    pub fn prefillMultiSampleSlot(
        self: *Metal4Engine,
        slot: usize,
        bases: []const u32,
        slices: []const []const u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u32 {
        std.debug.assert(slices.len >= 1 and slices.len <= MAX_CHUNKS_PER_CB);
        for (0..slices.len) |ci| {
            const toks = slices[ci];
            const bpos = bases[ci];
            std.debug.assert(toks.len >= 1 and toks.len <= PREFILL_MAX_B);
            for (0..toks.len) |i| {
                self.chunk_ctrls[slot][ci].token_ids[i] = toks[i];
                self.recordToken(bpos + @as(u32, @intCast(i)), toks[i]);
            }
            self.chunk_ctrls[slot][ci].base_pos = bpos;
            self.chunk_ctrls[slot][ci].batch_len = @intCast(toks.len);
            self.chunk_ctrls[slot][ci].sample_last = if (ci + 1 == slices.len) 1 else 0;
        }
        const last_i = slices.len - 1;
        self.populateSamplingCtrl(bases[last_i] + @as(u32, @intCast(slices[last_i].len - 1)), temp, top_k, repeat_penalty);

        const ev = self.submitMultiPrefillAsync(slot, bases, slices, true);
        self.waitEvent(ev);
        return self.ctrl.out_token;
    }

    /// Pre-encode all 24 layers + LM-Head + Sampler into `cmd_bufs[slot]` on CPU while GPU runs the previous token
    pub fn preEncodeDecode(self: *Metal4Engine, slot: usize, pos: u32) void {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        msg0(void, self.allocators[slot], "reset");
        msg1(void, self.cmd_bufs[slot], "beginCommandBufferWithAllocator:", self.allocators[slot]);
        const enc = msg0(Id, self.cmd_bufs[slot], "computeCommandEncoder");
        msg3(
            void,
            enc,
            "barrierAfterQueueStages:beforeStages:visibilityOptions:",
            MTLStageDispatch,
            MTLStageDispatch,
            MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias,
        );

        encDispatch(enc, self.pso_dec_embed, self.arg_tables[0][0][0], 1, 256);
        encBarrier(enc);

        for (0..gguf.N_LAYERS) |il| {
            const at = self.arg_tables[0][0][il];

            if (self.layer_kinds[il] == gguf.LAYER_SHORTCONV) {
                encDispatch(enc, self.pso_dec_sc_in, at, 384, 64);
                encBarrier(enc);
                encDispatch(enc, self.pso_dec_sc_state, at, 32, 64);
                encBarrier(enc);
                encDispatch(enc, self.pso_dec_lin_out, at, 128, 64);
                encBarrier(enc);
            } else {
                encDispatch(enc, self.pso_dec_attn_qkvg, at, 193, 64);
                encBarrier(enc);
                if (pos >= 512 and self.layer_kinds[il] == gguf.LAYER_ATTN_GLOBAL) {
                    encDispatch(enc, self.pso_dec_attn_gqa_split, at, 64, 128);
                    encBarrier(enc);
                    encDispatch(enc, self.pso_dec_attn_gqa_reduce, at, 2, 256);
                    encBarrier(enc);
                } else {
                    encDispatch(enc, self.pso_dec_attn_fused, at, 16, 256);
                    encBarrier(enc);
                }
                encDispatch(enc, self.pso_dec_lin_out, at, 128, 64);
                encBarrier(enc);
            }

            encDispatch(enc, self.pso_dec_post_attn, at, 1, 256);
            encBarrier(enc);
            encDispatch(enc, self.pso_dec_swiglu, at, 960, 64);
            encBarrier(enc);
            encDispatch(enc, self.pso_dec_ffn_down, at, 128, 64);
            encBarrier(enc);
            encDispatch(enc, self.pso_dec_post_ffn, at, 1, 256);
            encBarrier(enc);
        }

        encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[0][0][0], 256, 128);
        encBarrier(enc);
        encDispatch(enc, self.pso_dec_sample, self.arg_tables[0][0][0], 1, 256);

        msg0(void, enc, "endEncoding");
        msg0(void, self.cmd_bufs[slot], "endCommandBuffer");
    }

    /// Populate `KernelCtrl` and submit pre-encoded `cmd_bufs[slot]` (fast)
    pub fn submitPreEncodedDecode(
        self: *Metal4Engine,
        slot: usize,
        pos: u32,
        token_id: u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u64 {
        self.recordToken(pos, token_id);
        self.ctrl.token_ids[0] = token_id;
        self.ctrl.base_pos = pos;
        self.ctrl.batch_len = 1;
        self.ctrl.sample_last = 1;
        self.populateSamplingCtrl(pos, temp, top_k, repeat_penalty);

        var bufs = [1]Id{self.cmd_bufs[slot]};
        msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));

        self.event_counter += 1;
        const target_val = self.event_counter;
        msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    pub fn discardPreEncodedDecode(self: *Metal4Engine, slot: usize) void {
        m4.discardCommandBuffer(self.device, &self.cmd_bufs[slot]);
    }

    pub fn waitDecode(self: *Metal4Engine, target_val: u64) u32 {
        assert(target_val > 0);
        self.waitEvent(target_val);
        const out_tok = self.ctrl.out_token;
        assert(out_tok < gguf.N_VOCAB_TOTAL);
        return out_tok;
    }

    pub fn decodeStep(self: *Metal4Engine, pos: u32, token_id: u32, temp: f32, top_k: u32, repeat_penalty: f32) u32 {
        self.preEncodeDecode(0, pos);
        const ev = self.submitPreEncodedDecode(0, pos, token_id, temp, top_k, repeat_penalty);
        return self.waitDecode(ev);
    }

    pub fn auditLastTopK(self: *const Metal4Engine) m4.sampling_audit.Result {
        const k: usize = if (self.ctrl.temp <= 1e-6) 1 else self.ctrl.top_k;
        const sx: *const [gguf.D_MODEL]f16 = @ptrCast(@alignCast(self.scratch_ptr + sxh));
        const cands: [*]const m4.sampling_audit.Pair = @ptrCast(@alignCast(self.scratch_ptr + scratch.offsets[3]));
        return m4.sampling_audit.compare(gguf.D_MODEL, self.gguf_ptr + self.ctrl.tok_embd_off, gguf.N_VOCAB_ACTIVE, sx, cands[0 .. 256 * k], k, self.ctrl.out_token, 0, self.ctrl.repeat_penalty, self.ctrl.recent_tokens[0..self.ctrl.n_recent]);
    }
};
