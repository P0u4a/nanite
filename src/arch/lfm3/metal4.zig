const std = @import("std");
const Prefix = @import("prefix").Prefix;
const c = std.c;
const gguf = @import("gguf.zig");
const m4 = @import("metal4_common");
pub const kv_pool = @import("kv_pool.zig");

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
pub const MAX_EXEC_B: usize = kv_pool.MAX_EXEC_B;

pub const D_KV: usize = kv_pool.D_KV;
pub const CONV_STATE_FLOATS: usize = kv_pool.CONV_STATE_FLOATS;
pub const CONV_STATE_BYTES: usize = kv_pool.CONV_STATE_BYTES;

pub const DecodeItem = struct {
    slot_idx: usize,
    pos: u32,
    token_id: u32,
    temp: f32,
    top_k: u32,
    repeat_penalty: f32,
};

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
const layer_work = 2 * batch_plane;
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
    .{ .bytes = half_row },
    .{ .bytes = half_row },
    .{ .bytes = @max(3 * half_row, gguf.D_FFN * @sizeOf(f16)) },
    .{ .bytes = half_row },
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

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*anyopaque, newlen: usize) c_int;

fn detectMachineSlabs(model_bytes: usize) u32 {
    var memsize: u64 = 16 * 1024 * 1024 * 1024;
    var len: usize = @sizeOf(u64);
    _ = sysctlbyname("hw.memsize", &memsize, &len, null, 0);
    const avail: u64 = memsize -| (@as(u64, model_bytes) + 4 * 1024 * 1024 * 1024);
    const kv_budget: u64 = (avail * 60) / 100;
    const slabs: u64 = kv_budget / kv_pool.KV_SLAB_BYTES;
    return @intCast(@max(4, @min(slabs, kv_pool.MAX_KV_SLABS)));
}

/// Native Metal 4 Single-Command-Buffer Fused Pipeline Engine w/ Paged KV & Dynamic Multi-Batch Decode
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

    // Prefill (B<=32) Static 516 KiB MMA PSOs (also reused by Batched Decode!)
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

    // Batched Decode (B=2..32) Multi-Slot MMA + Paged GQA + Amortized Q6_K LM-Head PSOs
    pso_bdec_embed: Id,
    pso_bdec_sc_in: Id,
    pso_bdec_attn_qkvg: Id,
    pso_bdec_attn_qknorm: Id,
    pso_bdec_attn_gqa_fused: Id,
    pso_bdec_attn_gqa_split: Id,
    pso_bdec_attn_gqa_reduce: Id,
    pso_bdec_post_ffn: Id,
    pso_bdec_lmhead: Id,
    pso_bdec_lmhead_g4: Id,
    pso_bdec_sample: Id,

    // Zero-SRAM Shift-Free Multi-Vector GEMV Decode (B=2..4) PSOs (isolated register files!)
    pso_mv_embed: Id,
    pso_mv_sc_state: Id,
    pso_mv_attn_qknorm: Id,
    pso_mv_attn_gqa_fused: Id,
    pso_mv_attn_gqa_split: Id,
    pso_mv_attn_gqa_reduce: Id,
    pso_mv_post_attn: Id,
    pso_mv_post_ffn: Id,
    pso_mv_b2_sc_in: Id,
    pso_mv_b2_lin_out: Id,
    pso_mv_b2_attn_qkvg: Id,
    pso_mv_b2_swiglu: Id,
    pso_mv_b2_ffn_down: Id,
    pso_mv_b4_sc_in: Id,
    pso_mv_b4_lin_out: Id,
    pso_mv_b4_attn_qkvg: Id,
    pso_mv_b4_swiglu: Id,
    pso_mv_b4_ffn_down: Id,

    gguf_mtl_buf: Id,
    gguf_ptr: [*]const u8,
    scratch_mtl_buf: Id,

    scratch_ptr: [*]align(16) u8,
    ctrl: *KernelCtrl,
    chunk_ctrls: *[2][MAX_CHUNKS_PER_CB]ChunkCtrl,

    eph_ptr: ?[*]align(16384) u8,
    eph_len: usize,
    eph_buf: Id,
    eph_b_stride: u32,

    // Lazy multi-batch decode scratch (mapped only when B >= 2)
    bdec_work_ptr: ?[*]align(16384) u8,
    bdec_work_buf: Id,
    bdec_split_gpu: u64,
    bdec_cand_gpu: u64,

    pool: kv_pool.KvPool,
    active_slot: usize,

    event_counter: u64,
    rng_counter: u32,
    max_seq: u32,
    kv_bytes: usize,
    conv_total_bytes: usize,
    layer_kinds: [gguf.N_LAYERS]u32,

    fn gpuPinHook(ctx: *anyopaque, ptr: [*]align(16384) u8, len: usize) ?kv_pool.PinnedBuf {
        const self: *Metal4Engine = @ptrCast(@alignCast(ctx));
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        const buf = msg4(
            Id,
            self.device,
            "newBufferWithBytesNoCopy:length:options:deallocator:",
            @as(*anyopaque, @ptrCast(ptr)),
            len,
            MTLResourceStorageModeShared,
            @as(?*anyopaque, null),
        ) orelse return null;
        var one = [1]Id{buf};
        msg2(void, self.residency_set, "addAllocations:count:", @as(*const [1]Id, &one), @as(usize, 1));
        msg0(void, self.residency_set, "commit");
        msg0(void, self.residency_set, "requestResidency");
        const gpu_addr = msg0(u64, buf, "gpuAddress");
        return .{ .mtl_buf = buf, .gpu_addr = gpu_addr };
    }

    fn gpuUnpinHook(ctx: *anyopaque, buf: Id) void {
        if (buf == null) return;
        const self: *Metal4Engine = @ptrCast(@alignCast(ctx));
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        var one = [1]Id{buf};
        msg2(void, self.residency_set, "removeAllocations:count:", @as(*const [1]Id, &one), @as(usize, 1));
        msg0(void, self.residency_set, "commit");
        _ = msg1(usize, buf, "setPurgeableState:", MTLPurgeableStateEmpty);
        msg0(void, buf, "release");
    }

    pub fn initInPlace(self: *Metal4Engine, model: *const gguf.MappedModel, max_seq: u32) !void {
        try self.initInPlaceWithSlots(model, max_seq, 64);
    }

    pub fn initInPlaceWithSlots(self: *Metal4Engine, model: *const gguf.MappedModel, max_seq: u32, max_slots_opt: u32) !void {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        const dev = MTLCreateSystemDefaultDevice() orelse return error.NoMetalDevice;
        self.device = dev;
        self.max_seq = max_seq;
        self.event_counter = 0;
        self.rng_counter = 0xC0FFEE42;
        self.active_slot = 0;
        self.eph_ptr = null;
        self.eph_len = 0;
        self.eph_buf = null;
        self.eph_b_stride = 0;
        self.bdec_work_ptr = null;
        self.bdec_work_buf = null;
        self.bdec_split_gpu = 0;
        self.bdec_cand_gpu = 0;
        for (0..gguf.N_LAYERS) |il| self.layer_kinds[il] = model.layers[il].kind;

        // Metal 4 Compiler + MSL 4.0 Fused Kernels Compilation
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
        self.pso_pre_sc_state = self.pso_pre_sc_in;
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

        self.pso_bdec_embed = try buildPso(compiler, lib, "k_bdec_embed_prenorm", 256);
        self.pso_bdec_sc_in = try buildPso(compiler, lib, "k_bdec_shortconv_in_mm", 128);
        self.pso_bdec_attn_qkvg = try buildPso(compiler, lib, "k_bdec_attn_qkvg_mm", 128);
        self.pso_bdec_attn_qknorm = try buildPso(compiler, lib, "k_bdec_attn_qknorm_rope_kv", 256);
        self.pso_bdec_attn_gqa_fused = try buildPso(compiler, lib, "k_bdec_attn_gqa_fused", 256);
        self.pso_bdec_attn_gqa_split = try buildPso(compiler, lib, "k_bdec_attn_gqa_split", 128);
        self.pso_bdec_attn_gqa_reduce = try buildPso(compiler, lib, "k_bdec_attn_gqa_reduce", 256);
        self.pso_bdec_post_ffn = try buildPso(compiler, lib, "k_bdec_post_ffn_prenorm", 256);
        self.pso_bdec_lmhead = try buildPso(compiler, lib, "k_bdec_q6k_lmhead", 128);
        self.pso_bdec_lmhead_g4 = try buildPso(compiler, lib, "k_bdec_q6k_lmhead_g4", 128);
        self.pso_bdec_sample = try buildPso(compiler, lib, "k_bdec_sample_topk", 256);

        self.pso_mv_embed = try buildPso(compiler, lib, "k_mv_embed_prenorm", 256);
        self.pso_mv_sc_state = try buildPso(compiler, lib, "k_mv_shortconv_state", 64);
        self.pso_mv_attn_qknorm = try buildPso(compiler, lib, "k_mv_attn_qknorm_rope_kv", 256);
        self.pso_mv_attn_gqa_fused = try buildPso(compiler, lib, "k_mv_attn_gqa_fused", 256);
        self.pso_mv_attn_gqa_split = try buildPso(compiler, lib, "k_mv_attn_gqa_split", 128);
        self.pso_mv_attn_gqa_reduce = try buildPso(compiler, lib, "k_mv_attn_gqa_reduce", 256);
        self.pso_mv_post_attn = try buildPso(compiler, lib, "k_mv_post_attn_prenorm", 256);
        self.pso_mv_post_ffn = try buildPso(compiler, lib, "k_mv_post_ffn_prenorm", 256);
        self.pso_mv_b2_sc_in = try buildPso(compiler, lib, "k_mv_b2_shortconv_in", 64);
        self.pso_mv_b2_lin_out = try buildPso(compiler, lib, "k_mv_b2_linear_out", 64);
        self.pso_mv_b2_attn_qkvg = try buildPso(compiler, lib, "k_mv_b2_attn_qkvg", 64);
        self.pso_mv_b2_swiglu = try buildPso(compiler, lib, "k_mv_b2_swiglu_gate_up", 64);
        self.pso_mv_b2_ffn_down = try buildPso(compiler, lib, "k_mv_b2_ffn_down", 64);
        self.pso_mv_b4_sc_in = try buildPso(compiler, lib, "k_mv_b4_shortconv_in", 64);
        self.pso_mv_b4_lin_out = try buildPso(compiler, lib, "k_mv_b4_linear_out", 64);
        self.pso_mv_b4_attn_qkvg = try buildPso(compiler, lib, "k_mv_b4_attn_qkvg", 64);
        self.pso_mv_b4_swiglu = try buildPso(compiler, lib, "k_mv_b4_swiglu_gate_up", 64);
        self.pso_mv_b4_ffn_down = try buildPso(compiler, lib, "k_mv_b4_ffn_down", 64);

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

        // Zero-copy wrap of page-aligned read-only MAP_SHARED GGUF weights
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

        const raw_scratch = msg0([*]align(16) u8, self.scratch_mtl_buf, "contents");
        @memset(raw_scratch[0..control.bytes], 0);
        self.scratch_ptr = raw_scratch;
        self.ctrl = @ptrCast(raw_scratch);
        self.chunk_ctrls = @ptrCast(@alignCast(raw_scratch + CHUNK_CTRL_OFFSET));

        for (0..gguf.N_LAYERS) |il| {
            const p: *u32 = @ptrCast(@alignCast(raw_scratch + LAYER_IDS_OFFSET + il * 16));
            p.* = @intCast(il);
        }

        // Residency Set (auto-grows; starts with generous capacity for dynamic KV slabs + slots)
        const res_desc = allocInit("MTLResidencySetDescriptor");
        msg1(void, res_desc, "setInitialCapacity:", @as(usize, 256));
        self.residency_set = msg2(Id, dev, "newResidencySetWithDescriptor:error:", res_desc, &ns_err) orelse return error.ResidencyFailed;
        msg0(void, res_desc, "release");
        var base_allocs = [2]Id{ self.gguf_mtl_buf, self.scratch_mtl_buf };
        msg2(void, self.residency_set, "addAllocations:count:", @as(*const [2]Id, &base_allocs), @as(usize, 2));
        msg0(void, self.residency_set, "commit");
        msg1(void, self.queue, "addResidencySet:", self.residency_set);
        msg0(void, self.residency_set, "requestResidency");

        // Initialize Paged KV + Lazy Multi-Slot Pool (starts with 1 slot + on-demand slabs)
        const max_slabs = detectMachineSlabs(model.file_size);
        const max_slots: u32 = if (max_slots_opt == 0) 64 else max_slots_opt;
        try self.pool.initInPlace(max_seq, max_slots, max_slabs, .{
            .ctx = self,
            .pin = gpuPinHook,
            .unpin = gpuUnpinHook,
        });
        // Warm 1 initial 24 MiB slab lazily on first page alloc; report startup state sizes
        self.refreshMemoryStats();

        // Immutable Metal 4 Argument Tables (2 double-buffered banks x 5 chunk slots x 24 layers)
        const gguf_gpu = msg0(u64, self.gguf_mtl_buf, "gpuAddress");
        const scratch_gpu = msg0(u64, self.scratch_mtl_buf, "gpuAddress");
        const pool_gpu = self.pool.pool_hdr_gpu;

        const arg_desc = allocInit("MTL4ArgumentTableDescriptor");
        msg1(void, arg_desc, "setMaxBufferBindCount:", @as(usize, 7));
        for (0..2) |bank| {
            const bank_gpu = self.pool.bankGpuAddr(bank);
            for (0..MAX_CHUNKS_PER_CB) |ci| {
                const flat_ci = bank * MAX_CHUNKS_PER_CB + ci;
                const ch_gpu = scratch_gpu + CHUNK_CTRL_OFFSET + @as(u64, flat_ci * @sizeOf(ChunkCtrl));
                for (0..gguf.N_LAYERS) |il| {
                    const at = msg2(Id, dev, "newArgumentTableWithDescriptor:error:", arg_desc, &ns_err) orelse return error.ArgTableFailed;
                    msg2(void, at, "setAddress:atIndex:", gguf_gpu, @as(usize, 0));
                    msg2(void, at, "setAddress:atIndex:", scratch_gpu, @as(usize, 1));
                    msg2(void, at, "setAddress:atIndex:", pool_gpu, @as(usize, 2));
                    msg2(void, at, "setAddress:atIndex:", bank_gpu, @as(usize, 3));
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

    pub fn refreshMemoryStats(self: *Metal4Engine) void {
        self.kv_bytes = self.pool.liveKvBytes();
        self.conv_total_bytes = self.pool.liveSlotStateBytes();
    }

    // ------------------------------------------------------------------------
    // Multi-Slot Management & Prefix Reuse
    // ------------------------------------------------------------------------
    pub fn setActiveSlot(self: *Metal4Engine, slot_idx: usize) void {
        self.active_slot = slot_idx;
    }

    pub fn acquireSlot(self: *Metal4Engine, prompt: []const u32, owner_fd: i32, now_ns: u64) !usize {
        const s = try self.pool.acquireSlot(prompt, owner_fd, now_ns);
        self.refreshMemoryStats();
        return s;
    }

    pub fn releaseSlot(self: *Metal4Engine, slot_idx: usize, now_ns: u64) void {
        self.pool.releaseSlot(slot_idx, now_ns);
    }

    pub fn evictIdleSlots(self: *Metal4Engine, now_ns: u64, idle_ns: u64) void {
        self.waitEvent(self.event_counter);
        self.pool.evictIdleSlots(now_ns, idle_ns);
        self.refreshMemoryStats();
    }

    pub fn resetSlot(self: *Metal4Engine, slot_idx: usize) void {
        self.pool.resetSlot(slot_idx);
    }

    pub fn resetCache(self: *Metal4Engine) void {
        self.pool.resetSlot(self.active_slot);
    }

    pub fn saveConvCheckpointSlot(self: *Metal4Engine, slot_idx: usize, pos: u32, tag: u8) void {
        self.pool.saveCheckpoint(slot_idx, pos, tag);
    }

    pub fn saveConvCheckpoint(self: *Metal4Engine, pos: u32, tag: u8) void {
        self.pool.saveCheckpoint(self.active_slot, pos, tag);
    }

    pub fn preparePrefixReuseSlot(self: *Metal4Engine, slot_idx: usize, prompt: []const u32) u32 {
        return self.pool.preparePrefixReuse(slot_idx, prompt);
    }

    pub fn preparePrefixReuse(self: *Metal4Engine, prompt: []const u32) u32 {
        return self.pool.preparePrefixReuse(self.active_slot, prompt);
    }

    pub fn recordTokenSlot(self: *Metal4Engine, slot_idx: usize, pos: u32, tok: u32) void {
        self.pool.slots[slot_idx].prefix.record(pos, tok);
    }

    pub fn recordToken(self: *Metal4Engine, pos: u32, tok: u32) void {
        self.pool.slots[self.active_slot].prefix.record(pos, tok);
    }

    fn bindSingleSlotBank(self: *Metal4Engine, cb_slot: usize, slot_idx: usize) void {
        const s = &self.pool.slots[slot_idx];
        const b = self.pool.bank(cb_slot);
        b.batch_len = 1;
        b.n_splits = 1;
        b.slots[0].swa_gpu = s.swaGpu();
        b.slots[0].conv_gpu = s.convGpu();
        b.slots[0].pt_gpu = s.ptGpu();
    }

    fn populateSamplingCtrl(self: *Metal4Engine, slot_idx: usize, pos: u32, temp: f32, top_k: u32, repeat_penalty: f32) void {
        self.ctrl.temp = temp;
        self.ctrl.top_k = if (top_k == 0) 50 else @min(top_k, 64);
        self.ctrl.repeat_penalty = repeat_penalty;
        self.rng_counter +%= 0x9E3779B9;
        self.ctrl.rng_seed = self.rng_counter ^ pos;
        self.ctrl.n_recent = self.pool.slots[slot_idx].prefix.recent(&self.ctrl.recent_tokens);
    }

    // ------------------------------------------------------------------------
    // Lazy Multi-Batch Scratch (`6.03 MiB`, mapped only when B >= 2)
    // ------------------------------------------------------------------------
    fn ensureBdecWork(self: *Metal4Engine) !void {
        if (self.bdec_work_buf != null) return;
        const raw = c.mmap(null, kv_pool.BDEC_WORK_BYTES, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        if (raw == c.MAP_FAILED) return error.BdecScratchFailed;
        const ptr: [*]align(16384) u8 = @ptrCast(@alignCast(raw));
        const pin = gpuPinHook(self, ptr, kv_pool.BDEC_WORK_BYTES) orelse {
            _ = c.munmap(@ptrCast(ptr), kv_pool.BDEC_WORK_BYTES);
            return error.BdecScratchFailed;
        };
        self.bdec_work_ptr = ptr;
        self.bdec_work_buf = pin.mtl_buf;
        self.bdec_split_gpu = pin.gpu_addr;
        self.bdec_cand_gpu = pin.gpu_addr + kv_pool.BDEC_SPLIT_BYTES;
        self.pool.setBdecWorkGpu(self.bdec_split_gpu, self.bdec_cand_gpu);
    }

    pub fn releaseBdecWork(self: *Metal4Engine) void {
        if (self.bdec_work_buf) |buf| {
            self.waitEvent(self.event_counter);
            gpuUnpinHook(self, buf);
            if (self.bdec_work_ptr) |p| {
                const rc = c.munmap(@ptrCast(p), kv_pool.BDEC_WORK_BYTES);
                assert(rc == 0);
            }
            self.bdec_work_buf = null;
            self.bdec_work_ptr = null;
            self.bdec_split_gpu = 0;
            self.bdec_cand_gpu = 0;
            self.pool.setBdecWorkGpu(0, 0);
        }
    }

    // ------------------------------------------------------------------------
    // Ephemeral Long-Prefill Scratch (unchanged zero-retention mmap)
    // ------------------------------------------------------------------------
    pub fn acquireEphemeralScratch(self: *Metal4Engine, total_uncached: usize) bool {
        if (self.eph_buf != null) self.releaseEphemeralScratch();
        const b_cap: usize = @min((total_uncached + 31) & ~@as(usize, 31), EPH_MAX_B);
        const raw_bytes = arena.eph_header + b_cap * eph.bytes;
        const map_bytes: usize = (raw_bytes + 16383) & ~@as(usize, 16383);

        const raw = c.mmap(null, map_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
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

    // ------------------------------------------------------------------------
    // Ephemeral & Static Prefill (runs on `self.active_slot`)
    // ------------------------------------------------------------------------
    fn submitEphPrefillAsync(self: *Metal4Engine, cb_slot: usize, batch_len: usize, do_sample: bool) u64 {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        const nt32 = (batch_len + 31) / 32;
        msg0(void, self.allocators[cb_slot], "reset");
        msg1(void, self.cmd_bufs[cb_slot], "beginCommandBufferWithAllocator:", self.allocators[cb_slot]);
        const enc = msg0(Id, self.cmd_bufs[cb_slot], "computeCommandEncoder");
        msg3(void, enc, "barrierAfterQueueStages:beforeStages:visibilityOptions:", MTLStageDispatch, MTLStageDispatch, MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias);

        encDispatch(enc, self.pso_eph_embed, self.arg_tables[cb_slot][0][0], batch_len, 256);
        encBarrier(enc);

        for (0..gguf.N_LAYERS) |il| {
            const at = self.arg_tables[cb_slot][0][il];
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
            if (il + 1 < gguf.N_LAYERS or do_sample) encBarrier(enc);
        }

        if (do_sample) {
            encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[cb_slot][0][0], 256, 128);
            encBarrier(enc);
            encDispatch(enc, self.pso_dec_sample, self.arg_tables[cb_slot][0][0], 1, 256);
        }

        msg0(void, enc, "endEncoding");
        msg0(void, self.cmd_bufs[cb_slot], "endCommandBuffer");

        var bufs = [1]Id{self.cmd_bufs[cb_slot]};
        msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));

        self.event_counter += 1;
        const target_val = self.event_counter;
        msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    fn writePrefillTokens(self: *Metal4Engine, cb_slot: usize, base_pos: u32, toks: []const u32) void {
        const dst: [*]u32 = @ptrCast(@alignCast(self.eph_ptr.? + cb_slot * arena.eph_token_slot));
        for (toks, 0..) |tok, i| {
            dst[i] = tok;
            self.recordToken(base_pos + @as(u32, @intCast(i)), tok);
        }
    }

    pub fn prefillEphAsync(self: *Metal4Engine, cb_slot: usize, base_pos: u32, toks: []const u32) u64 {
        std.debug.assert(toks.len >= 1 and toks.len <= @as(usize, self.eph_b_stride));
        self.pool.ensureWritableRange(self.active_slot, base_pos, @intCast(toks.len)) catch @panic("KV OOM during prefill");
        self.bindSingleSlotBank(cb_slot, self.active_slot);
        self.writePrefillTokens(cb_slot, base_pos, toks);
        self.chunk_ctrls[cb_slot][0].base_pos = base_pos;
        self.chunk_ctrls[cb_slot][0].batch_len = @intCast(toks.len);
        self.chunk_ctrls[cb_slot][0].sample_last = 0;
        self.chunk_ctrls[cb_slot][0].eph_info = self.eph_b_stride | (@as(u32, @intCast(cb_slot)) << 16);
        return self.submitEphPrefillAsync(cb_slot, toks.len, false);
    }

    pub fn prefillEphSampleSlot(
        self: *Metal4Engine,
        cb_slot: usize,
        base_pos: u32,
        toks: []const u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u32 {
        std.debug.assert(toks.len >= 1 and toks.len <= @as(usize, self.eph_b_stride));
        self.pool.ensureWritableRange(self.active_slot, base_pos, @intCast(toks.len)) catch @panic("KV OOM during prefill");
        self.bindSingleSlotBank(cb_slot, self.active_slot);
        self.writePrefillTokens(cb_slot, base_pos, toks);
        self.chunk_ctrls[cb_slot][0].base_pos = base_pos;
        self.chunk_ctrls[cb_slot][0].batch_len = @intCast(toks.len);
        self.chunk_ctrls[cb_slot][0].sample_last = 1;
        self.chunk_ctrls[cb_slot][0].eph_info = self.eph_b_stride | (@as(u32, @intCast(cb_slot)) << 16);
        self.populateSamplingCtrl(self.active_slot, base_pos + @as(u32, @intCast(toks.len - 1)), temp, top_k, repeat_penalty);

        const ev = self.submitEphPrefillAsync(cb_slot, toks.len, true);
        self.waitEvent(ev);
        return self.ctrl.out_token;
    }

    fn submitMultiPrefillAsync(self: *Metal4Engine, cb_slot: usize, bases: []const u32, slices: []const []const u32, sample_last: bool) u64 {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        msg0(void, self.allocators[cb_slot], "reset");
        msg1(void, self.cmd_bufs[cb_slot], "beginCommandBufferWithAllocator:", self.allocators[cb_slot]);
        const enc = msg0(Id, self.cmd_bufs[cb_slot], "computeCommandEncoder");
        msg3(void, enc, "barrierAfterQueueStages:beforeStages:visibilityOptions:", MTLStageDispatch, MTLStageDispatch, MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias);

        for (0..slices.len) |ci| {
            const base_pos = bases[ci];
            const batch_len = slices[ci].len;
            const is_final = (ci + 1 == slices.len);
            const do_sample = is_final and sample_last;
            const short_ctx = (@as(usize, base_pos) + batch_len <= 64);

            if (ci > 0) encBarrier(enc);
            encDispatch(enc, self.pso_pre_embed, self.arg_tables[cb_slot][ci][0], batch_len, 256);
            encBarrier(enc);

            for (0..gguf.N_LAYERS) |il| {
                const at = self.arg_tables[cb_slot][ci][il];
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
                if (il + 1 < gguf.N_LAYERS or do_sample) encBarrier(enc);
            }

            if (do_sample) {
                encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[cb_slot][0][0], 256, 128);
                encBarrier(enc);
                encDispatch(enc, self.pso_dec_sample, self.arg_tables[cb_slot][0][0], 1, 256);
            }
        }

        msg0(void, enc, "endEncoding");
        msg0(void, self.cmd_bufs[cb_slot], "endCommandBuffer");

        var bufs = [1]Id{self.cmd_bufs[cb_slot]};
        msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));

        self.event_counter += 1;
        const target_val = self.event_counter;
        msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    pub fn waitEvent(self: *Metal4Engine, target_val: u64) void {
        if (target_val == 0) return;
        assert(target_val <= self.event_counter);
        const signaled = msg2(i8, self.shared_event, "waitUntilSignaledValue:timeoutMS:", target_val, @as(u64, 30000));
        assert(signaled != 0);
    }

    pub fn prefillMultiAsync(self: *Metal4Engine, cb_slot: usize, bases: []const u32, slices: []const []const u32) u64 {
        std.debug.assert(slices.len >= 1 and slices.len <= MAX_CHUNKS_PER_CB);
        self.bindSingleSlotBank(cb_slot, self.active_slot);
        for (0..slices.len) |ci| {
            const toks = slices[ci];
            const bpos = bases[ci];
            std.debug.assert(toks.len >= 1 and toks.len <= PREFILL_MAX_B);
            self.pool.ensureWritableRange(self.active_slot, bpos, @intCast(toks.len)) catch @panic("KV OOM during prefill");
            for (0..toks.len) |i| {
                self.chunk_ctrls[cb_slot][ci].token_ids[i] = toks[i];
                self.recordToken(bpos + @as(u32, @intCast(i)), toks[i]);
            }
            self.chunk_ctrls[cb_slot][ci].base_pos = bpos;
            self.chunk_ctrls[cb_slot][ci].batch_len = @intCast(toks.len);
            self.chunk_ctrls[cb_slot][ci].sample_last = 0;
        }
        return self.submitMultiPrefillAsync(cb_slot, bases, slices, false);
    }

    pub fn prefillMultiSampleSlot(
        self: *Metal4Engine,
        cb_slot: usize,
        bases: []const u32,
        slices: []const []const u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u32 {
        std.debug.assert(slices.len >= 1 and slices.len <= MAX_CHUNKS_PER_CB);
        self.bindSingleSlotBank(cb_slot, self.active_slot);
        for (0..slices.len) |ci| {
            const toks = slices[ci];
            const bpos = bases[ci];
            std.debug.assert(toks.len >= 1 and toks.len <= PREFILL_MAX_B);
            self.pool.ensureWritableRange(self.active_slot, bpos, @intCast(toks.len)) catch @panic("KV OOM during prefill");
            for (0..toks.len) |i| {
                self.chunk_ctrls[cb_slot][ci].token_ids[i] = toks[i];
                self.recordToken(bpos + @as(u32, @intCast(i)), toks[i]);
            }
            self.chunk_ctrls[cb_slot][ci].base_pos = bpos;
            self.chunk_ctrls[cb_slot][ci].batch_len = @intCast(toks.len);
            self.chunk_ctrls[cb_slot][ci].sample_last = if (ci + 1 == slices.len) 1 else 0;
        }
        const last_i = slices.len - 1;
        self.populateSamplingCtrl(self.active_slot, bases[last_i] + @as(u32, @intCast(slices[last_i].len - 1)), temp, top_k, repeat_penalty);

        const ev = self.submitMultiPrefillAsync(cb_slot, bases, slices, true);
        self.waitEvent(ev);
        return self.ctrl.out_token;
    }

    // ------------------------------------------------------------------------
    // Profile 1: `B = 1` Zero-SRAM Shift-Free GEMV Decode (Peak Single-Agent)
    // ------------------------------------------------------------------------
    pub fn preEncodeDecode(self: *Metal4Engine, cb_slot: usize, pos: u32) void {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        msg0(void, self.allocators[cb_slot], "reset");
        msg1(void, self.cmd_bufs[cb_slot], "beginCommandBufferWithAllocator:", self.allocators[cb_slot]);
        const enc = msg0(Id, self.cmd_bufs[cb_slot], "computeCommandEncoder");
        msg3(void, enc, "barrierAfterQueueStages:beforeStages:visibilityOptions:", MTLStageDispatch, MTLStageDispatch, MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias);

        encDispatch(enc, self.pso_dec_embed, self.arg_tables[cb_slot][0][0], 1, 256);
        encBarrier(enc);

        for (0..gguf.N_LAYERS) |il| {
            const at = self.arg_tables[cb_slot][0][il];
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

        encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[cb_slot][0][0], 256, 128);
        encBarrier(enc);
        encDispatch(enc, self.pso_dec_sample, self.arg_tables[cb_slot][0][0], 1, 256);

        msg0(void, enc, "endEncoding");
        msg0(void, self.cmd_bufs[cb_slot], "endCommandBuffer");
    }

    pub fn submitPreEncodedDecode(
        self: *Metal4Engine,
        cb_slot: usize,
        pos: u32,
        token_id: u32,
        temp: f32,
        top_k: u32,
        repeat_penalty: f32,
    ) u64 {
        self.pool.ensureWritableRange(self.active_slot, pos, 1) catch @panic("KV OOM during decode");
        self.bindSingleSlotBank(cb_slot, self.active_slot);
        self.recordToken(pos, token_id);
        self.ctrl.token_ids[0] = token_id;
        self.ctrl.base_pos = pos;
        self.ctrl.batch_len = 1;
        self.ctrl.sample_last = 1;
        self.populateSamplingCtrl(self.active_slot, pos, temp, top_k, repeat_penalty);

        var bufs = [1]Id{self.cmd_bufs[cb_slot]};
        msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));

        self.event_counter += 1;
        const target_val = self.event_counter;
        msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    pub fn discardPreEncodedDecode(self: *Metal4Engine, cb_slot: usize) void {
        m4.discardCommandBuffer(self.device, &self.cmd_bufs[cb_slot]);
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

    // ------------------------------------------------------------------------
    // Dynamic 3-Tier Batched Decode (isolated register files per tier!):
    //   B = 1      -> Zero-SRAM 8-row Shift-Free GEMV (`pso_dec_*`)
    //   B = 2      -> Zero-SRAM 4-row MV-GEMV B=2 (`pso_mv_b2_*`, 8 acc/thread)
    //   B = 3..4   -> Zero-SRAM 4-row MV-GEMV B=4 (`pso_mv_b4_*`, 16 acc/thread)
    //   B = 5..32  -> Register-Direct `simdgroup_matrix` MMA (`pso_bdec_*`)
    //   B > 32     -> Micro-batched in chunks of 32
    // ------------------------------------------------------------------------
    pub const MV_MAX_B: usize = 4;

    pub fn submitDecodeBatchChunk(self: *Metal4Engine, cb_slot: usize, items: []const DecodeItem) !u64 {
        assert(items.len >= 1 and items.len <= MAX_EXEC_B);
        if (items.len == 1) {
            const it = items[0];
            self.active_slot = it.slot_idx;
            self.preEncodeDecode(cb_slot, it.pos);
            return self.submitPreEncodedDecode(cb_slot, it.pos, it.token_id, it.temp, it.top_k, it.repeat_penalty);
        }

        try self.ensureBdecWork();
        const B: usize = items.len;
        const use_mv = (B <= MV_MAX_B);
        const use_b2 = (B == 2);
        const n_splits: u32 = if (B <= 16) 16 else 8;
        const b = self.pool.bank(cb_slot);
        b.batch_len = @intCast(B);
        b.n_splits = n_splits;
        b._pad0 = if (use_mv) 1 else 0; // tells LM-head where sx_h lives (OFF_WORK vs OFF_NORM)
        self.chunk_ctrls[cb_slot][0].batch_len = @intCast(B);

        var max_pos: u32 = 0;
        var all_greedy = true;
        for (items, 0..) |it, i| {
            try self.pool.ensureWritableRange(it.slot_idx, it.pos, 1);
            self.recordTokenSlot(it.slot_idx, it.pos, it.token_id);
            const sl = &self.pool.slots[it.slot_idx];
            var d = &b.slots[i];
            d.swa_gpu = sl.swaGpu();
            d.conv_gpu = sl.convGpu();
            d.pt_gpu = sl.ptGpu();
            d.token_id = it.token_id;
            d.pos = it.pos;
            d.top_k = if (it.top_k == 0) 50 else @min(it.top_k, 64);
            d.temp = it.temp;
            d.repeat_penalty = it.repeat_penalty;
            self.rng_counter +%= 0x9E3779B9;
            d.rng_seed = self.rng_counter ^ it.pos ^ (@as(u32, @intCast(i)) *% 2654435761);
            d.n_recent = sl.prefix.recent(&d.recent_tokens);
            d.out_token = 0;
            if (it.pos > max_pos) max_pos = it.pos;
            if (d.temp > 1e-6 and d.top_k > 1) all_greedy = false;
        }

        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        msg0(void, self.allocators[cb_slot], "reset");
        msg1(void, self.cmd_bufs[cb_slot], "beginCommandBufferWithAllocator:", self.allocators[cb_slot]);
        const enc = msg0(Id, self.cmd_bufs[cb_slot], "computeCommandEncoder");
        msg3(void, enc, "barrierAfterQueueStages:beforeStages:visibilityOptions:", MTLStageDispatch, MTLStageDispatch, MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias);

        if (use_mv) {
            // Tier 2: Zero-SRAM Shift-Free Multi-Vector GEMV (B=2 isolated / B=3..4 isolated)
            const p_sc_in = if (use_b2) self.pso_mv_b2_sc_in else self.pso_mv_b4_sc_in;
            const p_lin_out = if (use_b2) self.pso_mv_b2_lin_out else self.pso_mv_b4_lin_out;
            const p_qkvg = if (use_b2) self.pso_mv_b2_attn_qkvg else self.pso_mv_b4_attn_qkvg;
            const p_swiglu = if (use_b2) self.pso_mv_b2_swiglu else self.pso_mv_b4_swiglu;
            const p_ffn_dn = if (use_b2) self.pso_mv_b2_ffn_down else self.pso_mv_b4_ffn_down;

            encDispatch(enc, self.pso_mv_embed, self.arg_tables[cb_slot][0][0], B, 256);
            encBarrier(enc);

            for (0..gguf.N_LAYERS) |il| {
                const at = self.arg_tables[cb_slot][0][il];
                if (self.layer_kinds[il] == gguf.LAYER_SHORTCONV) {
                    encDispatch(enc, p_sc_in, at, 768, 64);
                    encBarrier(enc);
                    encDispatch(enc, self.pso_mv_sc_state, at, B * 32, 64);
                    encBarrier(enc);
                    encDispatch(enc, p_lin_out, at, 256, 64);
                    encBarrier(enc);
                } else {
                    encDispatch(enc, p_qkvg, at, 386, 64);
                    encBarrier(enc);
                    encDispatch(enc, self.pso_mv_attn_qknorm, at, B, 256);
                    encBarrier(enc);
                    if (max_pos >= 512 and self.layer_kinds[il] == gguf.LAYER_ATTN_GLOBAL) {
                        encDispatch(enc, self.pso_mv_attn_gqa_split, at, B * 4 * @as(usize, n_splits), 128);
                        encBarrier(enc);
                        encDispatch(enc, self.pso_mv_attn_gqa_reduce, at, B * 2, 256);
                        encBarrier(enc);
                    } else {
                        encDispatch(enc, self.pso_mv_attn_gqa_fused, at, B * 4, 256);
                        encBarrier(enc);
                    }
                    encDispatch(enc, p_lin_out, at, 256, 64);
                    encBarrier(enc);
                }

                encDispatch(enc, self.pso_mv_post_attn, at, B, 256);
                encBarrier(enc);
                encDispatch(enc, p_swiglu, at, 1920, 64);
                encBarrier(enc);
                encDispatch(enc, p_ffn_dn, at, 256, 64);
                encBarrier(enc);
                encDispatch(enc, self.pso_mv_post_ffn, at, B, 256);
                encBarrier(enc);
            }
        } else {
            // Tier 3: Register-Direct simdgroup_matrix MMA (B = 9..32)
            encDispatch(enc, self.pso_bdec_embed, self.arg_tables[cb_slot][0][0], B, 256);
            encBarrier(enc);

            for (0..gguf.N_LAYERS) |il| {
                const at = self.arg_tables[cb_slot][0][il];
                if (self.layer_kinds[il] == gguf.LAYER_SHORTCONV) {
                    encDispatch(enc, self.pso_bdec_sc_in, at, 128, 128);
                    encBarrier(enc);
                    encDispatch(enc, self.pso_pre_lin_out, at, 128, 128);
                    encBarrier(enc);
                } else {
                    encDispatch(enc, self.pso_bdec_attn_qkvg, at, 97, 128);
                    encBarrier(enc);
                    encDispatch(enc, self.pso_bdec_attn_qknorm, at, B, 256);
                    encBarrier(enc);
                    if (max_pos >= 512 and self.layer_kinds[il] == gguf.LAYER_ATTN_GLOBAL) {
                        encDispatch(enc, self.pso_bdec_attn_gqa_split, at, B * 4 * @as(usize, n_splits), 128);
                        encBarrier(enc);
                        encDispatch(enc, self.pso_bdec_attn_gqa_reduce, at, B * 2, 256);
                        encBarrier(enc);
                    } else {
                        encDispatch(enc, self.pso_bdec_attn_gqa_fused, at, B * 4, 256);
                        encBarrier(enc);
                    }
                    encDispatch(enc, self.pso_pre_lin_out, at, 128, 128);
                    encBarrier(enc);
                }

                encDispatch(enc, self.pso_pre_post_attn, at, B, 256);
                encBarrier(enc);
                encDispatch(enc, self.pso_pre_swiglu, at, 240, 128);
                encBarrier(enc);
                encDispatch(enc, self.pso_pre_ffn_down, at, 128, 128);
                encBarrier(enc);
                encDispatch(enc, self.pso_bdec_post_ffn, at, B, 256);
                encBarrier(enc);
            }
        }

        const n_lm_tiles = (B + 7) / 8;
        const pso_lm = if (all_greedy and B <= 4) self.pso_bdec_lmhead_g4 else self.pso_bdec_lmhead;
        encDispatch2D(enc, pso_lm, self.arg_tables[cb_slot][0][0], 256, n_lm_tiles, 128);
        encBarrier(enc);
        encDispatch(enc, self.pso_bdec_sample, self.arg_tables[cb_slot][0][0], B, 256);

        msg0(void, enc, "endEncoding");
        msg0(void, self.cmd_bufs[cb_slot], "endCommandBuffer");

        var bufs = [1]Id{self.cmd_bufs[cb_slot]};
        msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));

        self.event_counter += 1;
        const target_val = self.event_counter;
        msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    pub fn finishDecodeBatchChunk(self: *Metal4Engine, cb_slot: usize, ev: u64, count: usize, out_tokens: []u32) void {
        assert(count >= 1 and count <= MAX_EXEC_B and out_tokens.len >= count);
        self.waitEvent(ev);
        if (count == 1) {
            out_tokens[0] = self.ctrl.out_token;
            assert(out_tokens[0] < gguf.N_VOCAB_TOTAL);
            return;
        }
        const b = self.pool.bank(cb_slot);
        for (0..count) |i| {
            const tok = b.slots[i].out_token;
            assert(tok < gguf.N_VOCAB_TOTAL);
            out_tokens[i] = tok;
        }
    }

    /// Execute a full decode step for arbitrary `B` (automatically chooses `B=1` GEMV, `B=2..32` MMA, or micro-batches by 32).
    pub fn decodeBatchStep(self: *Metal4Engine, items: []const DecodeItem, out_tokens: []u32) !void {
        assert(items.len == out_tokens.len and items.len >= 1);
        var off: usize = 0;
        var cb: usize = 0;
        while (off < items.len) {
            const n = @min(MAX_EXEC_B, items.len - off);
            const ev = try self.submitDecodeBatchChunk(cb, items[off .. off + n]);
            self.finishDecodeBatchChunk(cb, ev, n, out_tokens[off .. off + n]);
            off += n;
            cb ^= 1;
        }
    }

    pub fn auditLastTopK(self: *const Metal4Engine) m4.sampling_audit.Result {
        const k: usize = if (self.ctrl.temp <= 1e-6) 1 else self.ctrl.top_k;
        const sx: *const [gguf.D_MODEL]f16 = @ptrCast(@alignCast(self.scratch_ptr + sxh));
        const cands: [*]const m4.sampling_audit.Pair = @ptrCast(@alignCast(self.scratch_ptr + scratch.offsets[3]));
        return m4.sampling_audit.compare(gguf.D_MODEL, self.gguf_ptr + self.ctrl.tok_embd_off, gguf.N_VOCAB_ACTIVE, sx, cands[0 .. 256 * k], k, self.ctrl.out_token, 0, self.ctrl.repeat_penalty, self.ctrl.recent_tokens[0..self.ctrl.n_recent]);
    }

    pub fn auditBatchedTopK(self: *const Metal4Engine, cb_slot: usize, batch_idx: usize) m4.sampling_audit.Result {
        const bank = self.pool.bank(cb_slot);
        const sl = &bank.slots[batch_idx];
        const k: usize = if (sl.temp <= 1e-6 or sl.top_k <= 1) 1 else @min(sl.top_k, 64);
        const sx_off = if (bank._pad0 != 0) scratch.offsets[3] else scratch.offsets[2];
        const sx_base: [*]const f16 = @ptrCast(@alignCast(self.scratch_ptr + sx_off));
        const sx: *const [gguf.D_MODEL]f16 = @ptrCast(sx_base + batch_idx * gguf.D_MODEL);
        const all_cands: [*]const m4.sampling_audit.Pair = @ptrCast(@alignCast(self.bdec_work_ptr.? + kv_pool.BDEC_SPLIT_BYTES));
        const cands = all_cands + batch_idx * (256 * 64);
        return m4.sampling_audit.compare(gguf.D_MODEL, self.gguf_ptr + self.ctrl.tok_embd_off, gguf.N_VOCAB_ACTIVE, sx, cands[0 .. 256 * k], k, sl.out_token, 0, sl.repeat_penalty, sl.recent_tokens[0..sl.n_recent]);
    }
};
