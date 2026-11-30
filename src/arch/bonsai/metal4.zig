const std = @import("std");
const Prefix = @import("prefix").Prefix;
const c = std.c;
const gguf = @import("gguf.zig");
const m4 = @import("metal4_common");

const assert = m4.assert;
const Id = m4.Id;
const arena = m4.arena;

pub const PREFILL_MAX_B: usize = 4;
pub const EPH_MAX_B: usize = 256;
pub const EPH_THRESHOLD_B: usize = 1;
pub const MAX_CHUNKS_PER_CB: usize = 1;

pub const N_CHECKPOINTS: usize = 3;
pub const GDN_SSM_FLOATS: usize = gguf.N_GDN_LAYERS * gguf.SSM_TIME_STEP_RANK * gguf.SSM_STATE_SIZE * gguf.SSM_STATE_SIZE;
pub const GDN_CONV_FLOATS: usize = gguf.N_GDN_LAYERS * (gguf.SSM_CONV_KERNEL - 1) * gguf.SSM_CONV_DIM;
pub const GDN_ONE_STATE_FLOATS: usize = GDN_SSM_FLOATS + GDN_CONV_FLOATS;
pub const GDN_ONE_STATE_BYTES: usize = GDN_ONE_STATE_FLOATS * @sizeOf(f32);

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
    weight_type: u32,
    tok_embd_off32: u32,
    output_norm_off32: u32,
    output_off32: u32,
    gdn_v_grouped: u32,
    inv_token_embd: u32,
    sign_5120_off: u32,
    sign_6144_off: u32,
    sign_17408_off: u32,
    recent_tokens: [64]u32,
    inv_freq: [32]f32,
    signs_bits: [gguf.SIGN_WORDS]u32,
    layers: [gguf.N_LAYERS]gguf.MetalLayerDesc,
};

pub const ChunkCtrl = extern struct {
    token_ids: [8]u32,
    base_pos: u32,
    batch_len: u32,
    sample_last: u32,
    eph_info: u32 = 0,
};

const control = arena.control(@sizeOf(KernelCtrl), gguf.N_LAYERS, MAX_CHUNKS_PER_CB, @sizeOf(ChunkCtrl), 256, 4096);
const LAYER_IDS_OFFSET = control.offsets[1];
const CHUNK_CTRL_OFFSET = control.offsets[2];

const acts = arena.plan(&.{
    .{ .bytes = gguf.D_MODEL * @sizeOf(f32), .alignment = 64 }, // OFF_RES (20,480 B)
    .{ .bytes = gguf.D_MODEL * @sizeOf(f32), .alignment = 64 }, // OFF_XNORM (20,480 B)
    .{ .bytes = gguf.D_FFN * @sizeOf(f16), .alignment = 64 }, // OFF_ROT (34,816 B)
}, 4096);

const lm_half_row = gguf.D_MODEL * @sizeOf(f16); // 10,240 B
const layer_work = 160 * 1024; // 163,840 B (fits GDN work 78 KiB, Attn Split-K=8 154 KiB, FFN 68 KiB, Top-K 128 KiB + LM 10 KiB)
const work = arena.plan(&.{
    .{ .bytes = layer_work, .first = 0, .last = 0 },
    .{ .bytes = arena.candidate_bytes, .first = 1, .last = 1 },
    .{ .bytes = lm_half_row, .first = 1, .last = 1, .floor = 144 * 1024 },
}, 4096);

const scratch = arena.plan(&.{
    .{ .bytes = control.bytes },
    .{ .bytes = acts.bytes },
    .{ .bytes = work.bytes },
}, 4096);
pub const SCRATCH_BYTES = scratch.bytes;
const off_res = scratch.offsets[1] + acts.offsets[0];
const off_xnorm = scratch.offsets[1] + acts.offsets[1];
const off_rot = scratch.offsets[1] + acts.offsets[2];
const off_work = scratch.offsets[2];
const off_lm_sxh = off_work + work.offsets[2];

// Per-token ephemeral prefill arena (mapped only during multi-token prefill; 0 permanent overhead).
const eph = arena.plan(&.{
    .{ .bytes = gguf.D_MODEL * @sizeOf(u16) }, // EPH_RES: [B, 5120] bfloat
    .{ .bytes = gguf.D_MODEL * @sizeOf(f16) }, // EPH_XNORM: [B, 5120] half
    .{ .bytes = gguf.D_FFN * @sizeOf(f16) }, // EPH_NORM_T: [K, S] half (up to 17408)
    .{ .bytes = gguf.D_FFN * @sizeOf(u16) }, // EPH_WORK: [B, M] bfloat (up to 17408)
    .{ .bytes = gguf.SSM_CONV_DIM * @sizeOf(f32) }, // EPH_QKV_CONV: [B, 10240] f32
    .{ .bytes = gguf.SSM_INNER_SIZE * @sizeOf(f32) }, // EPH_GDN_OUT: [B, 6144] f32
    .{ .bytes = 96 * @sizeOf(f32) }, // EPH_GDN_GB: [B, 96] f32 (g[48] + beta[48])
}, 64);

const RAW_MSL: [:0]const u8 = arena.msl(.{
    .OFF_RES = off_res,
    .OFF_XNORM = off_xnorm,
    .OFF_ROT = off_rot,
    .OFF_WORK = off_work,
    .OFF_LM_SXH = off_lm_sxh,
    .EPH_HEADER = arena.eph_header,
    .EPH_TOKEN_SLOT = arena.eph_token_slot,
    .EPH_RES = eph.offsets[0],
    .EPH_XNORM = eph.offsets[1],
    .EPH_NORM_T = eph.offsets[2],
    .EPH_WORK = eph.offsets[3],
    .EPH_QKV_CONV = eph.offsets[4],
    .EPH_GDN_OUT = eph.offsets[5],
    .EPH_GDN_GB = eph.offsets[6],
}) ++ @embedFile("kernels.metal");

comptime {
    if (@sizeOf(KernelCtrl) != 8160 or @sizeOf(ChunkCtrl) != 48) @compileError("Bonsai Metal control ABI mismatch");
    if (EPH_MAX_B * @sizeOf(u32) != arena.eph_token_slot) @compileError("ephemeral token bank size mismatch");
    if (SCRATCH_BYTES > 262144) @compileError("Bonsai permanent scratch exceeded 256 KiB budget");
}

pub const GdnCheckpoint = struct {
    digest: [16]u8 = undefined,
    valid: bool = false,
    pos: u32 = 0,
    tag: u8 = 0,
};

const TopKPair = m4.sampling_audit.Pair;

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
    pso_dec_gdn_qkvz_gates: Id,
    pso_dec_gdn_gates: Id,
    pso_dec_gdn_conv_l2: Id,
    pso_dec_gdn_rec: Id,
    pso_dec_gdn_norm_perm_fwht: Id,
    pso_dec_attn_qkv: Id,
    pso_dec_attn_gqa_split: Id,
    pso_dec_attn_gqa_reduce_fwht: Id,
    pso_dec_proj_out: Id,
    pso_dec_post_attn: Id,
    pso_dec_swiglu: Id,
    pso_dec_fwht_17408: Id,
    pso_dec_ffn_down: Id,
    pso_dec_post_ffn: Id,
    pso_dec_lmhead: Id,
    pso_dec_sample: Id,

    // Ephemeral (B<=256) 2D-Tiled MMA Prefill PSOs
    pso_eph_embed: Id,
    pso_eph_gdn_qkvz: Id,
    pso_eph_gdn_gates: Id,
    pso_eph_gdn_conv_l2: Id,
    pso_eph_gdn_conv_shift: Id,
    pso_eph_gdn_rec: Id,
    pso_eph_gdn_norm_perm_fwht: Id,
    pso_eph_attn_qkv: Id,
    pso_eph_attn_qknorm: Id,
    pso_eph_attn_causal: Id,
    pso_eph_fwht_6144: Id,
    pso_eph_proj_out: Id,
    pso_eph_post_attn: Id,
    pso_eph_swiglu: Id,
    pso_eph_fwht_17408: Id,
    pso_eph_ffn_down: Id,
    pso_eph_post_ffn: Id,

    gguf_mtl_buf: Id,
    scratch_mtl_buf: Id,
    kv_mtl_buf: Id,
    gdn_mtl_buf: Id,

    gguf_ptr: [*]const u8,
    scratch_ptr: [*]align(16) u8,
    ctrl: *KernelCtrl,
    chunk_ctrls: *[2]ChunkCtrl,
    gdn_ptr: [*]f32,

    eph_ptr: ?[*]align(16384) u8,
    eph_len: usize,
    eph_buf: Id,
    eph_b_stride: u32,

    event_counter: u64,
    rng_counter: u32,
    max_seq: u32,
    weight_type: u32,
    kv_bytes: usize,
    conv_total_bytes: usize,

    prefix: Prefix,
    ckpts: [N_CHECKPOINTS]GdnCheckpoint,
    next_ckpt_slot: usize,
    layer_kinds: [gguf.N_LAYERS]u8,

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
        self.weight_type = model.weight_type;
        self.event_counter = 0;
        self.rng_counter = 0xC0FFEE42;
        self.prefix.len = 0;
        self.ckpts = @splat(.{});
        self.next_ckpt_slot = 0;
        self.eph_ptr = null;
        self.eph_len = 0;
        self.eph_buf = null;
        self.eph_b_stride = 0;
        for (0..gguf.N_LAYERS) |il| self.layer_kinds[il] = @intCast(model.layers[il].kind);

        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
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

        const is_pq2 = (self.weight_type == gguf.GGML_TYPE_PQ2_0);
        // Decode PSOs
        const pq2_tp: usize = if (is_pq2) 128 else 64;
        self.pso_dec_embed = try m4.buildPso(compiler, lib, "k_dec_embed_prenorm", 640);
        self.pso_dec_gdn_qkvz_gates = try m4.buildPso(compiler, lib, if (is_pq2) "k_dec_gdn_qkvz_pq2" else "k_dec_gdn_qkvz_gates_gen", pq2_tp);
        self.pso_dec_gdn_gates = try m4.buildPso(compiler, lib, "k_dec_gdn_gates", 128);
        self.pso_dec_gdn_conv_l2 = try m4.buildPso(compiler, lib, "k_dec_gdn_conv_l2", 128);
        self.pso_dec_gdn_rec = try m4.buildPso(compiler, lib, "k_dec_gdn_recurrence", 128);
        self.pso_dec_gdn_norm_perm_fwht = try m4.buildPso(compiler, lib, "k_dec_gdn_norm_perm_fwht", 256);
        self.pso_dec_attn_qkv = try m4.buildPso(compiler, lib, if (is_pq2) "k_dec_attn_qkv_pq2" else "k_dec_attn_qkv_gen", pq2_tp);
        self.pso_dec_attn_gqa_split = try m4.buildPso(compiler, lib, "k_dec_attn_gqa_split", 128);
        self.pso_dec_attn_gqa_reduce_fwht = try m4.buildPso(compiler, lib, "k_dec_attn_gqa_reduce_fwht", 128);
        self.pso_dec_proj_out = try m4.buildPso(compiler, lib, if (is_pq2) "k_dec_proj_out_pq2" else "k_dec_proj_out_gen", pq2_tp);
        self.pso_dec_post_attn = try m4.buildPso(compiler, lib, "k_dec_post_attn_prenorm", 640);
        self.pso_dec_swiglu = try m4.buildPso(compiler, lib, if (is_pq2) "k_dec_swiglu_pq2" else "k_dec_swiglu_gen", pq2_tp);
        self.pso_dec_fwht_17408 = try m4.buildPso(compiler, lib, "k_dec_fwht_17408", 128);
        self.pso_dec_ffn_down = try m4.buildPso(compiler, lib, if (is_pq2) "k_dec_ffn_down_pq2" else "k_dec_ffn_down_gen", pq2_tp);
        self.pso_dec_post_ffn = try m4.buildPso(compiler, lib, "k_dec_post_ffn_prenorm", 640);
        self.pso_dec_lmhead = try m4.buildPso(compiler, lib, if (is_pq2) "k_dec_lmhead_pq2" else "k_dec_lmhead", 128);
        self.pso_dec_sample = try m4.buildPso(compiler, lib, "k_dec_sample_topk", 256);

        // Prefill PSOs
        self.pso_eph_embed = try m4.buildPso(compiler, lib, "k_eph_embed_prenorm", 640);
        self.pso_eph_gdn_qkvz = try m4.buildPso(compiler, lib, "k_eph_gdn_qkvz_mm", 128);
        self.pso_eph_gdn_gates = try m4.buildPso(compiler, lib, "k_eph_gdn_gates", 128);
        self.pso_eph_gdn_conv_l2 = try m4.buildPso(compiler, lib, "k_eph_gdn_conv_l2", 128);
        self.pso_eph_gdn_conv_shift = try m4.buildPso(compiler, lib, "k_eph_gdn_conv_shift", 256);
        self.pso_eph_gdn_rec = try m4.buildPso(compiler, lib, "k_eph_gdn_recurrence", 128);
        self.pso_eph_gdn_norm_perm_fwht = try m4.buildPso(compiler, lib, "k_eph_gdn_norm_perm_fwht_T", 256);
        self.pso_eph_attn_qkv = try m4.buildPso(compiler, lib, "k_eph_attn_qkv_mm", 128);
        self.pso_eph_attn_qknorm = try m4.buildPso(compiler, lib, "k_eph_attn_qknorm_rope", 128);
        self.pso_eph_attn_causal = try m4.buildPso(compiler, lib, "k_eph_attn_causal", 128);
        self.pso_eph_fwht_6144 = try m4.buildPso(compiler, lib, "k_eph_fwht_6144_T", 128);
        self.pso_eph_proj_out = try m4.buildPso(compiler, lib, "k_eph_proj_out_mm", 128);
        self.pso_eph_post_attn = try m4.buildPso(compiler, lib, "k_eph_post_attn_prenorm", 640);
        self.pso_eph_swiglu = try m4.buildPso(compiler, lib, "k_eph_swiglu_mm", 128);
        self.pso_eph_fwht_17408 = try m4.buildPso(compiler, lib, "k_eph_fwht_17408_T", 128);
        self.pso_eph_ffn_down = try m4.buildPso(compiler, lib, "k_eph_ffn_down_mm", 128);
        self.pso_eph_post_ffn = try m4.buildPso(compiler, lib, "k_eph_post_ffn_prenorm", 640);
    }

    fn initQueueAndBuffers(
        self: *Metal4Engine,
        dev: Id,
        model: *const gguf.MappedModel,
        max_seq: u32,
    ) !void {
        self.queue = m4.msg0(Id, dev, "newMTL4CommandQueue") orelse return error.Metal4QueueFailed;
        self.allocators[0] = m4.msg0(Id, dev, "newCommandAllocator") orelse return error.Metal4AllocatorFailed;
        self.allocators[1] = m4.msg0(Id, dev, "newCommandAllocator") orelse return error.Metal4AllocatorFailed;
        self.cmd_bufs[0] = m4.msg0(Id, dev, "newCommandBuffer") orelse return error.Metal4CmdBufFailed;
        self.cmd_bufs[1] = m4.msg0(Id, dev, "newCommandBuffer") orelse return error.Metal4CmdBufFailed;
        self.shared_event = m4.msg0(Id, dev, "newSharedEvent") orelse return error.SharedEventFailed;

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

        const kv_halfs: usize = gguf.N_ATTN_LAYERS * 2 * @as(usize, max_seq) * gguf.D_KV;
        self.kv_bytes = kv_halfs * @sizeOf(u16);
        self.kv_mtl_buf = m4.msg2(
            Id,
            dev,
            "newBufferWithLength:options:",
            self.kv_bytes,
            m4.MTLResourceStorageModeShared,
        ) orelse return error.KvAllocFailed;

        // Live GDN+Conv state + N_CHECKPOINTS slots
        const gdn_total_bytes = (1 + N_CHECKPOINTS) * GDN_ONE_STATE_BYTES;
        self.conv_total_bytes = gdn_total_bytes;
        self.gdn_mtl_buf = m4.msg2(
            Id,
            dev,
            "newBufferWithLength:options:",
            gdn_total_bytes,
            m4.MTLResourceStorageModeShared,
        ) orelse return error.GdnAllocFailed;

        const raw_scratch = m4.msg0([*]align(16) u8, self.scratch_mtl_buf, "contents");
        @memset(raw_scratch[0..control.bytes], 0);
        self.scratch_ptr = raw_scratch;
        self.ctrl = @ptrCast(raw_scratch);
        self.chunk_ctrls = @ptrCast(@alignCast(raw_scratch + CHUNK_CTRL_OFFSET));
        for (0..gguf.N_LAYERS) |il| {
            const p: *u32 = @ptrCast(@alignCast(raw_scratch + LAYER_IDS_OFFSET + il * 16));
            p.* = @intCast(il);
        }
        self.gdn_ptr = @ptrCast(@alignCast(m4.msg0([*]u8, self.gdn_mtl_buf, "contents")));
        @memset(self.gdn_ptr[0..GDN_ONE_STATE_FLOATS], 0.0);
    }

    fn initResidencyAndArgTables(self: *Metal4Engine, dev: Id) !void {
        var ns_err: Id = null;
        const res_desc = m4.allocInit("MTLResidencySetDescriptor");
        defer m4.msg0(void, res_desc, "release");

        m4.msg1(void, res_desc, "setInitialCapacity:", @as(usize, 5));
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

        var allocs = [4]Id{ self.gguf_mtl_buf, self.scratch_mtl_buf, self.kv_mtl_buf, self.gdn_mtl_buf };
        m4.msg2(void, self.residency_set, "addAllocations:count:", @as(*const [4]Id, &allocs), @as(usize, 4));
        m4.msg0(void, self.residency_set, "commit");
        m4.msg1(void, self.queue, "addResidencySet:", self.residency_set);
        m4.msg0(void, self.eph_residency_set, "commit");
        m4.msg1(void, self.queue, "addResidencySet:", self.eph_residency_set);

        const gguf_gpu = m4.msg0(u64, self.gguf_mtl_buf, "gpuAddress");
        const scratch_gpu = m4.msg0(u64, self.scratch_mtl_buf, "gpuAddress");
        const kv_gpu = m4.msg0(u64, self.kv_mtl_buf, "gpuAddress");
        const gdn_gpu = m4.msg0(u64, self.gdn_mtl_buf, "gpuAddress");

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
                m4.msg2(void, at, "setAddress:atIndex:", gdn_gpu, @as(usize, 3));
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
        self.ctrl.weight_type = model.weight_type;
        self.ctrl.tok_embd_off32 = model.token_embd_off32;
        self.ctrl.output_norm_off32 = model.output_norm_off32;
        self.ctrl.output_off32 = model.output_off32;
        self.ctrl.gdn_v_grouped = model.hadamard_gdn_v_grouped;
        self.ctrl.inv_token_embd = model.inv_token_embd;
        self.ctrl.sign_5120_off = model.sign_5120_off;
        self.ctrl.sign_6144_off = model.sign_6144_off;
        self.ctrl.sign_17408_off = model.sign_17408_off;
        self.ctrl.signs_bits = model.signs_bits;
        self.ctrl.layers = model.layers;

        for (0..32) |i| {
            const exp_arg: f64 = -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(gguf.ROPE_DIM));
            self.ctrl.inv_freq[i] = @floatCast(std.math.pow(f64, @as(f64, model.rope_freq_base), exp_arg));
        }
    }

    pub fn resetCache(self: *Metal4Engine) void {
        self.waitEvent(self.event_counter);
        self.prefix.len = 0;
        self.ckpts = @splat(.{});
        self.next_ckpt_slot = 0;
        @memset(self.gdn_ptr[0..GDN_ONE_STATE_FLOATS], 0.0);
    }

    pub fn saveConvCheckpoint(self: *Metal4Engine, pos: u32, tag: u8) void {
        assert(pos <= self.max_seq);
        self.waitEvent(self.event_counter);
        var slot: usize = self.next_ckpt_slot;
        var found = false;
        for (0..N_CHECKPOINTS) |i| {
            if (self.ckpts[i].valid and (self.ckpts[i].pos == pos or self.ckpts[i].tag == tag)) {
                slot = i;
                found = true;
                break;
            }
        }
        if (!found) {
            for (0..N_CHECKPOINTS) |i| {
                if (!self.ckpts[i].valid) {
                    slot = i;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            // Preserve system+tools checkpoint (tag == 1) when rotating slots.
            if (self.ckpts[slot].tag == 1) {
                slot = (slot + 1) % N_CHECKPOINTS;
            }
            self.next_ckpt_slot = (slot + 1) % N_CHECKPOINTS;
        }
        assert(pos == self.prefix.len);
        self.ckpts[slot] = .{ .valid = true, .pos = pos, .tag = tag, .digest = self.prefix.checkpoint() };

        const dst_off = (1 + slot) * GDN_ONE_STATE_FLOATS;
        @memcpy(
            self.gdn_ptr[dst_off .. dst_off + GDN_ONE_STATE_FLOATS],
            self.gdn_ptr[0..GDN_ONE_STATE_FLOATS],
        );
    }

    pub fn preparePrefixReuse(self: *Metal4Engine, prompt: []const u32) u32 {
        if (prompt.len == 0) return 0;
        self.waitEvent(self.event_counter);
        const matched = self.prefix.match(prompt);
        var lcp_u32 = matched;
        for (self.ckpts) |ck| {
            if (ck.valid and Prefix.matchCheckpoint(prompt, matched, ck.pos, ck.digest)) {
                lcp_u32 = @max(lcp_u32, ck.pos);
            }
        }

        // Exact continuation of live recurrent state (zero copy!)
        if (lcp_u32 > 0 and lcp_u32 == self.prefix.len) {
            for (0..N_CHECKPOINTS) |i| {
                if (self.ckpts[i].valid and self.ckpts[i].pos > lcp_u32) {
                    self.ckpts[i].valid = false;
                }
            }
            return lcp_u32;
        }

        // Otherwise restore highest valid GDN+Conv checkpoint <= lcp_u32
        var best_pos: u32 = 0;
        var best_slot: ?usize = null;
        for (0..N_CHECKPOINTS) |i| {
            if (self.ckpts[i].valid and self.ckpts[i].pos <= lcp_u32 and self.ckpts[i].pos > best_pos) {
                best_pos = self.ckpts[i].pos;
                best_slot = i;
            }
            if (self.ckpts[i].valid and self.ckpts[i].pos > lcp_u32) {
                self.ckpts[i].valid = false;
            }
        }
        if (best_slot) |s| {
            const src_off = (1 + s) * GDN_ONE_STATE_FLOATS;
            @memcpy(
                self.gdn_ptr[0..GDN_ONE_STATE_FLOATS],
                self.gdn_ptr[src_off .. src_off + GDN_ONE_STATE_FLOATS],
            );
            self.prefix.rewind(best_pos, prompt);
            return best_pos;
        }

        self.prefix.len = 0;
        @memset(self.gdn_ptr[0..GDN_ONE_STATE_FLOATS], 0.0);
        return 0;
    }

    pub fn recordToken(self: *Metal4Engine, pos: u32, tok: u32) void {
        assert(pos < self.max_seq);
        assert(tok < gguf.N_VOCAB_TOTAL);
        self.prefix.record(pos, tok);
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
        self.ctrl.n_recent = self.prefix.recent(&self.ctrl.recent_tokens);
    }

    pub fn acquireEphemeralScratch(self: *Metal4Engine, total_uncached: usize) bool {
        assert(total_uncached > 0);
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
        m4.msg2(void, self.eph_residency_set, "addAllocations:count:", @as(*const [1]Id, &one), @as(usize, 1));
        m4.msg0(void, self.eph_residency_set, "commit");
        m4.msg0(void, self.eph_residency_set, "requestResidency");

        const eph_gpu = m4.msg0(u64, buf, "gpuAddress");
        for (0..2) |bank| {
            for (0..gguf.N_LAYERS) |il| {
                m4.msg2(void, self.arg_tables[bank][il], "setAddress:atIndex:", eph_gpu, @as(usize, 6));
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
                    m4.msg2(void, self.arg_tables[bank][il], "setAddress:atIndex:", scratch_gpu, @as(usize, 6));
                }
            }
            var one = [1]Id{buf};
            m4.msg2(void, self.eph_residency_set, "removeAllocations:count:", @as(*const [1]Id, &one), @as(usize, 1));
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

    fn commitAndSignal(self: *Metal4Engine, slot: usize) u64 {
        assert(slot < 2);
        var bufs = [1]Id{self.cmd_bufs[slot]};
        m4.msg2(void, self.queue, "commit:count:", @as(*const [1]Id, &bufs), @as(usize, 1));
        self.event_counter += 1;
        const target_val = self.event_counter;
        m4.msg2(void, self.queue, "signalEvent:value:", self.shared_event, target_val);
        return target_val;
    }

    fn writePrefillTokens(self: *Metal4Engine, slot: usize, base_pos: u32, toks: []const u32) void {
        const dst: [*]u32 = @ptrCast(@alignCast(self.eph_ptr.? + slot * arena.eph_token_slot));
        for (toks, 0..) |tok, i| {
            dst[i] = tok;
            self.recordToken(base_pos + @as(u32, @intCast(i)), tok);
        }
    }

    fn submitEphPrefillAsync(
        self: *Metal4Engine,
        slot: usize,
        batch_len: usize,
        do_sample: bool,
    ) u64 {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        assert(slot < 2);
        assert(batch_len > 0);
        assert(batch_len <= @as(usize, self.eph_b_stride));

        const nt32 = (batch_len + 31) / 32;
        const nt16 = (batch_len + 15) / 16;
        m4.msg0(void, self.allocators[slot], "reset");
        m4.msg1(void, self.cmd_bufs[slot], "beginCommandBufferWithAllocator:", self.allocators[slot]);
        const enc = m4.msg0(Id, self.cmd_bufs[slot], "computeCommandEncoder");
        m4.msg3(
            void,
            enc,
            "barrierAfterQueueStages:beforeStages:visibilityOptions:",
            m4.MTLStageDispatch,
            m4.MTLStageDispatch,
            m4.MTL4VisibilityOptionDevice | m4.MTL4VisibilityOptionResourceAlias,
        );

        m4.encDispatch(enc, self.pso_eph_embed, self.arg_tables[slot][0], batch_len, 640);
        m4.encBarrier(enc);

        for (0..gguf.N_LAYERS) |il| {
            self.encodeEphLayer(enc, slot, il, batch_len, nt32, nt16, do_sample);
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
        nt16: usize,
        do_sample: bool,
    ) void {
        const at = self.arg_tables[slot][il];
        if (self.layer_kinds[il] == gguf.LAYER_GDN) {
            // QKVZ MMA (128x32 swizzled) + GDN Gates in parallel!
            m4.encDispatch2D(enc, self.pso_eph_gdn_qkvz, at, nt32, 128, 128);
            m4.encDispatch2D(enc, self.pso_eph_gdn_gates, at, gguf.SSM_TIME_STEP_RANK, nt16, 128);
            m4.encBarrier(enc);

            m4.encDispatch2D(enc, self.pso_eph_gdn_conv_l2, at, 80, batch_len, 128);
            m4.encBarrier(enc);

            // Conv shift + GDN recurrence in parallel (conv_shift only touches conv_state, rec only touches ssm_state!)
            m4.encDispatch(enc, self.pso_eph_gdn_conv_shift, at, 40, 256);
            m4.encDispatch2D(enc, self.pso_eph_gdn_rec, at, 32, gguf.SSM_TIME_STEP_RANK, 128);
            m4.encBarrier(enc);

            m4.encDispatch2D(enc, self.pso_eph_gdn_norm_perm_fwht, at, 6, batch_len, 256);
            m4.encBarrier(enc);
        } else {
            m4.encDispatch2D(enc, self.pso_eph_attn_qkv, at, nt32, 112, 128);
            m4.encBarrier(enc);

            m4.encDispatch2D(enc, self.pso_eph_attn_qknorm, at, 7, batch_len, 128);
            m4.encBarrier(enc);

            m4.encDispatch(enc, self.pso_eph_attn_causal, at, ((batch_len + 1) / 2) * 4, 128);
            m4.encBarrier(enc);

            m4.encDispatch2D(enc, self.pso_eph_fwht_6144, at, 6, batch_len, 128);
            m4.encBarrier(enc);
        }

        // Output projection (ssm_out / attn_output): 128x32 swizzled
        m4.encDispatch2D(enc, self.pso_eph_proj_out, at, nt32, 40, 128);
        m4.encBarrier(enc);

        // Post-attention residual + RMSNorm + FWHT -> FFN SwiGLU (64x32 swizzled) -> FWHT -> FFN Down (128x32 swizzled)
        m4.encDispatch(enc, self.pso_eph_post_attn, at, batch_len, 640);
        m4.encBarrier(enc);

        m4.encDispatch2D(enc, self.pso_eph_swiglu, at, nt32, 272, 128);
        m4.encBarrier(enc);

        m4.encDispatch2D(enc, self.pso_eph_fwht_17408, at, 17, batch_len, 128);
        m4.encBarrier(enc);

        m4.encDispatch2D(enc, self.pso_eph_ffn_down, at, nt32, 40, 128);
        m4.encBarrier(enc);

        m4.encDispatch(enc, self.pso_eph_post_ffn, at, batch_len, 640);
        if (il + 1 < gguf.N_LAYERS or do_sample) {
            m4.encBarrier(enc);
        }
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

        self.writePrefillTokens(slot, base_pos, toks);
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

        self.writePrefillTokens(slot, base_pos, toks);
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
                _ = self.decodeStep(bases[ci] + @as(u32, @intCast(i)), slices[ci][i], 0.0, 1, 1.0);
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
                tok = self.decodeStep(bases[ci] + @as(u32, @intCast(i)), slices[ci][i], temp, top_k, repeat_penalty);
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
            @as(u64, 60000),
        );
        assert(signaled != 0);
    }

    pub fn preEncodeDecode(self: *Metal4Engine, slot: usize, pos: u32) void {
        const pool = m4.objc_autoreleasePoolPush();
        defer m4.objc_autoreleasePoolPop(pool);
        assert(slot < 2);
        assert(pos < self.max_seq);

        m4.msg0(void, self.allocators[slot], "reset");
        m4.msg1(void, self.cmd_bufs[slot], "beginCommandBufferWithAllocator:", self.allocators[slot]);
        const enc = m4.msg0(Id, self.cmd_bufs[slot], "computeCommandEncoder");
        m4.msg3(
            void,
            enc,
            "barrierAfterQueueStages:beforeStages:visibilityOptions:",
            m4.MTLStageDispatch,
            m4.MTLStageDispatch,
            m4.MTL4VisibilityOptionDevice | m4.MTL4VisibilityOptionResourceAlias,
        );

        m4.encDispatch(enc, self.pso_dec_embed, self.arg_tables[0][0], 1, 640);
        m4.encBarrier(enc);

        for (0..gguf.N_LAYERS) |il| {
            self.encodeDecLayer(enc, il);
        }

        m4.encDispatch(enc, self.pso_dec_lmhead, self.arg_tables[0][0], 256, 128);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_sample, self.arg_tables[0][0], 1, 256);

        m4.msg0(void, enc, "endEncoding");
        m4.msg0(void, self.cmd_bufs[slot], "endCommandBuffer");
    }

    fn encodeDecLayer(self: *Metal4Engine, enc: Id, il: usize) void {
        const at = self.arg_tables[0][il];
        const is_pq2 = (self.weight_type == gguf.GGML_TYPE_PQ2_0);
        const pq2_tp: usize = if (is_pq2) 128 else 64;

        if (self.layer_kinds[il] == gguf.LAYER_GDN) {
            if (is_pq2) {
                m4.encDispatch(enc, self.pso_dec_gdn_qkvz_gates, at, 1024, 128);
                m4.encDispatch(enc, self.pso_dec_gdn_gates, at, gguf.SSM_TIME_STEP_RANK, 128);
            } else {
                m4.encDispatch(enc, self.pso_dec_gdn_qkvz_gates, at, 2072, 64);
            }
            m4.encBarrier(enc);
            m4.encDispatch(enc, self.pso_dec_gdn_conv_l2, at, 80, 128);
            m4.encBarrier(enc);
            m4.encDispatch2D(enc, self.pso_dec_gdn_rec, at, 32, gguf.SSM_TIME_STEP_RANK, 128);
            m4.encBarrier(enc);
            m4.encDispatch(enc, self.pso_dec_gdn_norm_perm_fwht, at, 6, 256);
            m4.encBarrier(enc);
        } else {
            m4.encDispatch(enc, self.pso_dec_attn_qkv, at, if (is_pq2) 896 else 1792, pq2_tp);
            m4.encBarrier(enc);
            m4.encDispatch(enc, self.pso_dec_attn_gqa_split, at, 32, 128);
            m4.encBarrier(enc);
            m4.encDispatch(enc, self.pso_dec_attn_gqa_reduce_fwht, at, 6, 128);
            m4.encBarrier(enc);
        }

        m4.encDispatch(enc, self.pso_dec_proj_out, at, if (is_pq2) 320 else 640, pq2_tp);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_post_attn, at, 1, 640);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_swiglu, at, 2176, pq2_tp);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_fwht_17408, at, 17, 128);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_ffn_down, at, if (is_pq2) 320 else 640, pq2_tp);
        m4.encBarrier(enc);
        m4.encDispatch(enc, self.pso_dec_post_ffn, at, 1, 640);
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

        self.recordToken(pos, token_id);
        self.ctrl.token_ids[0] = token_id;
        self.ctrl.base_pos = pos;
        self.ctrl.batch_len = 1;
        self.ctrl.sample_last = 1;
        self.populateSamplingCtrl(pos, temp, top_k, repeat_penalty);
        return self.commitAndSignal(slot);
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

    pub fn auditLastTopK(self: *const Metal4Engine) m4.sampling_audit.Result {
        const k: usize = if (self.ctrl.temp <= 1e-6) 1 else self.ctrl.top_k;
        const sx: *const [gguf.D_MODEL]f16 = @ptrCast(@alignCast(self.scratch_ptr + off_lm_sxh));
        const cands: [*]const TopKPair = @ptrCast(@alignCast(self.scratch_ptr + off_work));
        return m4.sampling_audit.compareTernary(
            gguf.D_MODEL,
            self.gguf_ptr + (@as(usize, self.ctrl.output_off32) << 5),
            self.weight_type,
            gguf.N_VOCAB_TOTAL,
            sx,
            cands[0 .. 256 * k],
            k,
            self.ctrl.out_token,
            self.ctrl.repeat_penalty,
            self.ctrl.recent_tokens[0..self.ctrl.n_recent],
        );
    }
};
