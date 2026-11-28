const std = @import("std");
const c = std.c;
const Prefix = @import("prefix").Prefix;
const gguf = @import("gguf.zig");
const m4 = @import("metal4_common");

const Id = m4.Id;
const assert = m4.assert;

pub const KV_PAGE_TOKENS: usize = Prefix.block; // 256 tokens/page (1:1 with BLAKE3 prefix blocks)
pub const KV_PAGE_SHIFT: u5 = 8;
pub const KV_PAGE_MASK: u32 = KV_PAGE_TOKENS - 1;
pub const KV_SLAB_PAGES: usize = 8;
pub const KV_SLAB_SHIFT: u5 = 3;
pub const KV_SLAB_MASK: u32 = KV_SLAB_PAGES - 1;

pub const D_KV: usize = gguf.N_HEAD_KV * gguf.HEAD_DIM; // 512
pub const KV_N_PLANES: usize = gguf.N_GLOBAL_LAYERS * 2; // 12 (6 global layers x K,V)
pub const KV_PLANE_HALFS: usize = KV_PAGE_TOKENS * D_KV; // 131,072 halfs = 256 KiB
pub const KV_PAGE_HALFS: usize = KV_N_PLANES * KV_PLANE_HALFS; // 1,572,864 halfs = 3.00 MiB
pub const KV_PAGE_BYTES: usize = KV_PAGE_HALFS * @sizeOf(u16); // 3,145,728 B
pub const KV_SLAB_BYTES: usize = KV_SLAB_PAGES * KV_PAGE_BYTES; // 25,165,824 B (24.00 MiB)

pub const MAX_KV_SLABS: usize = 2048; // up to 48 GiB Global KV
pub const MAX_KV_PAGES: usize = MAX_KV_SLABS * KV_SLAB_PAGES; // 16,384 pages
pub const INVALID_PAGE: u32 = 0xFFFF_FFFF;

pub const CONV_STATE_FLOATS: usize = gguf.N_CONV_LAYERS * gguf.CONV_STATE_LEN * gguf.D_MODEL;
pub const CONV_STATE_BYTES: usize = CONV_STATE_FLOATS * @sizeOf(f32); // 638,976 B (624 KiB)
pub const SWA_LIVE_HALFS: usize = gguf.N_SWA_LAYERS * 2 * gguf.SWA_RING_CAP * D_KV; // 5.00 MiB in halfs
pub const SWA_LIVE_BYTES: usize = SWA_LIVE_HALFS * @sizeOf(u16); // 5,242,880 B
pub const SWA_CKPT_HALFS: usize = gguf.N_SWA_LAYERS * 2 * gguf.SWA_WINDOW * D_KV; // 2.50 MiB in halfs
pub const SWA_CKPT_BYTES: usize = SWA_CKPT_HALFS * @sizeOf(u16); // 2,621,440 B

pub const SLOT_MAX_PAGES: usize = Prefix.max_context / KV_PAGE_TOKENS; // 1024
pub const SLOT_SWA_OFFSET: usize = 0;
pub const SLOT_CONV_OFFSET: usize = SWA_LIVE_BYTES; // 5,242,880 B
pub const SLOT_PT_OFFSET: usize = SLOT_CONV_OFFSET + CONV_STATE_BYTES; // 5,881,856 B
pub const SLOT_GPU_BYTES: usize = std.mem.alignForward(usize, SLOT_PT_OFFSET + SLOT_MAX_PAGES * @sizeOf(u32), 16384); // 5,898,240 B (5.625 MiB)

pub const N_SLOT_CKPTS: usize = 4;

// CPU-only lazy checkpoint snapshot layout (not pinned to GPU)
const CKPT_CONV_OFF: usize = 0;
const CKPT_SWA_OFF: usize = CONV_STATE_BYTES;
const CKPT_PAGES_OFF: usize = CKPT_SWA_OFF + SWA_CKPT_BYTES;
const CKPT_DIGESTS_OFF: usize = CKPT_PAGES_OFF + SLOT_MAX_PAGES * @sizeOf(u32);
const CKPT_BYTES: usize = std.mem.alignForward(usize, CKPT_DIGESTS_OFF + SLOT_MAX_PAGES * 16, 16384);

pub const MAX_EXEC_B: usize = 32;

pub const BatchSlotDesc = extern struct {
    swa_gpu: u64 = 0,
    conv_gpu: u64 = 0,
    pt_gpu: u64 = 0,
    token_id: u32 = 0,
    pos: u32 = 0,
    top_k: u32 = 0,
    temp: f32 = 0,
    repeat_penalty: f32 = 1.0,
    rng_seed: u32 = 0,
    n_recent: u32 = 0,
    out_token: u32 = 0,
    recent_tokens: [64]u32 = @splat(0),
};

pub const BatchBank = extern struct {
    batch_len: u32 = 0,
    n_splits: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    slots: [MAX_EXEC_B]BatchSlotDesc = @splat(.{}),
};

pub const POOL_SLABS_OFFSET: usize = 0;
pub const POOL_SPLIT_PTR_OFFSET: usize = MAX_KV_SLABS * @sizeOf(u64); // 16,384
pub const POOL_CAND_PTR_OFFSET: usize = POOL_SPLIT_PTR_OFFSET + 8; // 16,392
pub const POOL_BANK0_OFFSET: usize = 20480;
pub const POOL_BANK1_OFFSET: usize = 32768;
pub const POOL_HDR_BYTES: usize = 49152; // 3 x 16 KiB pages (48 KiB)

// Lazy multi-batch GPU scratch (allocated only when B >= 2)
// Split-K: up to 32 slots x 16 heads x 8 splits x (2 + 128) floats = 2,129,920 B (also fits 16 slots x 16 splits!)
pub const BDEC_SPLIT_BYTES: usize = std.mem.alignForward(usize, MAX_EXEC_B * gguf.N_HEAD * 8 * (2 + gguf.HEAD_DIM) * @sizeOf(f32), 16384);
pub const BDEC_CAND_BYTES: usize = std.mem.alignForward(usize, MAX_EXEC_B * 256 * 64 * 8, 16384); // 4.00 MiB
pub const BDEC_WORK_BYTES: usize = BDEC_SPLIT_BYTES + BDEC_CAND_BYTES; // ~6.03 MiB

comptime {
    if (@sizeOf(BatchSlotDesc) != 312) @compileError("BatchSlotDesc ABI size changed");
    if (@sizeOf(BatchBank) != 10000) @compileError("BatchBank ABI size changed");
    if (POOL_BANK0_OFFSET + @sizeOf(BatchBank) > POOL_BANK1_OFFSET) @compileError("BatchBank overlap");
    if (POOL_BANK1_OFFSET + @sizeOf(BatchBank) > POOL_HDR_BYTES) @compileError("BatchPoolHeader too small");
    if (KV_PAGE_BYTES != 3 * 1024 * 1024) @compileError("KV page must be exact 3 MiB");
}

pub const GpuHooks = struct {
    ctx: *anyopaque,
    pin: *const fn (ctx: *anyopaque, ptr: [*]align(16384) u8, len: usize) ?PinnedBuf,
    unpin: *const fn (ctx: *anyopaque, buf: Id) void,
};

pub const PinnedBuf = struct {
    mtl_buf: Id,
    gpu_addr: u64,
};

pub const SlabEntry = struct {
    ptr: ?[*]align(16384) u8 = null,
    mtl_buf: Id = null,
    gpu_addr: u64 = 0,
    free_count: u8 = 0,
};

pub const SlotCkpt = struct {
    valid: bool = false,
    pos: u32 = 0,
    tag: u8 = 0, // 1=system_end, 2=think_start, 3=turn_end
    digest: [16]u8 = @splat(0),
    n_pages: u32 = 0,
    data: ?[*]align(16384) u8 = null,

    fn convSlice(self: *const SlotCkpt) []f32 {
        const ptr: [*]f32 = @ptrCast(@alignCast(self.data.? + CKPT_CONV_OFF));
        return ptr[0..CONV_STATE_FLOATS];
    }

    fn swaSlice(self: *const SlotCkpt) []u16 {
        const ptr: [*]u16 = @ptrCast(@alignCast(self.data.? + CKPT_SWA_OFF));
        return ptr[0..SWA_CKPT_HALFS];
    }

    fn pagesSlice(self: *const SlotCkpt) []u32 {
        const ptr: [*]u32 = @ptrCast(@alignCast(self.data.? + CKPT_PAGES_OFF));
        return ptr[0..SLOT_MAX_PAGES];
    }

    fn digestsSlice(self: *const SlotCkpt) [][16]u8 {
        const ptr: [*][16]u8 = @ptrCast(@alignCast(self.data.? + CKPT_DIGESTS_OFF));
        return ptr[0..SLOT_MAX_PAGES];
    }
};

pub const Slot = struct {
    in_use: bool = false,
    warm: bool = false,
    owner_fd: i32 = -1,
    last_used_ns: u64 = 0,

    gpu_ptr: ?[*]align(16384) u8 = null,
    mtl_buf: Id = null,
    gpu_addr: u64 = 0,

    n_pages: u32 = 0,
    next_ckpt_slot: usize = 0,
    ckpts: [N_SLOT_CKPTS]SlotCkpt = @splat(.{}),
    prefix: Prefix = .{},

    pub fn swaPtr(self: *const Slot) [*]u16 {
        return @ptrCast(@alignCast(self.gpu_ptr.? + SLOT_SWA_OFFSET));
    }

    pub fn convPtr(self: *const Slot) [*]f32 {
        return @ptrCast(@alignCast(self.gpu_ptr.? + SLOT_CONV_OFFSET));
    }

    pub fn pageTable(self: *const Slot) [*]u32 {
        return @ptrCast(@alignCast(self.gpu_ptr.? + SLOT_PT_OFFSET));
    }

    pub fn swaGpu(self: *const Slot) u64 {
        return self.gpu_addr + SLOT_SWA_OFFSET;
    }

    pub fn convGpu(self: *const Slot) u64 {
        return self.gpu_addr + SLOT_CONV_OFFSET;
    }

    pub fn ptGpu(self: *const Slot) u64 {
        return self.gpu_addr + SLOT_PT_OFFSET;
    }
};

// Runtime-mmapped metadata backing KvPool so GlobalSlab stays < 1 MB
const PoolMeta = struct {
    slabs: [MAX_KV_SLABS]SlabEntry,
    refcnt: [MAX_KV_PAGES]u16,
    free_pages: [MAX_KV_PAGES]u32,
};

pub const KvPool = struct {
    meta_ptr: [*]align(16384) u8 = undefined,
    meta_len: usize = 0,
    meta: *PoolMeta = undefined,
    slots: []Slot = &.{},

    pool_hdr_ptr: [*]align(16384) u8 = undefined,
    pool_hdr_buf: Id = null,
    pool_hdr_gpu: u64 = 0,

    free_top: u32 = 0,
    active_slabs: u32 = 0,
    total_pages_used: u32 = 0,
    max_slabs: u32 = 64,
    max_slots: u32 = 16,
    max_pages_per_slot: u32 = 32,

    hooks: GpuHooks = undefined,

    pub fn initInPlace(
        self: *KvPool,
        max_seq: u32,
        max_slots: u32,
        max_slabs: u32,
        hooks: GpuHooks,
    ) !void {
        const clamped_slots: u32 = @max(1, @min(max_slots, 256));
        const clamped_slabs: u32 = @max(1, @min(max_slabs, MAX_KV_SLABS));
        const meta_raw = @sizeOf(PoolMeta) + @as(usize, clamped_slots) * @sizeOf(Slot) + 64;
        const meta_len = std.mem.alignForward(usize, meta_raw, 16384);
        const raw = mmapAnon(meta_len) orelse return error.PoolMetaAllocFailed;
        errdefer munmapAnon(raw, meta_len);

        const hdr_raw = mmapAnon(POOL_HDR_BYTES) orelse return error.PoolHdrAllocFailed;
        errdefer munmapAnon(hdr_raw, POOL_HDR_BYTES);
        @memset(hdr_raw[0..POOL_HDR_BYTES], 0);
        const hdr_pin = hooks.pin(hooks.ctx, hdr_raw, POOL_HDR_BYTES) orelse return error.PoolHdrPinFailed;

        self.meta_ptr = raw;
        self.meta_len = meta_len;
        self.meta = @ptrCast(@alignCast(raw));
        const slots_off = std.mem.alignForward(usize, @sizeOf(PoolMeta), @alignOf(Slot));
        const slots_ptr: [*]Slot = @ptrCast(@alignCast(raw + slots_off));
        self.slots = slots_ptr[0..clamped_slots];
        for (0..MAX_KV_SLABS) |i| self.meta.slabs[i] = .{};
        @memset(&self.meta.refcnt, 0);
        for (self.slots) |*s| s.* = .{};

        self.pool_hdr_ptr = hdr_raw;
        self.pool_hdr_buf = hdr_pin.mtl_buf;
        self.pool_hdr_gpu = hdr_pin.gpu_addr;

        self.free_top = 0;
        self.active_slabs = 0;
        self.total_pages_used = 0;
        self.max_slabs = clamped_slabs;
        self.max_slots = clamped_slots;
        self.max_pages_per_slot = @intCast((@as(usize, max_seq) + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
        self.hooks = hooks;

        // Pre-warm Slot 0 and 1 KV slab so single-agent startup is instant
        try self.ensureSlotGpu(&self.slots[0]);
        self.slots[0].warm = true;
    }

    pub fn deinit(self: *KvPool) void {
        for (self.slots) |*s| self.destroySlot(s);
        for (0..MAX_KV_SLABS) |i| {
            if (self.meta.slabs[i].ptr) |p| {
                self.hooks.unpin(self.hooks.ctx, self.meta.slabs[i].mtl_buf);
                munmapAnon(p, KV_SLAB_BYTES);
                self.meta.slabs[i] = .{};
            }
        }
        self.hooks.unpin(self.hooks.ctx, self.pool_hdr_buf);
        munmapAnon(self.pool_hdr_ptr, POOL_HDR_BYTES);
        munmapAnon(self.meta_ptr, self.meta_len);
    }

    pub fn slabGpuTable(self: *const KvPool) [*]u64 {
        return @ptrCast(@alignCast(self.pool_hdr_ptr + POOL_SLABS_OFFSET));
    }

    pub fn setBdecWorkGpu(self: *KvPool, split_gpu: u64, cand_gpu: u64) void {
        const sp: *u64 = @ptrCast(@alignCast(self.pool_hdr_ptr + POOL_SPLIT_PTR_OFFSET));
        const cp: *u64 = @ptrCast(@alignCast(self.pool_hdr_ptr + POOL_CAND_PTR_OFFSET));
        sp.* = split_gpu;
        cp.* = cand_gpu;
    }

    pub fn bank(self: *const KvPool, idx: usize) *BatchBank {
        const off = if (idx == 0) POOL_BANK0_OFFSET else POOL_BANK1_OFFSET;
        return @ptrCast(@alignCast(self.pool_hdr_ptr + off));
    }

    pub fn bankGpuAddr(self: *const KvPool, idx: usize) u64 {
        return self.pool_hdr_gpu + (if (idx == 0) POOL_BANK0_OFFSET else POOL_BANK1_OFFSET);
    }

    pub fn liveKvBytes(self: *const KvPool) usize {
        return @as(usize, self.active_slabs) * KV_SLAB_BYTES;
    }

    pub fn liveSlotStateBytes(self: *const KvPool) usize {
        var n: usize = 0;
        for (self.slots) |s| if (s.gpu_ptr != null) {
            n += SLOT_GPU_BYTES;
        };
        return n;
    }

    pub fn ensureSlotGpu(self: *KvPool, s: *Slot) !void {
        if (s.gpu_ptr != null) return;
        const ptr = mmapAnon(SLOT_GPU_BYTES) orelse return error.SlotAllocFailed;
        const pin = self.hooks.pin(self.hooks.ctx, ptr, SLOT_GPU_BYTES) orelse {
            munmapAnon(ptr, SLOT_GPU_BYTES);
            return error.SlotPinFailed;
        };
        s.gpu_ptr = ptr;
        s.mtl_buf = pin.mtl_buf;
        s.gpu_addr = pin.gpu_addr;
        @memset(s.convPtr()[0..CONV_STATE_FLOATS], 0.0);
        @memset(s.pageTable()[0..SLOT_MAX_PAGES], INVALID_PAGE);
        s.n_pages = 0;
        s.prefix.len = 0;
    }

    pub fn resetSlot(self: *KvPool, slot_idx: usize) void {
        const s = &self.slots[slot_idx];
        self.releaseSlotPages(s, 0);
        self.clearSlotCkpts(s);
        s.prefix.len = 0;
        s.next_ckpt_slot = 0;
        if (s.gpu_ptr != null) {
            @memset(s.convPtr()[0..CONV_STATE_FLOATS], 0.0);
        }
    }

    pub fn destroySlot(self: *KvPool, s: *Slot) void {
        self.releaseSlotPages(s, 0);
        self.clearSlotCkpts(s);
        if (s.gpu_ptr) |p| {
            self.hooks.unpin(self.hooks.ctx, s.mtl_buf);
            munmapAnon(p, SLOT_GPU_BYTES);
            s.gpu_ptr = null;
            s.mtl_buf = null;
            s.gpu_addr = 0;
        }
        s.in_use = false;
        s.warm = false;
        s.owner_fd = -1;
        s.prefix.len = 0;
    }

    /// Acquire a slot for a new request:
    /// 1. Idle warm slot with the longest prefix match (preferring same owner_fd on tie).
    /// 2. Any never-allocated slot (lazy mmap up to max_slots).
    /// 3. Least-recently-used idle warm slot.
    pub fn acquireSlot(self: *KvPool, prompt: []const u32, owner_fd: i32, now_ns: u64) !usize {
        var best_match_idx: ?usize = null;
        var best_match_len: u32 = 0;
        var best_match_same_fd: bool = false;

        var empty_warm_idx: ?usize = null;
        var free_cold_idx: ?usize = null;
        var lru_idle_idx: ?usize = null;
        var lru_time: u64 = std.math.maxInt(u64);

        for (self.slots, 0..) |*s, i| {
            if (s.in_use) continue;
            if (!s.warm) {
                if (free_cold_idx == null) free_cold_idx = i;
                continue;
            }
            if (s.prefix.len == 0) {
                if (empty_warm_idx == null) empty_warm_idx = i;
                continue;
            }
            const m = self.estimateSlotMatch(s, prompt);
            const same_fd = (owner_fd >= 0 and s.owner_fd == owner_fd);
            if (m > best_match_len or (m == best_match_len and m > 0 and same_fd and !best_match_same_fd)) {
                best_match_len = m;
                best_match_idx = i;
                best_match_same_fd = same_fd;
            }
            if (s.last_used_ns < lru_time) {
                lru_time = s.last_used_ns;
                lru_idle_idx = i;
            }
        }

        const chosen: usize = blk: {
            if (best_match_idx) |idx| {
                if (best_match_len > 0) break :blk idx;
            }
            if (empty_warm_idx) |idx| break :blk idx;
            if (free_cold_idx) |idx| break :blk idx;
            if (lru_idle_idx) |idx| break :blk idx;
            return error.NoFreeSlot;
        };

        const s = &self.slots[chosen];
        try self.ensureSlotGpu(s);
        s.in_use = true;
        s.warm = true;
        s.owner_fd = owner_fd;
        s.last_used_ns = now_ns;
        return chosen;
    }

    pub fn releaseSlot(self: *KvPool, slot_idx: usize, now_ns: u64) void {
        const s = &self.slots[slot_idx];
        s.in_use = false;
        s.last_used_ns = now_ns;
    }

    /// Evict warm idle slots (except Slot 0) that have been idle longer than `idle_ns`.
    pub fn evictIdleSlots(self: *KvPool, now_ns: u64, idle_ns: u64) void {
        var evicted = false;
        for (self.slots[1..]) |*s| {
            if (!s.in_use and s.warm and now_ns -| s.last_used_ns >= idle_ns) {
                self.destroySlot(s);
                evicted = true;
            }
        }
        if (evicted) self.reclaimEmptySlabs();
    }

    fn estimateSlotMatch(self: *const KvPool, s: *const Slot, prompt: []const u32) u32 {
        _ = self;
        if (prompt.len == 0 or s.prefix.len == 0) return 0;
        const matched = s.prefix.match(prompt);
        var best: u32 = if (matched == s.prefix.len) matched else 0;
        for (s.ckpts) |ck| {
            if (ck.valid and ck.pos > best and ck.pos < prompt.len) {
                if (Prefix.matchCheckpoint(prompt, matched, ck.pos, ck.digest)) {
                    best = ck.pos;
                }
            }
        }
        return best;
    }

    fn pageHostPtr(self: *const KvPool, phys_page: u32) [*]u16 {
        const slab_idx = phys_page >> KV_SLAB_SHIFT;
        const in_slab = phys_page & KV_SLAB_MASK;
        const base = self.meta.slabs[slab_idx].ptr.?;
        return @ptrCast(@alignCast(base + @as(usize, in_slab) * KV_PAGE_BYTES));
    }

    pub fn allocPage(self: *KvPool) !u32 {
        if (self.free_top == 0) {
            try self.allocSlab();
        }
        self.free_top -= 1;
        const pg = self.meta.free_pages[self.free_top];
        const slab_idx = pg >> KV_SLAB_SHIFT;
        assert(self.meta.refcnt[pg] == 0);
        self.meta.refcnt[pg] = 1;
        self.meta.slabs[slab_idx].free_count -= 1;
        self.total_pages_used += 1;
        return pg;
    }

    fn allocSlab(self: *KvPool) !void {
        var slot_i: ?usize = null;
        for (0..self.max_slabs) |i| {
            if (self.meta.slabs[i].ptr == null) {
                slot_i = i;
                break;
            }
        }
        const slab_idx = slot_i orelse return error.KvOutOfMemory;
        const ptr = mmapAnon(KV_SLAB_BYTES) orelse return error.KvOutOfMemory;
        const pin = self.hooks.pin(self.hooks.ctx, ptr, KV_SLAB_BYTES) orelse {
            munmapAnon(ptr, KV_SLAB_BYTES);
            return error.KvOutOfMemory;
        };
        self.meta.slabs[slab_idx] = .{
            .ptr = ptr,
            .mtl_buf = pin.mtl_buf,
            .gpu_addr = pin.gpu_addr,
            .free_count = KV_SLAB_PAGES,
        };
        self.slabGpuTable()[slab_idx] = pin.gpu_addr;
        self.active_slabs += 1;

        const base_pg: u32 = @intCast(slab_idx << KV_SLAB_SHIFT);
        var k: usize = KV_SLAB_PAGES;
        while (k > 0) {
            k -= 1;
            self.meta.free_pages[self.free_top] = base_pg + @as(u32, @intCast(k));
            self.free_top += 1;
        }
    }

    pub fn retainPage(self: *KvPool, phys_page: u32) void {
        assert(phys_page < MAX_KV_PAGES and self.meta.refcnt[phys_page] > 0);
        self.meta.refcnt[phys_page] += 1;
    }

    pub fn releasePage(self: *KvPool, phys_page: u32) void {
        if (phys_page == INVALID_PAGE) return;
        assert(phys_page < MAX_KV_PAGES and self.meta.refcnt[phys_page] > 0);
        self.meta.refcnt[phys_page] -= 1;
        if (self.meta.refcnt[phys_page] == 0) {
            self.meta.free_pages[self.free_top] = phys_page;
            self.free_top += 1;
            const slab_idx = phys_page >> KV_SLAB_SHIFT;
            self.meta.slabs[slab_idx].free_count += 1;
            self.total_pages_used -= 1;
        }
    }

    pub fn reclaimEmptySlabs(self: *KvPool) void {
        if (self.active_slabs <= 1) return;
        var dst: u32 = 0;
        var reclaimed_any = false;
        var to_free: [MAX_KV_SLABS]bool = @splat(false);
        for (0..self.max_slabs) |i| {
            if (self.active_slabs <= 1) break;
            if (self.meta.slabs[i].ptr != null and self.meta.slabs[i].free_count == KV_SLAB_PAGES) {
                to_free[i] = true;
                self.active_slabs -= 1;
                reclaimed_any = true;
            }
        }
        if (!reclaimed_any) return;
        for (0..self.free_top) |i| {
            const pg = self.meta.free_pages[i];
            if (!to_free[pg >> KV_SLAB_SHIFT]) {
                self.meta.free_pages[dst] = pg;
                dst += 1;
            }
        }
        self.free_top = dst;
        for (0..self.max_slabs) |i| {
            if (to_free[i]) {
                const p = self.meta.slabs[i].ptr.?;
                self.hooks.unpin(self.hooks.ctx, self.meta.slabs[i].mtl_buf);
                munmapAnon(p, KV_SLAB_BYTES);
                self.meta.slabs[i] = .{};
                self.slabGpuTable()[i] = 0;
            }
        }
    }

    fn releaseSlotPages(self: *KvPool, s: *Slot, keep_pages: u32) void {
        if (s.gpu_ptr == null) {
            s.n_pages = 0;
            return;
        }
        const pt = s.pageTable();
        var i: u32 = keep_pages;
        while (i < s.n_pages) : (i += 1) {
            if (pt[i] != INVALID_PAGE) {
                self.releasePage(pt[i]);
                pt[i] = INVALID_PAGE;
            }
        }
        s.n_pages = @min(s.n_pages, keep_pages);
    }

    fn clearCkpt(self: *KvPool, ck: *SlotCkpt) void {
        if (ck.valid) {
            const pages = ck.pagesSlice();
            for (0..ck.n_pages) |i| self.releasePage(pages[i]);
            ck.valid = false;
            ck.n_pages = 0;
        }
        if (ck.data) |d| {
            munmapAnon(d, CKPT_BYTES);
            ck.data = null;
        }
    }

    fn clearSlotCkpts(self: *KvPool, s: *Slot) void {
        for (&s.ckpts) |*ck| self.clearCkpt(ck);
    }

    /// Ensure all Global KV pages covering `[start_pos, start_pos + count)` are allocated
    /// and exclusively owned (refcnt == 1) by `slot_idx` (Copy-on-Write if shared).
    pub fn ensureWritableRange(self: *KvPool, slot_idx: usize, start_pos: u32, count: u32) !void {
        if (count == 0) return;
        const s = &self.slots[slot_idx];
        const first_pg: u32 = start_pos >> KV_PAGE_SHIFT;
        const last_pg: u32 = (start_pos + count - 1) >> KV_PAGE_SHIFT;
        assert(last_pg < self.max_pages_per_slot);
        const pt = s.pageTable();

        var pg: u32 = first_pg;
        while (pg <= last_pg) : (pg += 1) {
            const cur = if (pg < s.n_pages) pt[pg] else INVALID_PAGE;
            if (cur == INVALID_PAGE) {
                pt[pg] = try self.allocPage();
            } else if (self.meta.refcnt[cur] > 1) {
                const fresh = try self.allocPage();
                const keep_toks: usize = if (pg == first_pg) @intCast(start_pos & KV_PAGE_MASK) else 0;
                if (keep_toks > 0) {
                    const src = self.pageHostPtr(cur);
                    const dst = self.pageHostPtr(fresh);
                    const copy_halfs = keep_toks * D_KV;
                    for (0..KV_N_PLANES) |pl| {
                        const off = pl * KV_PLANE_HALFS;
                        @memcpy(dst[off .. off + copy_halfs], src[off .. off + copy_halfs]);
                    }
                }
                self.releasePage(cur);
                pt[pg] = fresh;
            }
            if (pg + 1 > s.n_pages) s.n_pages = pg + 1;
        }
    }

    pub fn saveCheckpoint(self: *KvPool, slot_idx: usize, pos: u32, tag: u8) void {
        const s = &self.slots[slot_idx];
        assert(pos == s.prefix.len);
        var ck_i: usize = s.next_ckpt_slot;
        for (0..N_SLOT_CKPTS) |i| {
            if (s.ckpts[i].valid and (s.ckpts[i].pos == pos or s.ckpts[i].tag == tag)) {
                ck_i = i;
                break;
            }
        }
        if (!s.ckpts[ck_i].valid or (s.ckpts[ck_i].pos != pos and s.ckpts[ck_i].tag != tag)) {
            s.next_ckpt_slot = (ck_i + 1) % N_SLOT_CKPTS;
        }
        const ck = &s.ckpts[ck_i];
        if (ck.valid) {
            const old_pages = ck.pagesSlice();
            for (0..ck.n_pages) |i| self.releasePage(old_pages[i]);
            ck.valid = false;
            ck.n_pages = 0;
        }
        if (ck.data == null) {
            ck.data = mmapAnon(CKPT_BYTES) orelse return;
        }

        const n_pages: u32 = @intCast((@as(usize, pos) + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
        const pt = s.pageTable();
        const dst_pages = ck.pagesSlice();
        for (0..n_pages) |i| {
            assert(i < s.n_pages and pt[i] != INVALID_PAGE);
            dst_pages[i] = pt[i];
            self.retainPage(pt[i]);
        }

        const full_blocks: usize = pos / KV_PAGE_TOKENS;
        if (full_blocks > 0) {
            @memcpy(ck.digestsSlice()[0..full_blocks], s.prefix.digests[0..full_blocks]);
        }

        @memcpy(ck.convSlice(), s.convPtr()[0..CONV_STATE_FLOATS]);

        const win_len: usize = @min(@as(usize, pos), gguf.SWA_WINDOW);
        if (win_len > 0) {
            const start_p: usize = @as(usize, pos) - win_len;
            const swa_live = s.swaPtr();
            const swa_dst = ck.swaSlice().ptr;
            for (0..(gguf.N_SWA_LAYERS * 2)) |plane| {
                const src_plane = swa_live + plane * (gguf.SWA_RING_CAP * D_KV);
                const dst_plane = swa_dst + plane * (gguf.SWA_WINDOW * D_KV);
                for (0..win_len) |wi| {
                    const ring_slot = (start_p + wi) & (gguf.SWA_RING_CAP - 1);
                    @memcpy(dst_plane[wi * D_KV .. (wi + 1) * D_KV], src_plane[ring_slot * D_KV .. (ring_slot + 1) * D_KV]);
                }
            }
        }

        ck.valid = true;
        ck.pos = pos;
        ck.tag = tag;
        ck.digest = s.prefix.checkpoint();
        ck.n_pages = n_pages;
    }

    pub fn preparePrefixReuse(self: *KvPool, slot_idx: usize, prompt: []const u32) u32 {
        if (prompt.len == 0) return 0;
        const s = &self.slots[slot_idx];

        // 1. Check exact continuation / local checkpoints on this slot
        const matched = s.prefix.match(prompt);
        var lcp_u32 = matched;
        for (s.ckpts) |ck| {
            if (ck.valid and Prefix.matchCheckpoint(prompt, matched, ck.pos, ck.digest)) {
                lcp_u32 = @max(lcp_u32, ck.pos);
            }
        }
        if (lcp_u32 == s.prefix.len and lcp_u32 > 0) {
            return lcp_u32;
        }

        var best_pos: u32 = 0;
        var best_local: ?usize = null;
        for (0..N_SLOT_CKPTS) |i| {
            if (s.ckpts[i].valid and s.ckpts[i].pos <= lcp_u32 and s.ckpts[i].pos > best_pos) {
                best_pos = s.ckpts[i].pos;
                best_local = i;
            }
        }

        // 2. Check cross-slot checkpoints (e.g. shared system+tools prompt across subagents!)
        var best_remote_slot: ?usize = null;
        var best_remote_ck: usize = 0;
        for (self.slots, 0..) |*other, oi| {
            if (oi == slot_idx or !other.warm) continue;
            for (other.ckpts, 0..) |ck, ci| {
                if (!ck.valid or ck.pos <= best_pos or ck.pos >= prompt.len) continue;
                if (Prefix.matchFull(prompt, ck.pos, ck.digestsSlice()[0 .. ck.pos / KV_PAGE_TOKENS], ck.digest)) {
                    best_pos = ck.pos;
                    best_remote_slot = oi;
                    best_remote_ck = ci;
                    best_local = null;
                }
            }
        }

        if (best_remote_slot) |oi| {
            const src_ck = &self.slots[oi].ckpts[best_remote_ck];
            self.releaseSlotPages(s, 0);
            self.clearSlotCkpts(s);
            self.restoreFromCkpt(s, src_ck, prompt);
            return best_pos;
        }

        // Invalidate local checkpoints beyond lcp_u32
        for (&s.ckpts) |*ck| {
            if (ck.valid and ck.pos > lcp_u32) self.clearCkpt(ck);
        }

        if (best_local) |ci| {
            const ck = &s.ckpts[ci];
            self.restoreFromCkpt(s, ck, prompt);
            return best_pos;
        }

        // Cold miss: release old pages and zero ShortConv
        self.releaseSlotPages(s, 0);
        @memset(s.convPtr()[0..CONV_STATE_FLOATS], 0.0);
        s.prefix.len = 0;
        return 0;
    }

    fn restoreFromCkpt(self: *KvPool, s: *Slot, ck: *const SlotCkpt, prompt: []const u32) void {
        const pt = s.pageTable();
        const ck_pages = ck.pagesSlice();
        // Retain target pages FIRST (in case ck belongs to `s` and shares pages with `s`)
        for (0..ck.n_pages) |i| self.retainPage(ck_pages[i]);
        self.releaseSlotPages(s, 0);
        for (0..ck.n_pages) |i| pt[i] = ck_pages[i];
        s.n_pages = ck.n_pages;

        @memcpy(s.convPtr()[0..CONV_STATE_FLOATS], ck.convSlice());

        const win_len: usize = @min(@as(usize, ck.pos), gguf.SWA_WINDOW);
        if (win_len > 0) {
            const start_p: usize = @as(usize, ck.pos) - win_len;
            const swa_live = s.swaPtr();
            const swa_src = ck.swaSlice().ptr;
            for (0..(gguf.N_SWA_LAYERS * 2)) |plane| {
                const dst_plane = swa_live + plane * (gguf.SWA_RING_CAP * D_KV);
                const src_plane = swa_src + plane * (gguf.SWA_WINDOW * D_KV);
                for (0..win_len) |wi| {
                    const ring_slot = (start_p + wi) & (gguf.SWA_RING_CAP - 1);
                    @memcpy(dst_plane[ring_slot * D_KV .. (ring_slot + 1) * D_KV], src_plane[wi * D_KV .. (wi + 1) * D_KV]);
                }
            }
        }

        s.prefix.restoreFrom(prompt, ck.pos, ck.digestsSlice()[0 .. ck.pos / KV_PAGE_TOKENS]);
    }
};

fn mmapAnon(len: usize) ?[*]align(16384) u8 {
    const raw = c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (raw == c.MAP_FAILED) return null;
    return @ptrCast(@alignCast(raw));
}

fn munmapAnon(ptr: [*]align(16384) u8, len: usize) void {
    const rc = c.munmap(@ptrCast(ptr), len);
    assert(rc == 0);
}

// ============================================================================
// Unit Tests: Paging, Refcounting, CoW, Cross-Slot Prefix Sharing, Slab Reclaim
// ============================================================================
test "paged KV pool: CoW, cross-slot checkpoint sharing, and slab reclamation" {
    const FakeGpu = struct {
        next_addr: u64 = 0x1000_0000,
        pinned: usize = 0,
        fn pin(ctx: *anyopaque, _: [*]align(16384) u8, len: usize) ?PinnedBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const a = self.next_addr;
            self.next_addr += len;
            self.pinned += 1;
            return .{ .mtl_buf = @ptrFromInt(a), .gpu_addr = a };
        }
        fn unpin(ctx: *anyopaque, _: Id) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.pinned -= 1;
        }
    };
    var fg: FakeGpu = .{};
    var pool: KvPool = .{};
    try pool.initInPlace(8192, 4, 4, .{ .ctx = &fg, .pin = FakeGpu.pin, .unpin = FakeGpu.unpin });
    defer pool.deinit();

    // Slot 0 prefills 300 tokens (1 full page + 44 tokens in page 1) and saves system_end ckpt
    var p1: [400]u32 = undefined;
    for (&p1, 0..) |*t, i| t.* = @intCast(100 + i);
    const s0 = try pool.acquireSlot(&p1, 10, 1);
    try std.testing.expectEqual(@as(usize, 0), s0);
    try pool.ensureWritableRange(s0, 0, 300);
    // Write a sentinel into page 0 and page 1 token 10
    pool.pageHostPtr(pool.slots[s0].pageTable()[0])[0] = 0x1234;
    pool.pageHostPtr(pool.slots[s0].pageTable()[1])[10 * D_KV] = 0x5678;
    for (0..300) |i| pool.slots[s0].prefix.record(@intCast(i), p1[i]);
    pool.saveCheckpoint(s0, 300, 1);
    try std.testing.expectEqual(@as(u32, 2), pool.total_pages_used);

    // Slot 1 arrives with same 300-token system prompt + different user suffix!
    var p2: [400]u32 = p1;
    for (300..400) |i| p2[i] = @intCast(9000 + i);
    const s1 = try pool.acquireSlot(&p2, 11, 2);
    try std.testing.expectEqual(@as(usize, 1), s1);
    const reused = pool.preparePrefixReuse(s1, &p2);
    try std.testing.expectEqual(@as(u32, 300), reused);
    // Page 0 and Page 1 are shared right now!
    try std.testing.expectEqual(pool.slots[s0].pageTable()[0], pool.slots[s1].pageTable()[0]);
    try std.testing.expectEqual(pool.slots[s0].pageTable()[1], pool.slots[s1].pageTable()[1]);

    // Writing at pos=300 on slot 1 triggers CoW on page 1 ONLY, preserving page 0 zero-copy!
    try pool.ensureWritableRange(s1, 300, 100);
    try std.testing.expectEqual(pool.slots[s0].pageTable()[0], pool.slots[s1].pageTable()[0]);
    try std.testing.expect(pool.slots[s0].pageTable()[1] != pool.slots[s1].pageTable()[1]);
    // Copied prefix token 10 of page 1 must be preserved!
    try std.testing.expectEqual(@as(u16, 0x5678), pool.pageHostPtr(pool.slots[s1].pageTable()[1])[10 * D_KV]);
    try std.testing.expectEqual(@as(u32, 3), pool.total_pages_used);

    pool.releaseSlot(s0, 3);
    pool.releaseSlot(s1, 4);
    // Evict idle slot 1
    pool.evictIdleSlots(100, 10);
    try std.testing.expect(!pool.slots[1].warm);
    try std.testing.expectEqual(@as(u32, 2), pool.total_pages_used);
}
