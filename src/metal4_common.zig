const std = @import("std");
pub const sampling_audit = @import("sampling_audit.zig");
pub const arena = @import("arena.zig");

pub const Id = ?*anyopaque;
pub const Sel = ?*anyopaque;
pub const Class = ?*anyopaque;

pub extern "c" fn MTLCreateSystemDefaultDevice() Id;
pub extern "c" fn objc_getClass(name: [*:0]const u8) Class;
pub extern "c" fn sel_registerName(name: [*:0]const u8) Sel;
pub extern "c" fn objc_msgSend() void;
pub extern "c" fn objc_autoreleasePoolPush() *anyopaque;
pub extern "c" fn objc_autoreleasePoolPop(pool: *anyopaque) void;

pub const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

pub const MTLResourceStorageModeShared: usize = 0;
pub const MTLPurgeableStateEmpty: usize = 4;
pub const MTLLanguageVersion4_0: usize = (4 << 16) + 0;
pub const MTLMathModeFast: isize = 2;
pub const MTLStageDispatch: usize = @as(usize, 1) << 27;
pub const MTL4VisibilityOptionDevice: usize = 1 << 0;
pub const MTL4VisibilityOptionResourceAlias: usize = 1 << 1;

/// Always-on control-plane assertion (remains active in ReleaseSmall/ReleaseFast).
/// An ended but unsubmitted Metal 4 command buffer still owns allocator
/// storage. Release it before the next reset of its allocator. Only needed
/// when EOS/cancellation leaves a speculative CPU encoding unused.
pub fn discardCommandBuffer(device: Id, buffer: *Id) void {
    msg0(void, buffer.*, "release");
    buffer.* = msg0(Id, device, "newCommandBuffer") orelse @panic("could not replace unused Metal command buffer");
}

pub inline fn assert(ok: bool) void {
    if (!ok) {
        @branchHint(.cold);
        @panic("nanite metal4 assertion failed");
    }
}

pub inline fn msg0(comptime Ret: type, recv: Id, sel_name: [*:0]const u8) Ret {
    const Fn = *const fn (Id, Sel) callconv(.c) Ret;
    const f: Fn = @ptrCast(&objc_msgSend);
    return f(recv, sel_registerName(sel_name));
}

pub inline fn msg1(
    comptime Ret: type,
    recv: Id,
    sel_name: [*:0]const u8,
    a0: anytype,
) Ret {
    const Fn = *const fn (Id, Sel, @TypeOf(a0)) callconv(.c) Ret;
    const f: Fn = @ptrCast(&objc_msgSend);
    return f(recv, sel_registerName(sel_name), a0);
}

pub inline fn msg2(
    comptime Ret: type,
    recv: Id,
    sel_name: [*:0]const u8,
    a0: anytype,
    a1: anytype,
) Ret {
    const Fn = *const fn (Id, Sel, @TypeOf(a0), @TypeOf(a1)) callconv(.c) Ret;
    const f: Fn = @ptrCast(&objc_msgSend);
    return f(recv, sel_registerName(sel_name), a0, a1);
}

pub inline fn msg3(
    comptime Ret: type,
    recv: Id,
    sel_name: [*:0]const u8,
    a0: anytype,
    a1: anytype,
    a2: anytype,
) Ret {
    const Fn = *const fn (
        Id,
        Sel,
        @TypeOf(a0),
        @TypeOf(a1),
        @TypeOf(a2),
    ) callconv(.c) Ret;
    const f: Fn = @ptrCast(&objc_msgSend);
    return f(recv, sel_registerName(sel_name), a0, a1, a2);
}

pub inline fn msg4(
    comptime Ret: type,
    recv: Id,
    sel_name: [*:0]const u8,
    a0: anytype,
    a1: anytype,
    a2: anytype,
    a3: anytype,
) Ret {
    const Fn = *const fn (
        Id,
        Sel,
        @TypeOf(a0),
        @TypeOf(a1),
        @TypeOf(a2),
        @TypeOf(a3),
    ) callconv(.c) Ret;
    const f: Fn = @ptrCast(&objc_msgSend);
    return f(recv, sel_registerName(sel_name), a0, a1, a2, a3);
}

pub fn nsString(utf8_z: [*:0]const u8) Id {
    const cls = objc_getClass("NSString");
    assert(cls != null);
    return msg1(Id, @ptrCast(cls), "stringWithUTF8String:", utf8_z);
}

pub fn allocInit(cls_name: [*:0]const u8) Id {
    const cls = objc_getClass(cls_name);
    assert(cls != null);
    const raw = msg0(Id, @ptrCast(cls), "alloc");
    assert(raw != null);
    return msg0(Id, raw, "init");
}

pub fn buildPso(
    compiler: Id,
    lib: Id,
    fn_name: [*:0]const u8,
    tg_threads: usize,
) !Id {
    assert(compiler != null);
    assert(lib != null);
    assert(tg_threads > 0);
    assert((tg_threads & 31) == 0);

    const fn_desc = allocInit("MTL4LibraryFunctionDescriptor");
    msg1(void, fn_desc, "setLibrary:", lib);
    msg1(void, fn_desc, "setName:", nsString(fn_name));

    const pso_desc = allocInit("MTL4ComputePipelineDescriptor");
    msg1(void, pso_desc, "setComputeFunctionDescriptor:", fn_desc);
    msg1(
        void,
        pso_desc,
        "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:",
        @as(i8, 1),
    );
    msg1(void, pso_desc, "setMaxTotalThreadsPerThreadgroup:", tg_threads);

    var ns_err: Id = null;
    const pso = msg3(
        Id,
        compiler,
        "newComputePipelineStateWithDescriptor:compilerTaskOptions:error:",
        pso_desc,
        @as(Id, null),
        &ns_err,
    ) orelse {
        printNsError(std.mem.span(fn_name), ns_err);
        return error.PipelineCreateFailed;
    };
    msg0(void, pso_desc, "release");
    msg0(void, fn_desc, "release");
    return pso;
}

pub inline fn encDispatch(
    enc: Id,
    pso: Id,
    at: Id,
    n_tgs: usize,
    tg_threads: usize,
) void {
    assert(n_tgs > 0);
    assert(tg_threads > 0);
    msg1(void, enc, "setComputePipelineState:", pso);
    msg1(void, enc, "setArgumentTable:", at);
    msg2(
        void,
        enc,
        "dispatchThreadgroups:threadsPerThreadgroup:",
        MTLSize{ .width = n_tgs, .height = 1, .depth = 1 },
        MTLSize{ .width = tg_threads, .height = 1, .depth = 1 },
    );
}

pub inline fn encDispatch2D(
    enc: Id,
    pso: Id,
    at: Id,
    nx: usize,
    ny: usize,
    tg_threads: usize,
) void {
    assert(nx > 0);
    assert(ny > 0);
    assert(tg_threads > 0);
    msg1(void, enc, "setComputePipelineState:", pso);
    msg1(void, enc, "setArgumentTable:", at);
    msg2(
        void,
        enc,
        "dispatchThreadgroups:threadsPerThreadgroup:",
        MTLSize{ .width = nx, .height = ny, .depth = 1 },
        MTLSize{ .width = tg_threads, .height = 1, .depth = 1 },
    );
}

pub inline fn encBarrier(enc: Id) void {
    msg3(
        void,
        enc,
        "barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:",
        MTLStageDispatch,
        MTLStageDispatch,
        MTL4VisibilityOptionDevice,
    );
}

pub fn printNsError(ctx: []const u8, err: Id) void {
    if (err) |e| {
        const desc = msg0(Id, e, "localizedDescription");
        if (desc) |d| {
            const cstr = msg0([*:0]const u8, d, "UTF8String");
            std.debug.print(
                "[Metal4 Error - {s}]: {s}\n",
                .{ ctx, std.mem.span(cstr) },
            );
            return;
        }
    }
    std.debug.print("[Metal4 Error - {s}]\n", .{ctx});
}
