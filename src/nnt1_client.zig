//! Reusable NNT1 binary TCP client for Nanite servers.

const std = @import("std");
const wire = @import("wire");
const http_server = @import("http_server");
const Io = std.Io;
const net = Io.net;
const Allocator = std.mem.Allocator;

pub const Info = struct {
    wire_arch: u32,
    configured_ctx: u32,
    model_ctx: u32,
    payload_limit: u32,
    msg_limit: u32,
    tool_limit: u32,

    pub fn modelId(self: Info, buf: []u8) []const u8 {
        return switch (self.wire_arch) {
            1 => "gemma4-e4b",
            2 => "lfm3-1.7b",
            3 => "bonsai-2.5-27b",
            else => std.fmt.bufPrint(buf, "nanite-arch-{d}", .{self.wire_arch}) catch "nanite",
        };
    }

    pub fn defaultSampling(self: Info) struct { temp: f32, top_k: u16, repeat_penalty: f32 } {
        return switch (self.wire_arch) {
            1 => .{ .temp = 0.7, .top_k = 64, .repeat_penalty = 1.0 },
            2 => .{ .temp = 0.1, .top_k = 50, .repeat_penalty = 1.1 },
            3 => .{ .temp = 1.0, .top_k = 20, .repeat_penalty = 1.0 },
            else => .{ .temp = 0.3, .top_k = 40, .repeat_penalty = 1.05 },
        };
    }
};

pub const Frame = struct {
    kind: wire.FrameKind,
    payload: []u8,
};

pub const RequestParams = struct {
    payload: []const u8,
    max_tokens: u32,
    temp: f32,
    repeat_penalty: f32,
    top_k: u16,
    flags: u8,
};

pub fn connect(io: Io, addr: net.IpAddress) !net.Stream {
    const stream = try addr.connect(io, .{ .mode = .stream, .protocol = .tcp });
    http_server.setTcpNoDelay(stream);
    return stream;
}

pub fn sendRequest(io: Io, stream: net.Stream, params: RequestParams) !void {
    var wbuf: [4096]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    const hdr: wire.RequestHeader = .{
        .magic = wire.MAGIC,
        .payload_bytes = @intCast(params.payload.len),
        .max_tokens = params.max_tokens,
        .temp = params.temp,
        .repeat_penalty = params.repeat_penalty,
        .top_k = params.top_k,
        .flags = params.flags,
        .n_msgs = 0,
    };
    try sw.interface.writeAll(std.mem.asBytes(&hdr));
    if (params.payload.len > 0) try sw.interface.writeAll(params.payload);
    try sw.interface.flush();
}

pub fn readFrame(reader: *Io.Reader, arena: Allocator) !Frame {
    var fhdr: [4]u8 = undefined;
    try reader.readSliceAll(&fhdr);
    const kind = std.enums.fromInt(wire.FrameKind, fhdr[0]) orelse return error.UnknownFrame;
    const flen: usize = @as(usize, fhdr[2]) | (@as(usize, fhdr[3]) << 8);
    const payload = try arena.alloc(u8, flen);
    if (flen > 0) try reader.readSliceAll(payload);
    return .{ .kind = kind, .payload = payload };
}

pub fn queryInfo(io: Io, addr: net.IpAddress) !Info {
    const stream = try connect(io, addr);
    defer stream.close(io);

    try sendRequest(io, stream, .{
        .payload = &.{},
        .max_tokens = 0,
        .temp = 0.0,
        .repeat_penalty = 0.0,
        .top_k = 0,
        .flags = wire.FLAG_INFO,
    });

    var rbuf: [256]u8 = undefined;
    var sr = stream.reader(io, &rbuf);

    var fhdr: [4]u8 = undefined;
    try sr.interface.readSliceAll(&fhdr);
    const kind = std.enums.fromInt(wire.FrameKind, fhdr[0]) orelse return error.UnknownFrame;
    const flen: usize = @as(usize, fhdr[2]) | (@as(usize, fhdr[3]) << 8);
    if (kind != .info or flen != 24) return error.InvalidInfoFrame;

    var raw: [24]u8 = undefined;
    try sr.interface.readSliceAll(&raw);
    return .{
        .wire_arch = std.mem.readInt(u32, raw[0..4], .little),
        .configured_ctx = std.mem.readInt(u32, raw[4..8], .little),
        .model_ctx = std.mem.readInt(u32, raw[8..12], .little),
        .payload_limit = std.mem.readInt(u32, raw[12..16], .little),
        .msg_limit = std.mem.readInt(u32, raw[16..20], .little),
        .tool_limit = std.mem.readInt(u32, raw[20..24], .little),
    };
}

pub fn waitForReady(io: Io, addr: net.IpAddress, timeout_ms: u64) !Info {
    const start = Io.Clock.awake.now(io);
    const limit_ns: i96 = @as(i96, timeout_ms) * 1_000_000;
    while (true) {
        if (queryInfo(io, addr)) |info| return info else |err| {
            const elapsed = start.durationTo(Io.Clock.awake.now(io)).toNanoseconds();
            if (elapsed >= limit_ns) return err;
            try Io.Clock.Duration.sleep(.{ .clock = .awake, .raw = .fromMilliseconds(100) }, io);
        }
    }
}

pub fn countPromptTokens(io: Io, addr: net.IpAddress, payload: []const u8, flags: u8, arena: Allocator) !u32 {
    const stream = try connect(io, addr);
    defer stream.close(io);

    const clean_flags = if ((flags & wire.FLAG_REASONING_MASK) == wire.FLAG_INFO)
        flags & ~wire.FLAG_INFO
    else
        flags;

    try sendRequest(io, stream, .{
        .payload = payload,
        .max_tokens = 0,
        .temp = 0.0,
        .repeat_penalty = 1.0,
        .top_k = 1,
        .flags = clean_flags | wire.FLAG_COUNT_ONLY,
    });

    var rbuf: [512]u8 = undefined;
    var sr = stream.reader(io, &rbuf);
    const frame = try readFrame(&sr.interface, arena);
    if (frame.kind == .done and frame.payload.len == @sizeOf(wire.DoneStats)) {
        const stats = std.mem.bytesToValue(wire.DoneStats, frame.payload[0..@sizeOf(wire.DoneStats)]);
        return stats.prompt_tokens;
    }
    return error.CountFailed;
}
