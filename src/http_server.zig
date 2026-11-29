//! Reusable concurrent HTTP/1.1 + SSE server built on Zig 0.17 `std.Io` and `std.http.Server`.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const net = Io.net;
const http = std.http;
const json = std.json;
const Allocator = std.mem.Allocator;

pub fn setTcpNoDelay(stream: net.Stream) void {
    if (builtin.os.tag == .macos or builtin.os.tag == .linux) {
        const one: c_int = 1;
        _ = std.c.setsockopt(
            stream.socket.handle,
            std.c.IPPROTO.TCP,
            std.c.TCP.NODELAY,
            &one,
            @sizeOf(c_int),
        );
    }
}

/// Listen on `listen_addr` and dispatch each accepted connection concurrently
/// in an `Io.Group`. `handler` has signature:
///   `fn (ctx: @TypeOf(ctx), req: *http.Server.Request, arena: Allocator, path: []const u8) anyerror!void`
pub fn serve(
    io: Io,
    gpa: Allocator,
    listen_addr: net.IpAddress,
    ctx: anytype,
    comptime handler: anytype,
) !void {
    var tcp_server = try listen_addr.listen(io, .{ .reuse_address = true });
    defer tcp_server.deinit(io);

    const Ctx = @TypeOf(ctx);
    const Runner = struct {
        fn handleConn(c_io: Io, c_gpa: Allocator, c_ctx: Ctx, stream: net.Stream) Io.Cancelable!void {
            defer stream.close(c_io);
            setTcpNoDelay(stream);

            var rbuf: [16384]u8 = undefined;
            var wbuf: [16384]u8 = undefined;
            var sr = stream.reader(c_io, &rbuf);
            var sw = stream.writer(c_io, &wbuf);
            var server = http.Server.init(&sr.interface, &sw.interface);

            while (true) {
                var req = server.receiveHead() catch return;
                const keep_alive = req.head.keep_alive;
                var arena_state = std.heap.ArenaAllocator.init(c_gpa);
                defer arena_state.deinit();
                const arena = arena_state.allocator();

                const raw_target = req.head.target;
                const qpos = std.mem.indexOfScalar(u8, raw_target, '?') orelse raw_target.len;
                const path = arena.dupe(u8, raw_target[0..qpos]) catch return;

                handler(c_ctx, &req, arena, path) catch return;
                if (!keep_alive) return;
            }
        }
    };

    var group: Io.Group = .init;
    defer group.cancel(io);

    while (true) {
        const stream = tcp_server.accept(io) catch |err| switch (err) {
            error.Canceled => break,
            else => {
                std.debug.print("[http] accept error: {s}\n", .{@errorName(err)});
                continue;
            },
        };
        group.concurrent(io, Runner.handleConn, .{ io, gpa, ctx, stream }) catch |err| {
            std.debug.print("[http] spawn handler failed: {s}\n", .{@errorName(err)});
            stream.close(io);
        };
    }
}

pub fn readBody(req: *http.Server.Request, arena: Allocator, max_bytes: usize) ![]u8 {
    var body_buf: [8192]u8 = undefined;
    const reader = try req.readerExpectContinue(&body_buf);
    return reader.allocRemaining(arena, .limited(max_bytes));
}

pub fn sendJson(req: *http.Server.Request, status: http.Status, body: []const u8) !void {
    try req.respond(body, .{
        .status = status,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
}

pub fn sendErrorJson(
    req: *http.Server.Request,
    arena: Allocator,
    status: http.Status,
    message: []const u8,
    err_type: []const u8,
) !void {
    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    try jw.objectField("error");
    try jw.beginObject();
    try jw.objectField("message");
    try jw.write(message);
    try jw.objectField("type");
    try jw.write(err_type);
    try jw.endObject();
    try jw.endObject();
    try sendJson(req, status, out.written());
}

pub const SseStream = struct {
    bw: http.BodyWriter,

    pub fn begin(req: *http.Server.Request, buf: []u8) !SseStream {
        return .{
            .bw = try req.respondStreaming(buf, .{
                .respond_options = .{
                    .status = .ok,
                    .extra_headers = &.{
                        .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
                        .{ .name = "cache-control", .value = "no-cache" },
                    },
                },
            }),
        };
    }

    pub fn sendData(self: *SseStream, payload: []const u8) !void {
        try self.bw.writer.writeAll("data: ");
        try self.bw.writer.writeAll(payload);
        try self.bw.writer.writeAll("\n\n");
        try self.bw.flush();
    }

    pub fn finish(self: *SseStream) !void {
        try self.bw.writer.writeAll("data: [DONE]\n\n");
        try self.bw.end();
    }
};
