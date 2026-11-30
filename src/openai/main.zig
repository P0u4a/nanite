//! Generic OpenAI Chat Completions <-> Nanite NNT1 bridge entrypoint.

const std = @import("std");
const wire = @import("wire");
const http_server = @import("http_server");
const nnt1 = @import("nnt1_client");
const codec = @import("codec.zig");
const Io = std.Io;
const net = Io.net;
const http = std.http;
const json = std.json;
const Allocator = std.mem.Allocator;

const Config = struct {
    listen_host: []const u8 = "127.0.0.1",
    listen_port: u16 = 8081,
    nanite_host: []const u8 = "127.0.0.1",
    nanite_port: u16 = 8080,
    temp_override: ?f32 = null,
    top_k_override: ?u16 = null,
    repeat_penalty_override: ?f32 = null,
    default_max_tokens: u32 = 4096,
    enable_thinking: bool = true,
    reasoning_effort: ?wire.ReasoningEffort = null,
    spawn: bool = false,
    nanite_bin: []const u8 = "./zig-out/bin/nanite",
    max_seq: ?u32 = null,
    model_path: ?[]const u8 = null,
    verbose: bool = true,
};

const BridgeCtx = struct {
    io: Io,
    cfg: Config,
    nanite_addr: net.IpAddress,
    req_seq: std.atomic.Value(u64) = .init(1),
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    const cfg = parseArgs(init.minimal.args, gpa) catch |err| {
        if (err == error.HelpRequested) return;
        std.debug.print("[nanite-openai] argument error: {s}\n", .{@errorName(err)});
        return err;
    };

    const listen_addr = try net.IpAddress.parse(cfg.listen_host, cfg.listen_port);
    const nanite_addr = try net.IpAddress.parse(cfg.nanite_host, cfg.nanite_port);

    var child: ?std.process.Child = null;
    defer if (child) |*ch| ch.kill(io);

    if (cfg.spawn) {
        child = try spawnNanite(io, gpa, cfg);
        const info = nnt1.waitForReady(io, nanite_addr, 30_000) catch |err| {
            std.debug.print("[nanite-openai] Timed out waiting for Nanite on {s}:{d}: {s}\n", .{
                cfg.nanite_host, cfg.nanite_port, @errorName(err),
            });
            return err;
        };
        var id_buf: [32]u8 = undefined;
        std.debug.print("[nanite-openai] Connected to Nanite ({s}, arch={d}, ctx={d})\n", .{
            info.modelId(&id_buf), info.wire_arch, info.configured_ctx,
        });
    } else if (nnt1.queryInfo(io, nanite_addr)) |info| {
        var id_buf: [32]u8 = undefined;
        std.debug.print("[nanite-openai] Connected to Nanite ({s}, arch={d}, ctx={d})\n", .{
            info.modelId(&id_buf), info.wire_arch, info.configured_ctx,
        });
    } else |_| {
        std.debug.print("[nanite-openai] Warning: Nanite not yet reachable on {s}:{d}\n", .{
            cfg.nanite_host, cfg.nanite_port,
        });
    }

    std.debug.print(
        "[nanite-openai] OpenAI API listening on http://{s}:{d}/v1 -> NNT1 {s}:{d}\n",
        .{ cfg.listen_host, cfg.listen_port, cfg.nanite_host, cfg.nanite_port },
    );

    var ctx: BridgeCtx = .{
        .io = io,
        .cfg = cfg,
        .nanite_addr = nanite_addr,
    };
    try http_server.serve(io, gpa, listen_addr, &ctx, routeRequest);
}

fn spawnNanite(io: Io, gpa: Allocator, cfg: Config) !std.process.Child {
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(gpa);
    try argv.append(gpa, cfg.nanite_bin);
    try argv.append(gpa, "serve");
    try argv.append(gpa, "--port");
    var port_buf: [16]u8 = undefined;
    try argv.append(gpa, try std.fmt.bufPrint(&port_buf, "{d}", .{cfg.nanite_port}));
    var seq_buf: [16]u8 = undefined;
    if (cfg.max_seq) |ms| {
        try argv.append(gpa, "--max-seq");
        try argv.append(gpa, try std.fmt.bufPrint(&seq_buf, "{d}", .{ms}));
    }
    if (cfg.model_path) |mp| {
        try argv.append(gpa, "--model");
        try argv.append(gpa, mp);
    }
    std.debug.print("[nanite-openai] Spawning: {s} serve --port {d}\n", .{ cfg.nanite_bin, cfg.nanite_port });
    return std.process.spawn(io, .{ .argv = argv.items });
}

fn routeRequest(ctx: *BridgeCtx, req: *http.Server.Request, arena: Allocator, path: []const u8) !void {
    if (ctx.cfg.verbose) {
        std.debug.print("[nanite-openai] {s} {s}\n", .{ @tagName(req.head.method), path });
    }
    switch (req.head.method) {
        .GET => {
            if (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models")) {
                return handleModels(ctx, req, arena);
            }
            if (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/v1/health")) {
                return handleHealth(ctx, req, arena);
            }
            return http_server.sendErrorJson(req, arena, .not_found, "Not found", "not_found");
        },
        .POST => {
            if (std.mem.eql(u8, path, "/v1/chat/completions") or std.mem.eql(u8, path, "/chat/completions")) {
                return handleChatCompletions(ctx, req, arena);
            }
            return http_server.sendErrorJson(req, arena, .not_found, "Not found", "not_found");
        },
        else => return http_server.sendErrorJson(req, arena, .method_not_allowed, "Method not allowed", "invalid_request_error"),
    }
}

fn handleModels(ctx: *BridgeCtx, req: *http.Server.Request, arena: Allocator) !void {
    const info = nnt1.queryInfo(ctx.io, ctx.nanite_addr) catch {
        return http_server.sendErrorJson(req, arena, .service_unavailable, "Cannot reach Nanite server", "server_error");
    };
    var id_buf: [32]u8 = undefined;
    const body = try codec.formatModelsJson(
        arena,
        info.modelId(&id_buf),
        Io.Clock.real.now(ctx.io).toSeconds(),
        info.configured_ctx,
    );
    try http_server.sendJson(req, .ok, body);
}

fn handleHealth(ctx: *BridgeCtx, req: *http.Server.Request, arena: Allocator) !void {
    const info = nnt1.queryInfo(ctx.io, ctx.nanite_addr) catch {
        return http_server.sendErrorJson(req, arena, .service_unavailable, "Cannot reach Nanite server", "server_error");
    };
    var id_buf: [32]u8 = undefined;
    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    try jw.objectField("status");
    try jw.write("ok");
    try jw.objectField("model_id");
    try jw.write(info.modelId(&id_buf));
    try jw.objectField("wire_arch");
    try jw.write(info.wire_arch);
    try jw.objectField("configured_ctx");
    try jw.write(info.configured_ctx);
    try jw.endObject();
    try http_server.sendJson(req, .ok, out.written());
}

fn handleChatCompletions(ctx: *BridgeCtx, req: *http.Server.Request, arena: Allocator) !void {
    const info = nnt1.queryInfo(ctx.io, ctx.nanite_addr) catch {
        return http_server.sendErrorJson(req, arena, .service_unavailable, "Cannot reach Nanite server", "server_error");
    };

    const max_http_body: usize = @max(@as(usize, info.payload_limit) * 2, 16 * 1024 * 1024);
    const raw_body = http_server.readBody(req, arena, max_http_body) catch {
        return http_server.sendErrorJson(req, arena, .bad_request, "Request body too large or unreadable", "invalid_request_error");
    };

    const parsed = json.parseFromSlice(json.Value, arena, raw_body, .{}) catch {
        return http_server.sendErrorJson(req, arena, .bad_request, "Invalid JSON request body", "invalid_request_error");
    };
    if (parsed.value != .object) {
        return http_server.sendErrorJson(req, arena, .bad_request, "Request body must be a JSON object", "invalid_request_error");
    }
    const root = parsed.value.object;

    var id_buf: [32]u8 = undefined;
    const model_name = codec.getString(root, "model") orelse info.modelId(&id_buf);
    const stream = codec.getBool(root, "stream") orelse false;
    const include_usage = blk: {
        if (root.get("stream_options")) |so| {
            if (so == .object) break :blk codec.getBool(so.object, "include_usage") orelse true;
        }
        break :blk true;
    };

    const arch_defaults = info.defaultSampling();
    const temp: f32 = if (codec.getFloat(root, "temperature")) |t|
        @max(0.0, t)
    else
        ctx.cfg.temp_override orelse arch_defaults.temp;

    const top_k: u16 = if (codec.getU32(root, "top_k")) |tk|
        @intCast(@max(1, @min(64, tk)))
    else if (temp <= 1e-6)
        1
    else
        ctx.cfg.top_k_override orelse arch_defaults.top_k;

    const repeat_penalty: f32 = if (codec.getFloat(root, "repetition_penalty")) |rp|
        @max(0.1, rp)
    else
        ctx.cfg.repeat_penalty_override orelse arch_defaults.repeat_penalty;

    const req_max_tok = codec.getU32(root, "max_completion_tokens") orelse
        codec.getU32(root, "max_tokens") orelse ctx.cfg.default_max_tokens;
    const max_tokens: u32 = @min(@max(1, req_max_tok), @max(1, info.configured_ctx -| 1));

    const default_thinking_effort: wire.ReasoningEffort = if (info.wire_arch == 3) .xhigh else .medium;
    var effort: wire.ReasoningEffort = if (!ctx.cfg.enable_thinking)
        .none
    else
        ctx.cfg.reasoning_effort orelse default_thinking_effort;

    if (root.get("reasoning_effort")) |re_val| {
        if (re_val == .string) {
            effort = wire.parseReasoningEffort(re_val.string) orelse {
                return http_server.sendErrorJson(
                    req,
                    arena,
                    .bad_request,
                    "Invalid reasoning_effort (expected: none, low, medium, high, xhigh)",
                    "invalid_request_error",
                );
            };
        } else if (re_val != .null) {
            return http_server.sendErrorJson(
                req,
                arena,
                .bad_request,
                "reasoning_effort must be a string",
                "invalid_request_error",
            );
        }
    }
    if (codec.getBool(root, "enable_thinking")) |et| {
        if (!et) {
            effort = .none;
        } else if (effort == .none) {
            const fallback = ctx.cfg.reasoning_effort orelse default_thinking_effort;
            effort = if (fallback == .none) default_thinking_effort else fallback;
        }
    }

    const flags: u8 = wire.FLAG_EXTENDED_MESSAGES | wire.FLAG_NATIVE_ARGS | wire.reasoningFlags(effort);

    const built = codec.buildNnt1Payload(arena, root) catch |err| {
        const msg = try std.fmt.allocPrint(arena, "Failed to build NNT1 payload: {s}", .{@errorName(err)});
        return http_server.sendErrorJson(req, arena, .bad_request, msg, "invalid_request_error");
    };

    if (built.payload.len > info.payload_limit) {
        const msg = try std.fmt.allocPrint(
            arena,
            "Request payload ({d} B) exceeds Nanite limit ({d} B)",
            .{ built.payload.len, info.payload_limit },
        );
        return http_server.sendErrorJson(req, arena, .bad_request, msg, "invalid_request_error");
    }

    const params: nnt1.RequestParams = .{
        .payload = built.payload,
        .max_tokens = max_tokens,
        .temp = temp,
        .repeat_penalty = repeat_penalty,
        .top_k = top_k,
        .flags = flags,
    };
    return streamCompletion(ctx, req, arena, info, model_name, built.tools, params, stream, include_usage);
}

fn streamCompletion(
    ctx: *BridgeCtx,
    req: *http.Server.Request,
    arena: Allocator,
    info: nnt1.Info,
    model_name: []const u8,
    tools: []const codec.ToolMeta,
    params: nnt1.RequestParams,
    stream: bool,
    include_usage: bool,
) !void {
    const seq_num = ctx.req_seq.fetchAdd(1, .monotonic);
    const created = Io.Clock.real.now(ctx.io).toSeconds();
    const meta: codec.ChunkMeta = .{
        .id = try std.fmt.allocPrint(arena, "chatcmpl-{x:0>16}{x:0>8}", .{ @as(u64, @bitCast(created)), seq_num }),
        .created = created,
        .model = model_name,
    };

    var n_stream = nnt1.connect(ctx.io, ctx.nanite_addr) catch {
        return http_server.sendErrorJson(req, arena, .service_unavailable, "Failed to connect to Nanite", "server_error");
    };
    defer n_stream.close(ctx.io);

    nnt1.sendRequest(ctx.io, n_stream, params) catch {
        return http_server.sendErrorJson(req, arena, .service_unavailable, "Failed to send request to Nanite", "server_error");
    };

    var n_rbuf: [8192]u8 = undefined;
    var n_reader = n_stream.reader(ctx.io, &n_rbuf);
    var frame = nnt1.readFrame(&n_reader.interface, arena) catch {
        return http_server.sendErrorJson(req, arena, .bad_gateway, "Nanite closed connection unexpectedly", "server_error");
    };

    if (frame.kind == .err) {
        if (std.mem.eql(u8, frame.payload, "ContextOverflow")) {
            n_stream.close(ctx.io);
            const prompt_tokens = nnt1.countPromptTokens(ctx.io, ctx.nanite_addr, params.payload, params.flags, arena) catch {
                return http_server.sendErrorJson(req, arena, .bad_request, "ContextOverflow", "context_length_exceeded");
            };
            if (prompt_tokens >= info.configured_ctx) {
                const msg = try std.fmt.allocPrint(
                    arena,
                    "Prompt ({d} tokens) exceeds context window ({d})",
                    .{ prompt_tokens, info.configured_ctx },
                );
                return http_server.sendErrorJson(req, arena, .bad_request, msg, "context_length_exceeded");
            }
            var retry_params = params;
            retry_params.max_tokens = info.configured_ctx - prompt_tokens;
            n_stream = nnt1.connect(ctx.io, ctx.nanite_addr) catch {
                return http_server.sendErrorJson(req, arena, .service_unavailable, "Retry to Nanite failed", "server_error");
            };
            nnt1.sendRequest(ctx.io, n_stream, retry_params) catch {
                return http_server.sendErrorJson(req, arena, .service_unavailable, "Retry send failed", "server_error");
            };
            n_reader = n_stream.reader(ctx.io, &n_rbuf);
            frame = nnt1.readFrame(&n_reader.interface, arena) catch {
                return http_server.sendErrorJson(req, arena, .bad_gateway, "Nanite closed connection on retry", "server_error");
            };
            if (frame.kind == .err) {
                const msg = try std.fmt.allocPrint(arena, "Nanite error: {s}", .{frame.payload});
                return http_server.sendErrorJson(req, arena, .internal_server_error, msg, "server_error");
            }
        } else {
            const msg = try std.fmt.allocPrint(arena, "Nanite error: {s}", .{frame.payload});
            return http_server.sendErrorJson(req, arena, .bad_request, msg, "invalid_request_error");
        }
    }

    var sse_buf: [4096]u8 = undefined;
    var sse: ?http_server.SseStream = if (stream) try http_server.SseStream.begin(req, &sse_buf) else null;

    var sent_role = false;
    var full_text: Io.Writer.Allocating = .init(arena);
    var full_thinking: Io.Writer.Allocating = .init(arena);
    var completed_calls: std.ArrayList(codec.CompletedToolCall) = .empty;

    var cur_tc_name: ?[]const u8 = null;
    var cur_tc_params: std.ArrayList(codec.ParamEntry) = .empty;
    var cur_param_key: ?[]const u8 = null;
    var cur_param_buf: Io.Writer.Allocating = .init(arena);
    var cur_param_quoted = false;
    var tc_emitted: usize = 0;

    while (true) {
        switch (frame.kind) {
            .think_delta => if (frame.payload.len > 0) {
                if (sse) |*s| {
                    try s.sendData(try codec.formatSseTextDelta(arena, meta, &sent_role, "reasoning_content", frame.payload));
                } else {
                    try full_thinking.writer.writeAll(frame.payload);
                }
            },
            .text_delta => if (frame.payload.len > 0) {
                if (sse) |*s| {
                    try s.sendData(try codec.formatSseTextDelta(arena, meta, &sent_role, "content", frame.payload));
                } else {
                    try full_text.writer.writeAll(frame.payload);
                }
            },
            .tool_call_start => {
                cur_tc_name = frame.payload;
                cur_tc_params.clearRetainingCapacity();
                cur_param_key = null;
                cur_param_buf = .init(arena);
                cur_param_quoted = false;
            },
            .tool_param_start => {
                cur_param_key = frame.payload;
                cur_param_buf = .init(arena);
                cur_param_quoted = false;
            },
            .tool_param_quote => cur_param_quoted = true,
            .tool_param_delta => try cur_param_buf.writer.writeAll(frame.payload),
            .tool_param_end => {
                if (cur_tc_name != null and cur_param_key != null) {
                    try cur_tc_params.append(arena, .{
                        .key = cur_param_key.?,
                        .val = try arena.dupe(u8, cur_param_buf.written()),
                        .quoted = cur_param_quoted,
                    });
                }
                cur_param_key = null;
                cur_param_quoted = false;
            },
            .tool_call_end => {
                if (cur_tc_name) |sname| {
                    const formatted = try codec.formatToolArgsJson(arena, tools, sname, cur_tc_params.items);
                    const tc: codec.CompletedToolCall = .{
                        .id = try std.fmt.allocPrint(arena, "call_{x:0>12}", .{ctx.req_seq.fetchAdd(1, .monotonic)}),
                        .name = formatted.orig_name,
                        .arguments_json = formatted.args_json,
                    };
                    try completed_calls.append(arena, tc);
                    if (sse) |*s| {
                        try s.sendData(try codec.formatSseToolCallDelta(arena, meta, &sent_role, tc_emitted, tc));
                        tc_emitted += 1;
                    }
                }
                cur_tc_name = null;
                cur_tc_params.clearRetainingCapacity();
            },
            .done => {
                if (frame.payload.len != @sizeOf(wire.DoneStats)) return error.InvalidDoneFrame;
                const stats = std.mem.bytesToValue(wire.DoneStats, frame.payload[0..@sizeOf(wire.DoneStats)]);
                if (ctx.cfg.verbose) {
                    const p_ms = @as(f64, @floatFromInt(stats.prefill_ns)) / 1e6;
                    const d_s = @as(f64, @floatFromInt(stats.decode_ns)) / 1e9;
                    const tps = if (d_s > 0) @as(f64, @floatFromInt(stats.generated_tokens)) / d_s else 0.0;
                    std.debug.print(
                        "[nanite-openai] done: prompt={d} cached={d} gen={d} stop={d} prefill={d:.1}ms decode={d:.1} tok/s\n",
                        .{ stats.prompt_tokens, stats.cached_tokens, stats.generated_tokens, stats.stop_reason, p_ms, tps },
                    );
                }

                var finish_reason: []const u8 = switch (stats.stop_reason) {
                    @intFromEnum(wire.Stop.length) => "length",
                    @intFromEnum(wire.Stop.tool_calls) => "tool_calls",
                    else => "stop",
                };
                if (completed_calls.items.len > 0 and !std.mem.eql(u8, finish_reason, "length")) {
                    finish_reason = "tool_calls";
                }

                if (sse) |*s| {
                    try s.sendData(try codec.formatSseFinish(arena, meta, finish_reason));
                    if (include_usage) {
                        try s.sendData(try codec.formatSseUsage(arena, meta, stats));
                    }
                    try s.finish();
                } else {
                    const body = try codec.formatCompletionJson(
                        arena,
                        meta,
                        full_text.written(),
                        full_thinking.written(),
                        completed_calls.items,
                        finish_reason,
                        stats,
                    );
                    try http_server.sendJson(req, .ok, body);
                }
                return;
            },
            .err => {
                if (sse) |*s| {
                    try s.sendData(try codec.formatSseFinish(arena, meta, "stop"));
                    try s.finish();
                } else {
                    const msg = try std.fmt.allocPrint(arena, "Nanite error: {s}", .{frame.payload});
                    try http_server.sendErrorJson(req, arena, .internal_server_error, msg, "server_error");
                }
                return;
            },
            .info => {},
        }

        frame = nnt1.readFrame(&n_reader.interface, arena) catch return;
    }
}

fn parseArgs(args: std.process.Args, gpa: Allocator) !Config {
    var cfg: Config = .{};
    var it = try args.iterateAllocator(gpa);
    defer it.deinit();
    _ = it.next();

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            printHelp();
            return error.HelpRequested;
        } else if (std.mem.eql(u8, arg, "--host")) {
            cfg.listen_host = try gpa.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--port")) {
            cfg.listen_port = try std.fmt.parseUnsigned(u16, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--nanite-host")) {
            cfg.nanite_host = try gpa.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--nanite-port")) {
            cfg.nanite_port = try std.fmt.parseUnsigned(u16, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--temp")) {
            cfg.temp_override = try std.fmt.parseFloat(f32, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--top-k")) {
            cfg.top_k_override = try std.fmt.parseUnsigned(u16, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--repeat-penalty")) {
            cfg.repeat_penalty_override = try std.fmt.parseFloat(f32, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--max-tokens")) {
            cfg.default_max_tokens = try std.fmt.parseUnsigned(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--no-thinking")) {
            cfg.enable_thinking = false;
            cfg.reasoning_effort = .none;
        } else if (std.mem.eql(u8, arg, "--reasoning-effort")) {
            const val = it.next() orelse return error.MissingArgValue;
            const parsed_effort = wire.parseReasoningEffort(val) orelse return error.InvalidReasoningEffort;
            cfg.reasoning_effort = parsed_effort;
            cfg.enable_thinking = parsed_effort != .none;
        } else if (std.mem.eql(u8, arg, "--spawn")) {
            cfg.spawn = true;
        } else if (std.mem.eql(u8, arg, "--nanite-bin")) {
            cfg.nanite_bin = try gpa.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--max-seq")) {
            cfg.max_seq = try std.fmt.parseUnsigned(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--model")) {
            cfg.model_path = try gpa.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "-q") or std.mem.eql(u8, arg, "--quiet")) {
            cfg.verbose = false;
        } else {
            return error.UnknownArgument;
        }
    }
    return cfg;
}

fn printHelp() void {
    std.debug.print(
        \\nanite-openai — Generic OpenAI Chat Completions <-> Nanite NNT1 bridge
        \\
        \\Options:
        \\  --host <ip>              HTTP listen host (default: 127.0.0.1)
        \\  --port <port>            HTTP listen port (default: 8081)
        \\  --nanite-host <ip>       Nanite NNT1 host (default: 127.0.0.1)
        \\  --nanite-port <port>     Nanite NNT1 port (default: 8080)
        \\  --temp <float>           Override default temperature (default: model-appropriate)
        \\  --top-k <u16>            Override default top_k (default: model-appropriate)
        \\  --repeat-penalty <float> Override default repeat penalty (default: model-appropriate)
        \\  --max-tokens <u32>       Default max completion tokens (default: 4096)
        \\  --no-thinking            Disable thinking by default
        \\  --reasoning-effort <lvl> Default reasoning effort: none|low|medium|high|xhigh
        \\  --spawn                  Spawn and manage `nanite serve` as a child process
        \\  --nanite-bin <path>      Path to nanite binary for --spawn (default: ./zig-out/bin/nanite)
        \\  --max-seq <u32>          --max-seq passed to nanite when using --spawn
        \\  --model <path>           --model passed to nanite when using --spawn
        \\  -q, --quiet              Suppress per-request logs
        \\  -h, --help               Show this help
        \\
    , .{});
}
