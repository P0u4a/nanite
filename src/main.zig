const std = @import("std");
const c = std.c;
const arch = @import("arch");
const gguf = arch.gguf;
const tok_mod = arch.tokenizer;
const metal4 = arch.metal4;
const proto = arch.protocol;
const wire = @import("wire");
const Workspace = @import("workspace.zig").Workspace;

pub const std_options: std.Options = .{
    .enable_segfault_handler = false,
};

inline fn assert(ok: bool) void {
    if (!ok) {
        @branchHint(.cold);
        @panic("nanite assertion failed");
    }
}

// ============================================================================
// Static Server Slab
// ============================================================================
const GlobalSlab = struct {
    tokenizer: tok_mod.Tokenizer,
    engine: metal4.Metal4Engine,
    parsed_req: proto.ParsedRequest,
};

var g_slab: GlobalSlab = undefined;
const permanent_bytes = @sizeOf(GlobalSlab) + metal4.SCRATCH_BYTES;
comptime {
    if (permanent_bytes >= 1_000_000) @compileError("Nanite permanent engine overhead must be < 1 MB");
}

fn maxPayload(max_seq: u32) usize {
    return @as(usize, max_seq) * 16 + 65536;
}

const CliConfig = struct {
    mode: enum { serve, bench, client, parity } = .serve,
    model_path: ?[*:0]const u8 = null,
    port: u16 = 8080,
    max_seq: u32 = 8192,
    client_prompt: []const u8 = "What is 2 + 2?",
};

pub fn main(init: std.process.Init.Minimal) !void {
    const cfg = try parseCliArgs(init.args.vector);
    if (cfg.mode == .client) {
        try runBinaryClient(cfg.port, cfg.client_prompt);
        return;
    }

    if (cfg.max_seq == 0 or cfg.max_seq > arch.MODEL_MAX_SEQ) {
        std.debug.print("--max-seq must be between 1 and {d} for " ++ arch.MODEL_LABEL ++ "\n", .{arch.MODEL_MAX_SEQ});
        return error.InvalidContextSize;
    }

    const t0 = nowNs();
    var model = try gguf.MappedModel.open(cfg.model_path);
    defer model.deinit();
    const t1 = nowNs();

    g_slab.tokenizer.initInPlace(&model);
    const t2 = nowNs();
    try g_slab.engine.initInPlace(&model, cfg.max_seq);
    const t3 = nowNs();

    printBootSummary(model.file_size, cfg.max_seq, t0, t1, t2, t3);

    switch (cfg.mode) {
        .bench => try runDiagnostics(false),
        .parity => try runDiagnostics(true),
        .serve => try runServer(cfg.port),
        .client => unreachable,
    }
}

fn parseCliArgs(argv: []const [*:0]const u8) !CliConfig {
    var cfg: CliConfig = .{};
    var i: usize = 1;
    while (i < argv.len) : (i += 1) {
        const arg = std.mem.span(argv[i]);
        if (std.mem.eql(u8, arg, "serve")) {
            cfg.mode = .serve;
        } else if (std.mem.eql(u8, arg, "bench")) {
            cfg.mode = .bench;
        } else if (std.mem.eql(u8, arg, "check") or std.mem.eql(u8, arg, "parity")) {
            cfg.mode = .parity;
        } else if (std.mem.eql(u8, arg, "client")) {
            cfg.mode = .client;
        } else if (std.mem.eql(u8, arg, "--model") or std.mem.eql(u8, arg, "-m")) {
            if (i + 1 >= argv.len) return error.MissingModelPath;
            i += 1;
            cfg.model_path = argv[i];
        } else if (std.mem.eql(u8, arg, "--port") or std.mem.eql(u8, arg, "-p")) {
            if (i + 1 < argv.len) {
                i += 1;
                cfg.port = try std.fmt.parseUnsigned(u16, std.mem.span(argv[i]), 10);
            }
        } else if (std.mem.eql(u8, arg, "--max-seq") or std.mem.eql(u8, arg, "-c")) {
            if (i + 1 < argv.len) {
                i += 1;
                cfg.max_seq = try std.fmt.parseUnsigned(u32, std.mem.span(argv[i]), 10);
            }
        } else if (arg.len > 0 and arg[0] != '-' and cfg.mode == .client) {
            cfg.client_prompt = arg;
        } else return error.UnknownArgument;
    }
    return cfg;
}

fn printBootSummary(
    file_size: usize,
    max_seq: u32,
    t0: u64,
    t1: u64,
    t2: u64,
    t3: u64,
) void {
    const boot_ms_x10: u64 = (t3 - t0) / 100_000;
    const open_ms_x10: u64 = (t1 - t0) / 100_000;
    const tok_ms_x10: u64 = (t2 - t1) / 100_000;
    const mtl_ms_x10: u64 = (t3 - t2) / 100_000;
    const mod_mib_x10: u64 = (@as(u64, file_size) * 10) / (1024 * 1024);
    const kv_mib_x10: u64 = (@as(u64, g_slab.engine.kv_bytes) * 10) / (1024 * 1024);
    const conv_mib_x100: u64 = (@as(u64, g_slab.engine.conv_total_bytes) * 100) / (1024 * 1024);
    const ovh_kib_x10: u64 =
        (@as(u64, permanent_bytes) * 10) / 1024;

    printStdout(
        "[nanite] Loaded " ++ arch.MODEL_LABEL ++
            " ({d}.{d} MiB zero-copy mmap) in {d}.{d} ms" ++
            " (gguf={d}.{d} tok={d}.{d} mtl4={d}.{d})\n" ++
            "[nanite] KV cache ({d} ctx): {d}.{d} MiB | " ++
            arch.STATE_LABEL ++ ": {d}.{d:0>2} MiB | Overhead: {d}.{d} KiB\n",
        .{
            mod_mib_x10 / 10,    mod_mib_x10 % 10,
            boot_ms_x10 / 10,    boot_ms_x10 % 10,
            open_ms_x10 / 10,    open_ms_x10 % 10,
            tok_ms_x10 / 10,     tok_ms_x10 % 10,
            mtl_ms_x10 / 10,     mtl_ms_x10 % 10,
            max_seq,             kv_mib_x10 / 10,
            kv_mib_x10 % 10,     conv_mib_x100 / 100,
            conv_mib_x100 % 100, ovh_kib_x10 / 10,
            ovh_kib_x10 % 10,
        },
    );
}

fn nowNs() u64 {
    var ts: c.timespec = undefined;
    const rc = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    assert(rc == 0);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn writeAllFd(fd: c.fd_t, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const rc = c.write(fd, data.ptr + off, data.len - off);
        if (rc <= 0) return false;
        off += @intCast(rc);
    }
    return true;
}

fn readExactFd(fd: c.fd_t, buf: []u8) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const rc = c.read(fd, buf.ptr + off, buf.len - off);
        if (rc <= 0) return false;
        off += @intCast(rc);
    }
    return true;
}

fn printStdout(comptime fmt: []const u8, args: anytype) void {
    var buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch |err| {
        std.debug.print("[nanite] stdout format overflow: {s}\n", .{@errorName(err)});
        return;
    };
    _ = writeAllFd(1, s);
}

// ============================================================================
// Core Inference Execution Pipeline (Prefill w/ Prefix Reuse + Decode)
// ============================================================================
const PrefillResult = struct {
    first_tok: u32,
    cached_reused: u32,
    prefill_ns: u64,
};

fn executeRequest(
    req: *const proto.ParsedRequest,
    emit_ctx: *anyopaque,
    emit_fn: proto.EmitFn,
    socket: ?*SocketEmitter,
    request_scratch: ?*?Workspace,
) !proto.DoneStats {
    if (req.n_msgs == 0) return error.EmptyPrompt;
    const hdr = req.hdr;
    if (!std.math.isFinite(hdr.temp) or hdr.temp < 0 or
        !std.math.isFinite(hdr.repeat_penalty) or hdr.repeat_penalty < 0) return error.InvalidSampling;
    const max_seq = g_slab.engine.max_seq;
    const workspace = try Workspace.open(@as(usize, max_seq) * @sizeOf(u32));
    var mapped = true;
    defer if (mapped) workspace.close();
    var bytes: []u8 = workspace.bytes;
    const tokens = Workspace.take(u32, &bytes, max_seq);
    var marks: proto.TemplateMarks = .{};
    const prompt_len = try proto.renderChatTokens(&g_slab.tokenizer, req, tokens, &marks);
    if (request_scratch) |ws| {
        ws.*.?.close();
        ws.* = null;
    }
    if (prompt_len == 0) return error.EmptyPrompt;
    try checkCancelled(socket);
    if (hdr.flags & wire.FLAG_COUNT_ONLY != 0) return .{
        .prompt_tokens = @intCast(prompt_len),
        .cached_tokens = 0,
        .generated_tokens = 0,
        .stop_reason = @backingInt(wire.Stop.counted),
        .prefill_ns = 0,
        .decode_ns = 0,
    };

    const remaining: u32 = max_seq - @as(u32, @intCast(prompt_len));
    const max_gen: u32 = if (hdr.max_tokens == 0) @min(512, remaining) else hdr.max_tokens;
    if (max_gen == 0 or max_gen > remaining) return error.ContextOverflow;
    if (hdr.flags & proto.FLAG_RESET_CACHE != 0) g_slab.engine.resetCache();
    const rep_pen: f32 = if (hdr.repeat_penalty == 0) 1.0 else hdr.repeat_penalty;
    const enable_thinking = hdr.flags & proto.FLAG_ENABLE_THINKING != 0;
    var parser = proto.StreamParser.init(enable_thinking and (marks.last_asst_think_pos > 0));
    parser.native_args = hdr.flags & wire.FLAG_NATIVE_ARGS != 0;

    const pre = try executePrefill(tokens[0..prompt_len], marks, hdr.temp, hdr.top_k, rep_pen, socket);
    workspace.close(); // no prompt token workspace during decode
    mapped = false;

    const cur_pos: u32 = @intCast(prompt_len);
    if (parser.feedToken(&g_slab.tokenizer, pre.first_tok, emit_ctx, emit_fn)) {
        g_slab.engine.saveConvCheckpoint(cur_pos, 3);
        return .{
            .prompt_tokens = @intCast(prompt_len),
            .cached_tokens = pre.cached_reused,
            .generated_tokens = 1,
            .stop_reason = @backingInt(parser.finish(.eos)),
            .prefill_ns = pre.prefill_ns,
            .decode_ns = 0,
        };
    }

    const dec = try runDecodeLoop(
        cur_pos,
        pre.first_tok,
        max_gen,
        hdr.temp,
        hdr.top_k,
        rep_pen,
        &parser,
        emit_ctx,
        emit_fn,
        socket,
    );
    return .{
        .prompt_tokens = @intCast(prompt_len),
        .cached_tokens = pre.cached_reused,
        .generated_tokens = dec.gen_count,
        .stop_reason = dec.stop_reason,
        .prefill_ns = pre.prefill_ns,
        .decode_ns = dec.decode_ns,
    };
}

fn executePrefill(
    prompt: []const u32,
    marks: proto.TemplateMarks,
    temp: f32,
    top_k: u32,
    rep_pen: f32,
    socket: ?*SocketEmitter,
) !PrefillResult {
    assert(prompt.len > 0);
    const t_start = nowNs();
    const start_idx: usize = @intCast(g_slab.engine.preparePrefixReuse(prompt));
    assert(start_idx < prompt.len);

    const sys_end: usize = marks.system_end_pos;
    const thk_end: usize = marks.last_asst_think_pos;
    const total_uncached: usize = prompt.len - start_idx;
    var eph_active = (total_uncached > metal4.EPH_THRESHOLD_B) and
        g_slab.engine.acquireEphemeralScratch(total_uncached);

    var cur_idx: usize = start_idx;
    var first_tok: u32 = 0;
    var pre_slot: usize = 0;
    var slot_ev: [2]u64 = .{ 0, 0 };
    errdefer {
        g_slab.engine.waitEvent(@max(slot_ev[0], slot_ev[1]));
        if (eph_active) g_slab.engine.releaseEphemeralScratch();
        g_slab.engine.resetCache();
    }

    while (cur_idx < prompt.len) {
        try checkCancelled(socket);
        if (prompt.len - cur_idx == 1) {
            g_slab.engine.waitEvent(@max(slot_ev[0], slot_ev[1]));
            slot_ev = .{ 0, 0 };
            if (eph_active) {
                g_slab.engine.releaseEphemeralScratch();
                eph_active = false;
            }
            first_tok = g_slab.engine.decodeStep(
                @intCast(cur_idx),
                prompt[cur_idx],
                temp,
                top_k,
                rep_pen,
            );
            cur_idx = prompt.len;
        } else if (eph_active) {
            cur_idx = stepEphPrefill(
                prompt,
                cur_idx,
                sys_end,
                thk_end,
                temp,
                top_k,
                rep_pen,
                &pre_slot,
                &slot_ev,
                &first_tok,
            );
        } else {
            cur_idx = stepStaticPrefill(
                prompt,
                cur_idx,
                sys_end,
                thk_end,
                temp,
                top_k,
                rep_pen,
                &pre_slot,
                &slot_ev,
                &first_tok,
            );
        }
        savePrefillCheckpoints(cur_idx, sys_end, thk_end, &slot_ev);
    }

    if (eph_active) {
        g_slab.engine.waitEvent(@max(slot_ev[0], slot_ev[1]));
        g_slab.engine.releaseEphemeralScratch();
        eph_active = false;
    }
    try checkCancelled(socket);
    return .{
        .first_tok = first_tok,
        .cached_reused = @intCast(start_idx),
        .prefill_ns = nowNs() - t_start,
    };
}

fn savePrefillCheckpoints(
    cur_idx: usize,
    sys_end: usize,
    thk_end: usize,
    slot_ev: *[2]u64,
) void {
    const hit_sys = (sys_end > 0 and cur_idx == sys_end);
    const hit_thk = (thk_end > 0 and cur_idx == thk_end);
    if (!hit_sys and !hit_thk) return;
    g_slab.engine.waitEvent(@max(slot_ev[0], slot_ev[1]));
    slot_ev.* = .{ 0, 0 };
    if (hit_sys) g_slab.engine.saveConvCheckpoint(@intCast(cur_idx), 1);
    if (hit_thk) g_slab.engine.saveConvCheckpoint(@intCast(cur_idx), 2);
}

fn stepEphPrefill(
    prompt: []const u32,
    cur_idx: usize,
    sys_end: usize,
    thk_end: usize,
    temp: f32,
    top_k: u32,
    rep_pen: f32,
    pre_slot: *usize,
    slot_ev: *[2]u64,
    first_tok: *u32,
) usize {
    const eph_max: usize = @intCast(g_slab.engine.eph_b_stride);
    var next_stop: usize = @min(cur_idx + eph_max, prompt.len);
    if (sys_end > cur_idx and sys_end < next_stop) next_stop = sys_end;
    if (thk_end > cur_idx and thk_end < next_stop) next_stop = thk_end;

    g_slab.engine.waitEvent(slot_ev[pre_slot.*]);
    if (next_stop == prompt.len) {
        first_tok.* = g_slab.engine.prefillEphSampleSlot(
            pre_slot.*,
            @intCast(cur_idx),
            prompt[cur_idx..next_stop],
            temp,
            top_k,
            rep_pen,
        );
        slot_ev.* = .{ 0, 0 };
    } else {
        slot_ev[pre_slot.*] = g_slab.engine.prefillEphAsync(
            pre_slot.*,
            @intCast(cur_idx),
            prompt[cur_idx..next_stop],
        );
        pre_slot.* ^= 1;
    }
    return next_stop;
}

fn stepStaticPrefill(
    prompt: []const u32,
    cur_idx: usize,
    sys_end: usize,
    thk_end: usize,
    temp: f32,
    top_k: u32,
    rep_pen: f32,
    pre_slot: *usize,
    slot_ev: *[2]u64,
    first_tok: *u32,
) usize {
    var slices: [metal4.MAX_CHUNKS_PER_CB][]const u32 = undefined;
    var bases: [metal4.MAX_CHUNKS_PER_CB]u32 = undefined;
    var n_ch: usize = 0;
    var scan: usize = cur_idx;

    while (n_ch < metal4.MAX_CHUNKS_PER_CB and scan < prompt.len) {
        if (prompt.len - scan == 1 and n_ch > 0) break;
        var next_stop: usize = @min(scan + metal4.PREFILL_MAX_B, prompt.len);
        if (sys_end > scan and sys_end < next_stop) next_stop = sys_end;
        if (thk_end > scan and thk_end < next_stop) next_stop = thk_end;

        slices[n_ch] = prompt[scan..next_stop];
        bases[n_ch] = @intCast(scan);
        n_ch += 1;
        scan = next_stop;
        if ((sys_end > 0 and scan == sys_end) or (thk_end > 0 and scan == thk_end)) break;
    }

    g_slab.engine.waitEvent(slot_ev[pre_slot.*]);
    if (scan == prompt.len) {
        first_tok.* = g_slab.engine.prefillMultiSampleSlot(
            pre_slot.*,
            bases[0..n_ch],
            slices[0..n_ch],
            temp,
            top_k,
            rep_pen,
        );
        slot_ev.* = .{ 0, 0 };
    } else {
        slot_ev[pre_slot.*] =
            g_slab.engine.prefillMultiAsync(pre_slot.*, bases[0..n_ch], slices[0..n_ch]);
        pre_slot.* ^= 1;
    }
    return scan;
}

const DecodeResult = struct {
    gen_count: u32,
    stop_reason: u32,
    decode_ns: u64,
};

fn runDecodeLoop(
    start_pos: u32,
    first_tok: u32,
    max_gen: u32,
    temp: f32,
    top_k: u32,
    rep_pen: f32,
    parser: *proto.StreamParser,
    emit_ctx: *anyopaque,
    emit_fn: proto.EmitFn,
    socket: ?*SocketEmitter,
) !DecodeResult {
    var cur_pos: u32 = start_pos;
    var cur_tok: u32 = first_tok;
    var gen_count: u32 = 1;
    var stop_reason: wire.Stop = .length;
    errdefer g_slab.engine.resetCache();
    var unused_slot: ?usize = null;
    defer if (unused_slot) |slot| g_slab.engine.discardPreEncodedDecode(slot);
    try checkCancelled(socket);

    const t_start = nowNs();
    if (gen_count < max_gen) {
        var slot: usize = 0;
        g_slab.engine.preEncodeDecode(slot, cur_pos);
        var ev = g_slab.engine.submitPreEncodedDecode(
            slot,
            cur_pos,
            cur_tok,
            temp,
            top_k,
            rep_pen,
        );

        // Bounded strictly by `max_gen` (each iteration increments `gen_count` by 1).
        while (gen_count < max_gen) {
            const next_slot = slot ^ 1;
            const has_more = (gen_count + 1 < max_gen);
            if (has_more) {
                g_slab.engine.preEncodeDecode(next_slot, cur_pos + 1);
                unused_slot = next_slot;
            }

            const next_tok = g_slab.engine.waitDecode(ev);
            cur_pos += 1;
            gen_count += 1;

            try checkCancelled(socket);
            if (!arch.isEosToken(next_tok) and has_more) {
                ev = g_slab.engine.submitPreEncodedDecode(
                    next_slot,
                    cur_pos,
                    next_tok,
                    temp,
                    top_k,
                    rep_pen,
                );
                unused_slot = null;
                slot = next_slot;
                _ = parser.feedToken(&g_slab.tokenizer, next_tok, emit_ctx, emit_fn);
                cur_tok = next_tok;
            } else {
                if (parser.feedToken(&g_slab.tokenizer, next_tok, emit_ctx, emit_fn)) {
                    stop_reason = .eos;
                }
                break;
            }
        }
    }
    const decode_ns = nowNs() - t_start;
    g_slab.engine.saveConvCheckpoint(cur_pos, 3);
    return .{ .gen_count = gen_count, .stop_reason = @backingInt(parser.finish(stop_reason)), .decode_ns = decode_ns };
}

// ============================================================================
// NNT1 TCP server. One inference worker, bounded idle connections.
// ============================================================================
const SocketEmitter = struct {
    fd: c.fd_t,
    write_failed: bool = false,

    fn send(self: *SocketEmitter, data: []const u8) void {
        if (self.write_failed or data.len == 0) return;
        if (!writeAllFd(self.fd, data)) self.write_failed = true;
    }

    fn emit(ctx: *anyopaque, kind: proto.FrameKind, payload: []const u8) void {
        const self: *SocketEmitter = @ptrCast(@alignCast(ctx));
        if (self.write_failed) return;
        assert(payload.len <= std.math.maxInt(u16));
        if (payload.len <= 508) {
            var pkt: [512]u8 = undefined;
            pkt[0] = @backingInt(kind);
            pkt[1] = 0;
            pkt[2] = @intCast(payload.len & 0xFF);
            pkt[3] = @intCast((payload.len >> 8) & 0xFF);
            if (payload.len > 0) @memcpy(pkt[4 .. 4 + payload.len], payload);
            self.send(pkt[0 .. 4 + payload.len]);
        } else {
            var hdr = [4]u8{
                @backingInt(kind),
                0,
                @intCast(payload.len & 0xFF),
                @intCast((payload.len >> 8) & 0xFF),
            };
            self.send(&hdr);
            self.send(payload);
        }
    }

    fn emitError(self: *SocketEmitter, err: anyerror) void {
        emit(self, .err, @errorName(err));
    }
};

fn checkCancelled(socket: ?*SocketEmitter) !void {
    const em = socket orelse return;
    var byte: [1]u8 = undefined;
    if (em.write_failed or c.recv(em.fd, &byte, 1, c.MSG.PEEK | c.MSG.DONTWAIT) == 0) return error.Cancelled;
}

const loopback = std.mem.nativeToBig(u32, 0x7F000001);
const max_clients = 16;
const read_timeout_ns = 5 * std.time.ns_per_s;
const idle_timeout_ns = 300 * std.time.ns_per_s;
const max_requests = 10_000;
comptime {
    if (permanent_bytes + max_clients * (@sizeOf(c.pollfd) + @sizeOf(u64) + @sizeOf(u32)) >= 1_000_000)
        @compileError("Nanite permanent server overhead must be < 1 MB");
}

fn runServer(port: u16) !void {
    const listen_fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    if (listen_fd < 0) return error.SocketCreateFailed;
    defer _ = c.close(listen_fd);

    var one: c_int = 1;
    _ = c.setsockopt(listen_fd, c.SOL.SOCKET, c.SO.REUSEADDR, &one, @sizeOf(c_int));

    var addr: c.sockaddr.in = .{
        .len = @sizeOf(c.sockaddr.in),
        .family = c.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = loopback,
        .zero = @splat(0),
    };
    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) < 0) return error.BindFailed;
    if (c.listen(listen_fd, max_clients) < 0) return error.ListenFailed;
    printStdout("[nanite] Listening on 127.0.0.1:{d} (NNT1)\n", .{port});

    var fds: [1 + max_clients]c.pollfd = @splat(.{ .fd = -1, .events = c.POLL.IN, .revents = 0 });
    fds[0].fd = listen_fd;
    var last_active: [max_clients]u64 = @splat(0);
    var requests: [max_clients]u32 = @splat(0);
    const write_timeout: c.timeval = .{ .sec = 2, .usec = 0 };
    while (true) {
        if (c.poll(&fds, fds.len, 1000) < 0) continue;
        const polled_at = nowNs();
        for (fds[1..], 0..) |*p, i| {
            if (p.fd < 0) continue;
            var keep = true;
            if (p.revents & c.POLL.IN != 0) {
                requests[i] += 1;
                keep = handleNnt1Request(p.fd) and requests[i] < max_requests;
                last_active[i] = nowNs();
            } else if (p.revents != 0 or polled_at -| last_active[i] >= idle_timeout_ns) {
                keep = false;
            }
            if (!keep) {
                _ = c.close(p.fd);
                p.fd = -1;
            }
        }
        if (fds[0].revents & c.POLL.IN != 0) {
            const fd = c.accept(listen_fd, null, null);
            if (fd < 0) continue;
            for (fds[1..], 0..) |*p, i| {
                if (p.fd >= 0) continue;
                _ = c.setsockopt(fd, c.IPPROTO.TCP, 1, &one, @sizeOf(c_int)); // TCP_NODELAY
                _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
                _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.SNDTIMEO, &write_timeout, @sizeOf(c.timeval));
                p.fd = fd;
                last_active[i] = nowNs();
                requests[i] = 0;
                break;
            } else {
                _ = c.close(fd);
            }
        }
    }
}

fn readBefore(fd: c.fd_t, buf: []u8, deadline: u64) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const remaining = deadline -| nowNs();
        if (remaining == 0) return false;
        var p: [1]c.pollfd = .{.{ .fd = fd, .events = c.POLL.IN, .revents = 0 }};
        if (c.poll(&p, 1, @intCast((remaining + std.time.ns_per_ms - 1) / std.time.ns_per_ms)) <= 0) return false;
        const n = c.read(fd, buf.ptr + off, buf.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn handleNnt1Request(fd: c.fd_t) bool {
    const deadline = nowNs() + read_timeout_ns;
    var hdr: wire.RequestHeader = undefined;
    if (!readBefore(fd, std.mem.asBytes(&hdr)[0..4], deadline) or !std.mem.eql(u8, &hdr.magic, &wire.MAGIC)) return false;
    if (!readBefore(fd, std.mem.asBytes(&hdr)[4..], deadline)) return false;

    var em = SocketEmitter{ .fd = fd };
    const max_seq = g_slab.engine.max_seq;
    if (hdr.payload_bytes > maxPayload(max_seq)) {
        em.emitError(error.PayloadTooLarge);
        return false; // unread payload; stream cannot be resynchronized
    }
    if (hdr.flags & wire.FLAG_INFO != 0 and hdr.payload_bytes == 0 and hdr.n_msgs == 0 and hdr.flags == wire.FLAG_INFO) {
        const info = [6]u32{ arch.WIRE_ARCH, max_seq, arch.MODEL_MAX_SEQ, @intCast(maxPayload(max_seq)), wire.MAX_MESSAGES, wire.MAX_TOOLS };
        SocketEmitter.emit(&em, .info, std.mem.asBytes(&info));
        return !em.write_failed;
    }
    const n: usize = hdr.payload_bytes;
    const nt: usize = @min(wire.MAX_TOOLS, n / 8);
    const nm: usize = @min(wire.MAX_MESSAGES, if (hdr.flags & wire.FLAG_EXTENDED_MESSAGES != 0) n / 12 else hdr.n_msgs);
    const nc: usize = @min(wire.MAX_CALLS, n / 4);
    const np: usize = @min(wire.MAX_PARAMS, n / 6);
    const needed: usize = n + nt * @sizeOf(wire.ToolSpec) + nm * @sizeOf(wire.MessageView) + nc * @sizeOf(wire.ToolCallView) + np * @sizeOf(wire.ToolParamView) + 32;
    var scratch: ?Workspace = Workspace.open(needed) catch |err| {
        em.emitError(err);
        return false;
    };
    defer if (scratch) |w| w.close();
    var bytes: []u8 = scratch.?.bytes;
    var req = wire.ParsedRequest{
        .hdr = hdr,
        .tools = Workspace.take(wire.ToolSpec, &bytes, nt),
        .msgs = Workspace.take(wire.MessageView, &bytes, nm),
        .tool_calls = Workspace.take(wire.ToolCallView, &bytes, nc),
        .tool_params = Workspace.take(wire.ToolParamView, &bytes, np),
    };
    const payload = Workspace.take(u8, &bytes, n);
    if (!readBefore(fd, payload, deadline)) return false;
    if (hdr.flags & (~wire.KNOWN_FLAGS | wire.FLAG_INFO) != 0) {
        em.emitError(error.InvalidFlags);
        return !em.write_failed;
    }
    wire.ParsedRequest.parseZeroCopy(hdr, payload, &req) catch |err| {
        em.emitError(err);
        return !em.write_failed;
    };
    const stats = executeRequest(&req, &em, SocketEmitter.emit, &em, &scratch) catch |err| {
        if (err == error.Cancelled) return false;
        em.emitError(err);
        return !em.write_failed;
    };
    SocketEmitter.emit(&em, .done, std.mem.asBytes(&stats));
    return !em.write_failed;
}

// ============================================================================
// Binary Client & Benchmark / Verification Suite
// ============================================================================
const ConsoleEmitter = struct {
    in_think: bool = false,
    fn_buf: [128]u8 = undefined,
    fn_len: usize = 0,
    key_buf: [128]u8 = undefined,
    key_len: usize = 0,
    val_buf: [512]u8 = undefined,
    val_len: usize = 0,
    think_buf: [4096]u8 = undefined,
    think_len: usize = 0,

    fn emit(ctx: *anyopaque, kind: proto.FrameKind, payload: []const u8) void {
        const self: *ConsoleEmitter = @ptrCast(@alignCast(ctx));
        switch (kind) {
            .think_delta => {
                if (!self.in_think) {
                    _ = writeAllFd(1, "\x1b[2m<think>");
                    self.in_think = true;
                }
                _ = writeAllFd(1, payload);
                const cn = @min(payload.len, self.think_buf.len - self.think_len);
                @memcpy(self.think_buf[self.think_len .. self.think_len + cn], payload[0..cn]);
                self.think_len += cn;
            },
            .text_delta => {
                if (self.in_think) {
                    _ = writeAllFd(1, "</think>\x1b[0m\n");
                    self.in_think = false;
                }
                _ = writeAllFd(1, payload);
            },
            .tool_call_start => {
                if (self.in_think) {
                    _ = writeAllFd(1, "</think>\x1b[0m\n");
                    self.in_think = false;
                }
                self.fn_len = @min(payload.len, self.fn_buf.len);
                @memcpy(self.fn_buf[0..self.fn_len], payload[0..self.fn_len]);
                _ = writeAllFd(1, "\x1b[36m[TOOL_CALL] fn=");
                _ = writeAllFd(1, payload);
                _ = writeAllFd(1, "(");
            },
            .tool_param_start => {
                self.key_len = @min(payload.len, self.key_buf.len);
                @memcpy(self.key_buf[0..self.key_len], payload[0..self.key_len]);
                self.val_len = 0;
                _ = writeAllFd(1, payload);
                _ = writeAllFd(1, "=");
            },
            .tool_param_delta => {
                const cn = @min(payload.len, self.val_buf.len - self.val_len);
                @memcpy(self.val_buf[self.val_len .. self.val_len + cn], payload[0..cn]);
                self.val_len += cn;
                _ = writeAllFd(1, payload);
            },
            .tool_param_end => _ = writeAllFd(1, ", "),
            .tool_call_end => _ = writeAllFd(1, ")\x1b[0m\n"),
            .tool_param_quote => _ = writeAllFd(1, "\""),
            .done, .info, .err => {},
        }
    }
};

fn printStats(label: []const u8, st: proto.DoneStats) void {
    assert(st.prompt_tokens >= st.cached_tokens);
    const pre_ms_x10: u64 = st.prefill_ns / 100_000;
    const dec_ms_x10: u64 = st.decode_ns / 100_000;
    const new_prefill = st.prompt_tokens - st.cached_tokens;
    const pre_tps_x10: u64 = if (st.prefill_ns > 0 and new_prefill > 0)
        (@as(u64, new_prefill) * 10_000_000_000) / st.prefill_ns
    else
        0;
    const dec_tps_x10: u64 = if (st.decode_ns > 0)
        (@as(u64, st.generated_tokens -| 1) * 10_000_000_000) / st.decode_ns
    else
        0;
    printStdout(
        "\n\x1b[32m[{s}] prompt={d} tok (reused={d} tok), gen={d} tok | " ++
            "prefill={d}.{d} ms ({d}.{d} tok/s) | " ++
            "decode={d}.{d} ms ({d}.{d} tok/s)\x1b[0m\n\n",
        .{
            label,           st.prompt_tokens, st.cached_tokens, st.generated_tokens,
            pre_ms_x10 / 10, pre_ms_x10 % 10,  pre_tps_x10 / 10, pre_tps_x10 % 10,
            dec_ms_x10 / 10, dec_ms_x10 % 10,  dec_tps_x10 / 10, dec_tps_x10 % 10,
        },
    );
}

fn printOverheadAudit() void {
    const bss_bytes: u64 = @sizeOf(GlobalSlab);
    const gpu_scratch: u64 = metal4.SCRATCH_BYTES;
    const total_overhead: u64 = permanent_bytes;
    const bss_kib_x10 = (bss_bytes * 10) / 1024;
    const gpu_kib_x10 = (gpu_scratch * 10) / 1024;
    const tot_kib_x10 = (total_overhead * 10) / 1024;
    const tot_mib_x1000 = (total_overhead * 1000) / (1024 * 1024);
    printStdout(
        "=== Nanite Overhead Audit (Ignoring Model & KV/State Cache) ===\n" ++
            "  Static DoD Slab (" ++ arch.VOCAB_LABEL ++
            " Tokenizer + Engine + Buffers): {d} B ({d}.{d} KiB)\n" ++
            "  Metal 4 Unified Scratch (Decode + MMA Prefill):      {d} B ({d}.{d} KiB)\n" ++
            "  Total Runtime Overhead:                              " ++
            "{d} B ({d}.{d} KiB / 0.{d:0>3} MiB)\n\n",
        .{
            bss_bytes,      bss_kib_x10 / 10, bss_kib_x10 % 10,
            gpu_scratch,    gpu_kib_x10 / 10, gpu_kib_x10 % 10,
            total_overhead, tot_kib_x10 / 10, tot_kib_x10 % 10,
            tot_mib_x1000,
        },
    );
}

fn benchRequest(hdr: wire.RequestHeader) wire.ParsedRequest {
    return .{ .hdr = hdr, .msgs = g_slab.parsed_req.msgs, .tools = g_slab.parsed_req.tools, .tool_calls = g_slab.parsed_req.tool_calls, .tool_params = g_slab.parsed_req.tool_params };
}

fn runDiagnostics(parity: bool) !void {
    var msgs: [4]wire.MessageView = undefined;
    var tools: [1]wire.ToolSpec = undefined;
    var calls: [1]wire.ToolCallView = undefined;
    var params: [1]wire.ToolParamView = undefined;
    g_slab.parsed_req = .{ .hdr = undefined, .msgs = &msgs, .tools = &tools, .tool_calls = &calls, .tool_params = &params };
    if (parity) try runParityAndSpeedBench() else try runBenchmarkSuite();
}

fn runBenchmarkSuite() !void {
    printOverheadAudit();
    try runWarmupRequest();

    var em1 = ConsoleEmitter{};
    const st1 = try runBenchTurn1(&em1);
    if (st1.stop_reason != @backingInt(wire.Stop.tool_calls) or
        !std.mem.eql(u8, em1.fn_buf[0..em1.fn_len], "get_server_metrics") or
        !std.mem.eql(u8, em1.key_buf[0..em1.key_len], "node_id") or
        !std.mem.eql(u8, em1.val_buf[0..em1.val_len], "alpha-07")) return error.BenchmarkToolCallFailed;
    printStats("Turn 1 (Cold Prefill + Tool Call)", st1);

    var em2 = ConsoleEmitter{};
    const st2 = try runBenchTurn2(&em1, &em2);
    printStats("Turn 2 (Prefix Cache Hit + Synthesis)", st2);

    var em3 = ConsoleEmitter{};
    const st3 = try runBenchTurn3(&em3);
    printStats("Turn 3 (System+Tools Prefix Checkpoint Hit)", st3);
}

fn runWarmupRequest() !void {
    g_slab.parsed_req = benchRequest(.{
        .magic = proto.MAGIC,
        .payload_bytes = 0,
        .max_tokens = 2,
        .temp = 0.0,
        .repeat_penalty = 1.0,
        .top_k = 1,
        .flags = proto.FLAG_ENABLE_THINKING | proto.FLAG_RESET_CACHE,
        .n_msgs = 1,
    });
    g_slab.parsed_req.n_msgs = 1;
    g_slab.parsed_req.msgs[0] = .{
        .role = .user,
        .content = "Hi",
        .thinking = "",
        .tc_start = 0,
        .n_tool_calls = 0,
    };
    var dummy = ConsoleEmitter{};
    const Noop = struct {
        fn f(_: *anyopaque, _: proto.FrameKind, _: []const u8) void {}
    };
    _ = try executeRequest(&g_slab.parsed_req, &dummy, Noop.f, null, null);
    g_slab.engine.resetCache();
}

fn runBenchTurn1(em1: *ConsoleEmitter) !proto.DoneStats {
    printStdout("=== Test 1: Streaming <think> + Tool Call Extraction (Greedy) ===\n", .{});
    g_slab.parsed_req = benchRequest(.{
        .magic = proto.MAGIC,
        .payload_bytes = 0,
        .max_tokens = 256,
        .temp = 0.0,
        .repeat_penalty = 1.05,
        .top_k = 1,
        .flags = proto.FLAG_ENABLE_THINKING,
        .n_msgs = 2,
    });
    g_slab.parsed_req.n_tools = 1;
    g_slab.parsed_req.tools[0] = .{
        .name = "get_server_metrics",
        .description = "Fetch live CPU temperature and memory usage for a given cluster node.",
        .params_schema_json = "{\"type\": \"object\", \"properties\": {\"node_id\": " ++
            "{\"type\": \"string\", \"description\": \"Cluster node identifier\"}}, " ++
            "\"required\": [\"node_id\"]}",
    };
    g_slab.parsed_req.n_msgs = 2;
    g_slab.parsed_req.msgs[0] = .{
        .role = .system,
        .content = "You are a helpful assistant. Use available tools when needed.",
        .thinking = "",
        .tc_start = 0,
        .n_tool_calls = 0,
    };
    g_slab.parsed_req.msgs[1] = .{
        .role = .user,
        .content = "Check the live metrics on node alpha-07 and tell me if it's healthy.",
        .thinking = "",
        .tc_start = 0,
        .n_tool_calls = 0,
    };
    return executeRequest(&g_slab.parsed_req, em1, ConsoleEmitter.emit, null, null);
}

fn runBenchTurn2(em1: *const ConsoleEmitter, em2: *ConsoleEmitter) !proto.DoneStats {
    printStdout("=== Test 2: Multi-Turn Tool Response w/ Prefix Cache Reuse ===\n", .{});
    g_slab.parsed_req.hdr.n_msgs = 4;
    g_slab.parsed_req.n_msgs = 4;
    g_slab.parsed_req.n_tool_calls = 1;
    g_slab.parsed_req.n_tool_params = 1;
    g_slab.parsed_req.tool_params[0] = .{
        .key = em1.key_buf[0..em1.key_len],
        .val = em1.val_buf[0..em1.val_len],
    };
    g_slab.parsed_req.tool_calls[0] = .{
        .fn_name = em1.fn_buf[0..em1.fn_len],
        .param_start = 0,
        .n_params = 1,
    };
    g_slab.parsed_req.msgs[2] = .{
        .role = .assistant,
        .content = "",
        .thinking = em1.think_buf[0..em1.think_len],
        .tc_start = 0,
        .n_tool_calls = 1,
    };
    g_slab.parsed_req.msgs[3] = .{
        .role = .tool,
        .content = "{\"node_id\": \"alpha-07\", \"cpu_temp_c\": 46.2, " ++
            "\"ram_used_pct\": 31.5, \"status\": \"healthy\"}",
        .thinking = "",
        .tc_start = 0,
        .n_tool_calls = 0,
    };
    return executeRequest(&g_slab.parsed_req, em2, ConsoleEmitter.emit, null, null);
}

fn runBenchTurn3(em3: *ConsoleEmitter) !proto.DoneStats {
    printStdout("=== Test 3: New User Turn w/ <think>-Stripping Checkpoint Rewind ===\n", .{});
    g_slab.parsed_req.hdr.n_msgs = 2;
    g_slab.parsed_req.n_msgs = 2;
    g_slab.parsed_req.msgs[1] = .{
        .role = .user,
        .content = "Now compute 19 * 23 step by step.",
        .thinking = "",
        .tc_start = 0,
        .n_tool_calls = 0,
    };
    return executeRequest(&g_slab.parsed_req, em3, ConsoleEmitter.emit, null, null);
}

fn runBinaryClient(port: u16, prompt: []const u8) !void {
    const fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    defer _ = c.close(fd);

    var addr: c.sockaddr.in = .{
        .len = @sizeOf(c.sockaddr.in),
        .family = c.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = std.mem.nativeToBig(u32, 0x7F000001),
        .zero = @splat(0),
    };
    if (c.connect(fd, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) < 0) return error.ConnectFailed;

    var pbuf: [40]u8 = undefined;
    if (prompt.len > maxPayload(arch.MODEL_MAX_SEQ) - 16) return error.PromptTooLong;
    const hdr = proto.RequestHeader{
        .magic = proto.MAGIC,
        .payload_bytes = @intCast(4 + 12 + prompt.len),
        .max_tokens = 0,
        .temp = 0.0,
        .repeat_penalty = 1.05,
        .top_k = 1,
        .flags = proto.FLAG_ENABLE_THINKING,
        .n_msgs = 1,
    };
    @memcpy(pbuf[0..24], std.mem.asBytes(&hdr));
    @memset(pbuf[24..28], 0);
    pbuf[28] = @backingInt(proto.Role.user);
    pbuf[29] = 0;
    pbuf[30] = 0;
    pbuf[31] = 0;
    std.mem.writeInt(u32, pbuf[32..36], @intCast(prompt.len), .little);
    std.mem.writeInt(u32, pbuf[36..40], 0, .little);
    if (!writeAllFd(fd, &pbuf) or !writeAllFd(fd, prompt)) return error.SendFailed;

    var em = ConsoleEmitter{};
    var fbuf: [65536]u8 = undefined;
    const max_frames: usize = 1 << 20;
    for (0..max_frames) |_| {
        var fhdr: [4]u8 = undefined;
        if (!readExactFd(fd, &fhdr)) return error.UnexpectedEof;
        const kind = std.enums.fromInt(proto.FrameKind, fhdr[0]) orelse return error.UnknownFrame;
        const flen: usize = @as(usize, fhdr[2]) | (@as(usize, fhdr[3]) << 8);
        if (flen > 0 and !readExactFd(fd, fbuf[0..flen])) return error.UnexpectedEof;
        if (kind == .done and flen == @sizeOf(proto.DoneStats)) {
            if (em.in_think) _ = writeAllFd(1, "</think>\x1b[0m\n");
            var st: proto.DoneStats = undefined;
            @memcpy(std.mem.asBytes(&st), fbuf[0..@sizeOf(proto.DoneStats)]);
            printStats("NNT1 Wire Stream Complete", st);
            if (st.stop_reason == @backingInt(wire.Stop.invalid_tool_call)) return error.InvalidToolCall;
            return;
        } else if (kind == .err) {
            printStdout("\n[Server Error]: {s}\n", .{fbuf[0..flen]});
            return error.RequestFailed;
        } else {
            ConsoleEmitter.emit(&em, kind, fbuf[0..flen]);
        }
    }
    return error.TooManyFrames;
}

fn runParityAndSpeedBench() !void {
    try runParityCheck();
    try runHighTempAudit();
    try runThroughputBench();
}

fn runParityCheck() !void {
    printStdout(
        "=== Greedy Smoke Test (temp=0, rep_pen=1.0, no-think, 64 tok) ===\n",
        .{},
    );
    g_slab.engine.resetCache();
    g_slab.parsed_req = benchRequest(.{
        .magic = proto.MAGIC,
        .payload_bytes = 0,
        .max_tokens = 64,
        .temp = 0.0,
        .repeat_penalty = 1.0,
        .top_k = 1,
        .flags = proto.FLAG_RESET_CACHE,
        .n_msgs = 1,
    });
    g_slab.parsed_req.n_msgs = 1;
    g_slab.parsed_req.msgs[0] = .{
        .role = .user,
        .content = "What is 19 * 23?",
        .thinking = "",
        .tc_start = 0,
        .n_tool_calls = 0,
    };
    var em_p = ConsoleEmitter{};
    const st_p = try executeRequest(&g_slab.parsed_req, &em_p, ConsoleEmitter.emit, null, null);
    printStats("Greedy", st_p);
}

fn runHighTempAudit() !void {
    printStdout(
        "=== Exact Top-64 Sampling Audit (temp=1.0, top_k=64, rep_pen=1.0, 64 tok) ===\n",
        .{},
    );
    g_slab.engine.resetCache();
    g_slab.parsed_req.hdr.temp = 1.0;
    g_slab.parsed_req.hdr.top_k = 64;
    var em_ht = ConsoleEmitter{};
    const st_ht = try executeRequest(&g_slab.parsed_req, &em_ht, ConsoleEmitter.emit, null, null);
    printStats("High-Temp (temp=1.0, top_k=64)", st_ht);
    const audit = g_slab.engine.auditLastTopK();
    printStdout(
        "[Top-64 Audit] GPU vs CPU Exact Match: {d}/64 | " ++
            "Shadowed Collisions Eliminated: {d} | " ++
            "Sampled in True Top-64: {} | Max Logit Diff: {d:.5}\n\n",
        .{ audit.matched, audit.shadowed_in_old, audit.sampled_in_topk, audit.max_logit_diff },
    );
    if (audit.matched != 64 or !audit.sampled_in_topk or audit.max_logit_diff > 0.002) return error.SamplingAuditFailed;
}

fn runThroughputBench() !void {
    const Noop = struct {
        fn f(_: *anyopaque, _: proto.FrameKind, _: []const u8) void {}
    };
    var dummy = ConsoleEmitter{};

    var pbuf: [4096]u8 = undefined;
    const chunk = "The quick brown fox jumps over the lazy dog near the quiet river bank. ";
    var plen: usize = 0;
    while (plen + chunk.len < pbuf.len) {
        @memcpy(pbuf[plen .. plen + chunk.len], chunk);
        plen += chunk.len;
    }

    const sizes = [_]struct { label: []const u8, bytes: usize, gen: u32 }{
        .{ .label = "pp128+tg64", .bytes = 560, .gen = 64 },
        .{ .label = "pp512+tg64", .bytes = 2280, .gen = 64 },
    };
    for (sizes) |s| {
        g_slab.engine.resetCache();
        g_slab.parsed_req = benchRequest(.{
            .magic = proto.MAGIC,
            .payload_bytes = 0,
            .max_tokens = s.gen,
            .temp = 0.0,
            .repeat_penalty = 1.0,
            .top_k = 1,
            .flags = proto.FLAG_RESET_CACHE,
            .n_msgs = 1,
        });
        g_slab.parsed_req.n_msgs = 1;
        g_slab.parsed_req.msgs[0] = .{
            .role = .raw,
            .content = pbuf[0..s.bytes],
            .thinking = "",
            .tc_start = 0,
            .n_tool_calls = 0,
        };
        const st = try executeRequest(&g_slab.parsed_req, &dummy, Noop.f, null, null);
        printStats(s.label, st);
    }
}
