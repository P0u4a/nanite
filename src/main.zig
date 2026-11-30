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
    mode: enum { serve, bench, client, parity, batch } = .serve,
    model_path: ?[*:0]const u8 = null,
    port: u16 = 8080,
    max_seq: u32 = 8192,
    max_slots: u32 = 64,
    client_prompt: []const u8 = "What is 2 + 2?",
    reasoning_effort: wire.ReasoningEffort = if (arch.WIRE_ARCH == 3) .xhigh else .medium,
};

pub fn main(init: std.process.Init.Minimal) !void {
    const cfg = try parseCliArgs(init.args.vector);
    if (cfg.mode == .client) {
        try runBinaryClient(cfg.port, cfg.client_prompt, cfg.reasoning_effort);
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
    if (comptime arch.SUPPORTS_BATCHING) {
        try g_slab.engine.initInPlaceWithSlots(&model, cfg.max_seq, cfg.max_slots);
    } else {
        try g_slab.engine.initInPlace(&model, cfg.max_seq);
    }
    const t3 = nowNs();

    printBootSummary(model.file_size, cfg.max_seq, t0, t1, t2, t3);

    switch (cfg.mode) {
        .bench => try runDiagnostics(false),
        .parity => try runDiagnostics(true),
        .batch => if (comptime arch.SUPPORTS_BATCHING) try runBatchBenchmarkSuite() else return error.BatchingUnsupported,
        .serve => if (comptime arch.SUPPORTS_BATCHING) try runBatchedServer(cfg.port, cfg.max_slots) else try runServer(cfg.port),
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
        } else if (std.mem.eql(u8, arg, "batch")) {
            cfg.mode = .batch;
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
        } else if (std.mem.eql(u8, arg, "--max-slots") or std.mem.eql(u8, arg, "-s")) {
            if (i + 1 < argv.len) {
                i += 1;
                cfg.max_slots = try std.fmt.parseUnsigned(u32, std.mem.span(argv[i]), 10);
            }
        } else if (std.mem.eql(u8, arg, "--reasoning-effort") or std.mem.eql(u8, arg, "-r")) {
            if (i + 1 >= argv.len) return error.MissingReasoningEffort;
            i += 1;
            cfg.reasoning_effort = wire.parseReasoningEffort(std.mem.span(argv[i])) orelse return error.InvalidReasoningEffort;
        } else if (std.mem.eql(u8, arg, "--no-thinking")) {
            cfg.reasoning_effort = .none;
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
        if (rc > 0) {
            off += @intCast(rc);
            continue;
        }
        if (rc == 0) return false;
        const err = c._errno().*;
        if (err == @intFromEnum(c.E.INTR)) continue;
        if (err == @intFromEnum(c.E.AGAIN)) {
            var p: [1]c.pollfd = .{.{ .fd = fd, .events = c.POLL.OUT, .revents = 0 }};
            if (c.poll(&p, 1, 2000) <= 0) return false;
            continue;
        }
        return false;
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
    if (!wire.validRequestFlags(hdr.flags)) {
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

fn runBinaryClient(port: u16, prompt: []const u8, effort: wire.ReasoningEffort) !void {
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
        .flags = wire.reasoningFlags(effort),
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


// ============================================================================
// Continuous-Batching Multi-Slot NNT1 Server + Batched Parity/Speed Benchmarks
// (Compiled only when arch.SUPPORTS_BATCHING == true; zero impact on Gemma 4)
// ============================================================================
const ClientPhase = enum {
    free,
    idle,
    reading_hdr,
    reading_payload,
    queued,
    prefilling,
    decoding,
};

const ServerClient = struct {
    phase: ClientPhase = .free,
    fd: c.fd_t = -1,
    last_active: u64 = 0,
    read_deadline: u64 = 0,
    requests: u32 = 0,

    hdr: wire.RequestHeader = undefined,
    hdr_got: usize = 0,
    req_ws: ?Workspace = null,
    payload: []u8 = &.{},
    payload_got: usize = 0,
    parsed: wire.ParsedRequest = undefined,

    tok_ws: ?Workspace = null,
    tokens: []u32 = &.{},
    prompt_len: usize = 0,
    marks: proto.TemplateMarks = .{},
    max_gen: u32 = 0,
    rep_pen: f32 = 1.0,
    parser: proto.StreamParser = undefined,
    emitter: SocketEmitter = .{ .fd = -1 },

    kv_slot: usize = 0,
    prefill_started: bool = false,
    prefill_cur: usize = 0,
    cached_reused: u32 = 0,
    prefill_start_ns: u64 = 0,
    prefill_ns: u64 = 0,
    decode_start_ns: u64 = 0,
    cur_pos: u32 = 0,
    cur_tok: u32 = 0,
    gen_count: u32 = 0,

    fn releaseWorkspaces(self: *ServerClient) void {
        if (self.req_ws) |w| {
            w.close();
            self.req_ws = null;
        }
        if (self.tok_ws) |w| {
            w.close();
            self.tok_ws = null;
        }
    }

    fn closeConn(self: *ServerClient, now: u64) void {
        if (self.phase == .prefilling or self.phase == .decoding) {
            if (comptime arch.SUPPORTS_BATCHING) g_slab.engine.releaseSlot(self.kv_slot, now);
        }
        self.releaseWorkspaces();
        if (self.fd >= 0) _ = c.close(self.fd);
        self.* = .{};
    }

    fn finishToIdle(self: *ServerClient, now: u64) void {
        if (self.phase == .prefilling or self.phase == .decoding) {
            if (comptime arch.SUPPORTS_BATCHING) g_slab.engine.releaseSlot(self.kv_slot, now);
        }
        self.releaseWorkspaces();
        if (self.emitter.write_failed or self.requests >= max_requests) {
            if (self.fd >= 0) _ = c.close(self.fd);
            self.* = .{};
            return;
        }
        self.phase = .idle;
        self.last_active = now;
        self.hdr_got = 0;
        self.payload_got = 0;
        self.prefill_started = false;
    }
};

fn readNonBlockChunk(fd: c.fd_t, dst: []u8, got: *usize) enum { pending, done, closed } {
    while (got.* < dst.len) {
        const n = c.read(fd, dst.ptr + got.*, dst.len - got.*);
        if (n > 0) {
            got.* += @intCast(n);
            continue;
        }
        if (n == 0) return .closed;
        const err = c._errno().*;
        if (err == @intFromEnum(c.E.INTR)) continue;
        if (err == @intFromEnum(c.E.AGAIN)) return .pending;
        return .closed;
    }
    return .done;
}

fn stepSinglePrefillChunk(cl: *ServerClient) !struct { finished: bool, first_tok: u32 } {
    if (comptime !arch.SUPPORTS_BATCHING) unreachable;
    const prompt = cl.tokens[0..cl.prompt_len];
    g_slab.engine.setActiveSlot(cl.kv_slot);

    if (!cl.prefill_started) {
        cl.prefill_start_ns = nowNs();
        cl.cached_reused = g_slab.engine.preparePrefixReuseSlot(cl.kv_slot, prompt);
        cl.prefill_cur = @intCast(cl.cached_reused);
        cl.prefill_started = true;
    }

    const sys_end: usize = cl.marks.system_end_pos;
    const thk_end: usize = cl.marks.last_asst_think_pos;
    const temp = cl.hdr.temp;
    const top_k = cl.hdr.top_k;
    const rep_pen = cl.rep_pen;
    var first_tok: u32 = 0;

    const remaining = prompt.len - cl.prefill_cur;
    if (remaining == 1) {
        first_tok = g_slab.engine.decodeStep(@intCast(cl.prefill_cur), prompt[cl.prefill_cur], temp, top_k, rep_pen);
        cl.prefill_cur = prompt.len;
    } else if (remaining > metal4.EPH_THRESHOLD_B and g_slab.engine.acquireEphemeralScratch(remaining)) {
        defer g_slab.engine.releaseEphemeralScratch();
        const eph_max: usize = @intCast(g_slab.engine.eph_b_stride);
        var next_stop: usize = @min(cl.prefill_cur + eph_max, prompt.len);
        if (sys_end > cl.prefill_cur and sys_end < next_stop) next_stop = sys_end;
        if (thk_end > cl.prefill_cur and thk_end < next_stop) next_stop = thk_end;

        if (next_stop == prompt.len) {
            first_tok = g_slab.engine.prefillEphSampleSlot(0, @intCast(cl.prefill_cur), prompt[cl.prefill_cur..next_stop], temp, top_k, rep_pen);
        } else {
            const ev = g_slab.engine.prefillEphAsync(0, @intCast(cl.prefill_cur), prompt[cl.prefill_cur..next_stop]);
            g_slab.engine.waitEvent(ev);
        }
        cl.prefill_cur = next_stop;
    } else {
        var slices: [metal4.MAX_CHUNKS_PER_CB][]const u32 = undefined;
        var bases: [metal4.MAX_CHUNKS_PER_CB]u32 = undefined;
        var n_ch: usize = 0;
        var scan: usize = cl.prefill_cur;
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
        if (scan == prompt.len) {
            first_tok = g_slab.engine.prefillMultiSampleSlot(0, bases[0..n_ch], slices[0..n_ch], temp, top_k, rep_pen);
        } else {
            const ev = g_slab.engine.prefillMultiAsync(0, bases[0..n_ch], slices[0..n_ch]);
            g_slab.engine.waitEvent(ev);
        }
        cl.prefill_cur = scan;
    }

    if (sys_end > 0 and cl.prefill_cur == sys_end) {
        g_slab.engine.saveConvCheckpointSlot(cl.kv_slot, @intCast(cl.prefill_cur), 1);
    }
    if (thk_end > 0 and cl.prefill_cur == thk_end) {
        g_slab.engine.saveConvCheckpointSlot(cl.kv_slot, @intCast(cl.prefill_cur), 2);
    }

    return .{ .finished = (cl.prefill_cur == prompt.len), .first_tok = first_tok };
}

fn runBatchedServer(port: u16, max_slots_opt: u32) !void {
    if (comptime !arch.SUPPORTS_BATCHING) unreachable;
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
    const max_slots: usize = @max(1, @min(if (max_slots_opt == 0) 64 else max_slots_opt, 256));
    const max_conns: usize = @max(32, @min(max_slots * 2, 256));

    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) < 0) return error.BindFailed;
    if (c.listen(listen_fd, @intCast(max_conns)) < 0) return error.ListenFailed;
    printStdout("[nanite] Listening on 127.0.0.1:{d} (NNT1 continuous batching, up to {d} dynamic slots)\n", .{ port, max_slots });

    const srv_bytes = max_conns * (@sizeOf(ServerClient) + @sizeOf(c.pollfd) + @sizeOf(metal4.DecodeItem) + @sizeOf(u32) + @sizeOf(usize)) + 4096;
    const srv_ws = try Workspace.open(srv_bytes);
    defer srv_ws.close();
    var raw: []u8 = srv_ws.bytes;
    const clients = Workspace.take(ServerClient, &raw, max_conns);
    const pfds = Workspace.take(c.pollfd, &raw, 1 + max_conns);
    const dec_items = Workspace.take(metal4.DecodeItem, &raw, max_conns);
    const dec_out = Workspace.take(u32, &raw, max_conns);
    const dec_cidx = Workspace.take(usize, &raw, max_conns);
    for (clients) |*cl| cl.* = .{};

    const nonblock_flag: c_int = @bitCast(c.O{ .NONBLOCK = true });
    var last_work_ns: u64 = nowNs();

    while (true) {
        var has_active = false;
        pfds[0] = .{ .fd = listen_fd, .events = c.POLL.IN, .revents = 0 };
        for (clients, 0..) |cl, i| {
            if (cl.phase == .free) {
                pfds[1 + i] = .{ .fd = -1, .events = 0, .revents = 0 };
                continue;
            }
            if (cl.phase == .queued or cl.phase == .prefilling or cl.phase == .decoding) {
                has_active = true;
                pfds[1 + i] = .{ .fd = cl.fd, .events = 0, .revents = 0 };
            } else {
                pfds[1 + i] = .{ .fd = cl.fd, .events = c.POLL.IN, .revents = 0 };
            }
        }

        const timeout_ms: c_int = if (has_active) 0 else 1000;
        const prc = c.poll(pfds.ptr, @intCast(1 + max_conns), timeout_ms);
        const now = nowNs();

        // 1. Accept new TCP clients
        if (prc > 0 and (pfds[0].revents & c.POLL.IN != 0)) {
            while (true) {
                const fd = c.accept(listen_fd, null, null);
                if (fd < 0) break;
                var placed = false;
                for (clients) |*cl| {
                    if (cl.phase != .free) continue;
                    _ = c.setsockopt(fd, c.IPPROTO.TCP, 1, &one, @sizeOf(c_int)); // TCP_NODELAY
                    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.NOSIGPIPE, &one, @sizeOf(c_int));
                    const cur_fl = c.fcntl(fd, c.F.GETFL, @as(c_int, 0));
                    if (cur_fl >= 0) _ = c.fcntl(fd, c.F.SETFL, cur_fl | nonblock_flag);
                    cl.* = .{
                        .phase = .idle,
                        .fd = fd,
                        .last_active = now,
                        .emitter = .{ .fd = fd },
                    };
                    placed = true;
                    break;
                }
                if (!placed) _ = c.close(fd);
                // Check if another connection is queued without blocking
                var lp: [1]c.pollfd = .{.{ .fd = listen_fd, .events = c.POLL.IN, .revents = 0 }};
                if (c.poll(&lp, 1, 0) <= 0) break;
            }
        }

        // 2. Progress non-blocking reads & handle disconnects/timeouts
        for (clients, 0..) |*cl, i| {
            if (cl.phase == .free) continue;
            const rev = if (prc > 0) pfds[1 + i].revents else 0;
            if (rev & (c.POLL.ERR | c.POLL.HUP | c.POLL.NVAL) != 0 and (rev & c.POLL.IN == 0)) {
                cl.closeConn(now);
                continue;
            }

            switch (cl.phase) {
                .idle => {
                    if (rev & c.POLL.IN != 0) {
                        cl.phase = .reading_hdr;
                        cl.hdr_got = 0;
                        cl.read_deadline = now + read_timeout_ns;
                        cl.requests += 1;
                    } else if (now -| cl.last_active >= idle_timeout_ns) {
                        cl.closeConn(now);
                        continue;
                    }
                },
                .reading_hdr, .reading_payload => {
                    if (now >= cl.read_deadline) {
                        cl.closeConn(now);
                        continue;
                    }
                },
                else => continue,
            }

            if (cl.phase == .reading_hdr) {
                const st = readNonBlockChunk(cl.fd, std.mem.asBytes(&cl.hdr), &cl.hdr_got);
                if (st == .closed) {
                    cl.closeConn(now);
                    continue;
                }
                if (st == .pending) continue;
                if (!std.mem.eql(u8, &cl.hdr.magic, &wire.MAGIC)) {
                    cl.closeConn(now);
                    continue;
                }
                cl.emitter = .{ .fd = cl.fd };
                const max_seq = g_slab.engine.max_seq;
                if (cl.hdr.payload_bytes > maxPayload(max_seq)) {
                    cl.emitter.emitError(error.PayloadTooLarge);
                    cl.closeConn(now);
                    continue;
                }
                if (cl.hdr.flags & wire.FLAG_INFO != 0 and cl.hdr.payload_bytes == 0 and cl.hdr.n_msgs == 0 and cl.hdr.flags == wire.FLAG_INFO) {
                    const info = [6]u32{ arch.WIRE_ARCH, max_seq, arch.MODEL_MAX_SEQ, @intCast(maxPayload(max_seq)), wire.MAX_MESSAGES, wire.MAX_TOOLS };
                    SocketEmitter.emit(&cl.emitter, .info, std.mem.asBytes(&info));
                    cl.finishToIdle(now);
                    continue;
                }
                const n: usize = cl.hdr.payload_bytes;
                const nt: usize = @min(wire.MAX_TOOLS, n / 8);
                const nm: usize = @min(wire.MAX_MESSAGES, if (cl.hdr.flags & wire.FLAG_EXTENDED_MESSAGES != 0) n / 12 else cl.hdr.n_msgs);
                const nc: usize = @min(wire.MAX_CALLS, n / 4);
                const np: usize = @min(wire.MAX_PARAMS, n / 6);
                const needed: usize = n + nt * @sizeOf(wire.ToolSpec) + nm * @sizeOf(wire.MessageView) + nc * @sizeOf(wire.ToolCallView) + np * @sizeOf(wire.ToolParamView) + 64;
                cl.req_ws = Workspace.open(needed) catch |err| {
                    cl.emitter.emitError(err);
                    cl.closeConn(now);
                    continue;
                };
                var bytes: []u8 = cl.req_ws.?.bytes;
                cl.parsed = .{
                    .hdr = cl.hdr,
                    .tools = Workspace.take(wire.ToolSpec, &bytes, nt),
                    .msgs = Workspace.take(wire.MessageView, &bytes, nm),
                    .tool_calls = Workspace.take(wire.ToolCallView, &bytes, nc),
                    .tool_params = Workspace.take(wire.ToolParamView, &bytes, np),
                };
                cl.payload = Workspace.take(u8, &bytes, n);
                cl.payload_got = 0;
                cl.phase = .reading_payload;
            }

            if (cl.phase == .reading_payload) {
                const st = readNonBlockChunk(cl.fd, cl.payload, &cl.payload_got);
                if (st == .closed) {
                    cl.closeConn(now);
                    continue;
                }
                if (st == .pending) continue;

                if (!wire.validRequestFlags(cl.hdr.flags)) {
                    cl.emitter.emitError(error.InvalidFlags);
                    cl.finishToIdle(now);
                    continue;
                }
                wire.ParsedRequest.parseZeroCopy(cl.hdr, cl.payload, &cl.parsed) catch |err| {
                    cl.emitter.emitError(err);
                    cl.finishToIdle(now);
                    continue;
                };
                if (cl.parsed.n_msgs == 0) {
                    cl.emitter.emitError(error.EmptyPrompt);
                    cl.finishToIdle(now);
                    continue;
                }
                if (!std.math.isFinite(cl.hdr.temp) or cl.hdr.temp < 0 or
                    !std.math.isFinite(cl.hdr.repeat_penalty) or cl.hdr.repeat_penalty < 0)
                {
                    cl.emitter.emitError(error.InvalidSampling);
                    cl.finishToIdle(now);
                    continue;
                }
                const max_seq = g_slab.engine.max_seq;
                cl.tok_ws = Workspace.open(@as(usize, max_seq) * @sizeOf(u32)) catch |err| {
                    cl.emitter.emitError(err);
                    cl.finishToIdle(now);
                    continue;
                };
                var tb: []u8 = cl.tok_ws.?.bytes;
                cl.tokens = Workspace.take(u32, &tb, max_seq);
                cl.marks = .{};
                cl.prompt_len = proto.renderChatTokens(&g_slab.tokenizer, &cl.parsed, cl.tokens, &cl.marks) catch |err| {
                    cl.emitter.emitError(err);
                    cl.finishToIdle(now);
                    continue;
                };
                // Payload workspace is no longer needed once tokenized!
                if (cl.req_ws) |w| {
                    w.close();
                    cl.req_ws = null;
                }
                if (cl.prompt_len == 0) {
                    cl.emitter.emitError(error.EmptyPrompt);
                    cl.finishToIdle(now);
                    continue;
                }
                if (cl.hdr.flags & wire.FLAG_COUNT_ONLY != 0) {
                    const stats: proto.DoneStats = .{
                        .prompt_tokens = @intCast(cl.prompt_len),
                        .cached_tokens = 0,
                        .generated_tokens = 0,
                        .stop_reason = @backingInt(wire.Stop.counted),
                        .prefill_ns = 0,
                        .decode_ns = 0,
                    };
                    SocketEmitter.emit(&cl.emitter, .done, std.mem.asBytes(&stats));
                    cl.finishToIdle(now);
                    continue;
                }
                const remaining: u32 = max_seq - @as(u32, @intCast(cl.prompt_len));
                cl.max_gen = if (cl.hdr.max_tokens == 0) @min(512, remaining) else cl.hdr.max_tokens;
                if (cl.max_gen == 0 or cl.max_gen > remaining) {
                    cl.emitter.emitError(error.ContextOverflow);
                    cl.finishToIdle(now);
                    continue;
                }
                cl.rep_pen = if (cl.hdr.repeat_penalty == 0) 1.0 else cl.hdr.repeat_penalty;
                const enable_thinking = (cl.hdr.flags & proto.FLAG_ENABLE_THINKING) != 0;
                cl.parser = proto.StreamParser.init(enable_thinking and (cl.marks.last_asst_think_pos > 0));
                cl.parser.native_args = (cl.hdr.flags & wire.FLAG_NATIVE_ARGS) != 0;
                cl.phase = .queued;
                last_work_ns = now;
            }
        }

        // 3. Admit queued clients to KV slots (staggering system_end prefill so siblings share prefix zero-copy!)
        var sys_prefill_inflight = false;
        for (clients) |cl| {
            if (cl.phase == .prefilling and cl.marks.system_end_pos > 0 and cl.prefill_cur < cl.marks.system_end_pos) {
                sys_prefill_inflight = true;
                break;
            }
        }
        if (!sys_prefill_inflight) {
            for (clients) |*cl| {
                if (cl.phase != .queued) continue;
                const slot = g_slab.engine.acquireSlot(cl.tokens[0..cl.prompt_len], cl.fd, now) catch |err| {
                    if (err == error.NoFreeSlot) break;
                    cl.emitter.emitError(err);
                    cl.finishToIdle(now);
                    continue;
                };
                cl.kv_slot = slot;
                if (cl.hdr.flags & proto.FLAG_RESET_CACHE != 0) g_slab.engine.resetSlot(slot);
                cl.prefill_started = false;
                cl.phase = .prefilling;
                // If this client has a system prompt and hasn't matched a shared checkpoint yet, let it prefill sys_end first!
                if (cl.marks.system_end_pos > 0) break;
            }
        }

        // 4. Step 1 prefill chunk for one prefilling client (interleaved with batched decode!)
        for (clients) |*cl| {
            if (cl.phase != .prefilling) continue;
            last_work_ns = now;
            if (checkCancelled(&cl.emitter)) |_| {} else |_| {
                g_slab.engine.resetSlot(cl.kv_slot);
                cl.closeConn(now);
                continue;
            }
            const res = stepSinglePrefillChunk(cl) catch |err| {
                g_slab.engine.resetSlot(cl.kv_slot);
                cl.emitter.emitError(err);
                cl.finishToIdle(now);
                continue;
            };
            if (res.finished) {
                if (cl.tok_ws) |w| {
                    w.close();
                    cl.tok_ws = null;
                }
                cl.prefill_ns = nowNs() - cl.prefill_start_ns;
                cl.cur_pos = @intCast(cl.prompt_len);
                const hit_eos = cl.parser.feedToken(&g_slab.tokenizer, res.first_tok, &cl.emitter, SocketEmitter.emit);
                if (hit_eos or cl.max_gen == 1 or cl.emitter.write_failed) {
                    g_slab.engine.saveConvCheckpointSlot(cl.kv_slot, cl.cur_pos, 3);
                    const stop: wire.Stop = if (hit_eos) .eos else .length;
                    const stats: proto.DoneStats = .{
                        .prompt_tokens = @intCast(cl.prompt_len),
                        .cached_tokens = cl.cached_reused,
                        .generated_tokens = 1,
                        .stop_reason = @backingInt(cl.parser.finish(stop)),
                        .prefill_ns = cl.prefill_ns,
                        .decode_ns = 0,
                    };
                    SocketEmitter.emit(&cl.emitter, .done, std.mem.asBytes(&stats));
                    cl.finishToIdle(nowNs());
                } else {
                    cl.cur_tok = res.first_tok;
                    cl.gen_count = 1;
                    cl.decode_start_ns = nowNs();
                    cl.phase = .decoding;
                }
            }
            break; // 1 prefill chunk per tick so decoding clients stream smoothly
        }

        // 5. Batched decode step across ALL active decoding clients!
        var n_dec: usize = 0;
        for (clients, 0..) |*cl, i| {
            if (cl.phase != .decoding) continue;
            if (checkCancelled(&cl.emitter)) |_| {} else |_| {
                g_slab.engine.saveConvCheckpointSlot(cl.kv_slot, cl.cur_pos, 3);
                cl.closeConn(now);
                continue;
            }
            dec_items[n_dec] = .{
                .slot_idx = cl.kv_slot,
                .pos = cl.cur_pos,
                .token_id = cl.cur_tok,
                .temp = cl.hdr.temp,
                .top_k = cl.hdr.top_k,
                .repeat_penalty = cl.rep_pen,
            };
            dec_cidx[n_dec] = i;
            n_dec += 1;
        }

        if (n_dec > 0) {
            last_work_ns = now;
            g_slab.engine.decodeBatchStep(dec_items[0..n_dec], dec_out[0..n_dec]) catch |err| {
                for (0..n_dec) |di| {
                    const cl = &clients[dec_cidx[di]];
                    g_slab.engine.resetSlot(cl.kv_slot);
                    cl.emitter.emitError(err);
                    cl.finishToIdle(nowNs());
                }
                continue;
            };
            const step_done_ns = nowNs();
            for (0..n_dec) |di| {
                const cl = &clients[dec_cidx[di]];
                const tok = dec_out[di];
                cl.cur_pos += 1;
                cl.gen_count += 1;
                const hit_eos = cl.parser.feedToken(&g_slab.tokenizer, tok, &cl.emitter, SocketEmitter.emit);
                if (hit_eos or cl.gen_count >= cl.max_gen or cl.emitter.write_failed) {
                    g_slab.engine.saveConvCheckpointSlot(cl.kv_slot, cl.cur_pos, 3);
                    const stop: wire.Stop = if (hit_eos) .eos else .length;
                    const stats: proto.DoneStats = .{
                        .prompt_tokens = @intCast(cl.prompt_len),
                        .cached_tokens = cl.cached_reused,
                        .generated_tokens = cl.gen_count,
                        .stop_reason = @backingInt(cl.parser.finish(stop)),
                        .prefill_ns = cl.prefill_ns,
                        .decode_ns = step_done_ns - cl.decode_start_ns,
                    };
                    SocketEmitter.emit(&cl.emitter, .done, std.mem.asBytes(&stats));
                    cl.finishToIdle(step_done_ns);
                } else {
                    cl.cur_tok = tok;
                }
            }
        } else if (!has_active) {
            // Reclaim idle slot & KV slab memory back to OS when quiet
            g_slab.engine.evictIdleSlots(now, 60 * std.time.ns_per_s);
            if (now -| last_work_ns >= 30 * std.time.ns_per_s) {
                g_slab.engine.releaseBdecWork();
            }
        }
    }
}

fn runBatchBenchmarkSuite() !void {
    if (comptime !arch.SUPPORTS_BATCHING) unreachable;
    printOverheadAudit();

    // 1. Greedy Parity: B=4 batched vs B=1 sequential on 4 distinct prompts
    printStdout("=== 1. Batched Greedy Parity (B=4 Concurrent vs B=1 Sequential, 32 tok each) ===\n", .{});
    const prompts = [4][]const u8{
        "What is 19 * 23? Answer briefly.",
        "List 3 planets in the solar system.",
        "Write a one-sentence definition of gravity.",
        "What is the capital of Japan?",
    };
    const gen_len: usize = 32;
    var seq_toks: [4][gen_len]u32 = undefined;
    var prompt_toks: [4][256]u32 = undefined;
    var prompt_lens: [4]usize = undefined;

    for (prompts, 0..) |text, pi| {
        var msgs: [1]wire.MessageView = .{.{ .role = .user, .content = text, .thinking = "", .tc_start = 0, .n_tool_calls = 0 }};
        var req = wire.ParsedRequest{
            .hdr = .{ .magic = proto.MAGIC, .payload_bytes = 0, .max_tokens = gen_len, .temp = 0.0, .repeat_penalty = 1.0, .top_k = 1, .flags = proto.FLAG_RESET_CACHE, .n_msgs = 1 },
            .msgs = &msgs,
            .n_msgs = 1,
        };
        var marks: proto.TemplateMarks = .{};
        prompt_lens[pi] = try proto.renderChatTokens(&g_slab.tokenizer, &req, &prompt_toks[pi], &marks);

        g_slab.engine.setActiveSlot(0);
        g_slab.engine.resetSlot(0);
        var slices = [_][]const u32{prompt_toks[pi][0..prompt_lens[pi]]};
        var bases = [_]u32{0};
        var tok = g_slab.engine.prefillMultiSampleSlot(0, &bases, &slices, 0.0, 1, 1.0);
        seq_toks[pi][0] = tok;
        for (1..gen_len) |step| {
            tok = g_slab.engine.decodeStep(@intCast(prompt_lens[pi] + step - 1), tok, 0.0, 1, 1.0);
            seq_toks[pi][step] = tok;
        }
    }

    // Now run all 4 concurrently in B=4 batched decode!
    var b_slots: [4]usize = undefined;
    var b_toks: [4][gen_len]u32 = undefined;
    var items: [4]metal4.DecodeItem = undefined;
    var out_toks: [4]u32 = undefined;
    for (0..4) |pi| {
        const s = try g_slab.engine.acquireSlot(prompt_toks[pi][0..prompt_lens[pi]], @intCast(pi + 1), @intCast(pi + 1));
        b_slots[pi] = s;
        g_slab.engine.setActiveSlot(s);
        g_slab.engine.resetSlot(s);
        var slices = [_][]const u32{prompt_toks[pi][0..prompt_lens[pi]]};
        var bases = [_]u32{0};
        const tok0 = g_slab.engine.prefillMultiSampleSlot(0, &bases, &slices, 0.0, 1, 1.0);
        b_toks[pi][0] = tok0;
        items[pi] = .{ .slot_idx = s, .pos = @intCast(prompt_lens[pi]), .token_id = tok0, .temp = 0.0, .top_k = 1, .repeat_penalty = 1.0 };
    }
    for (1..gen_len) |step| {
        try g_slab.engine.decodeBatchStep(&items, &out_toks);
        for (0..4) |pi| {
            b_toks[pi][step] = out_toks[pi];
            items[pi].pos += 1;
            items[pi].token_id = out_toks[pi];
        }
    }
    var total_match: usize = 0;
    for (0..4) |pi| {
        var matched: usize = 0;
        for (0..gen_len) |step| {
            if (seq_toks[pi][step] == b_toks[pi][step]) matched += 1;
        }
        total_match += matched;
        printStdout("  Slot {d} greedy parity: {d}/{d} exact tokens match\n", .{ pi, matched, gen_len });
    }
    printStdout("  Total B=4 vs B=1 exact greedy parity: {d}/{d}\n\n", .{ total_match, 4 * gen_len });

    // 2. Exact Top-64 Sampling Audit on ALL 4 slots in B=4 batched decode!
    printStdout("=== 2. Batched Exact Top-64 Sampling Audit (B=4, temp=1.0, top_k=64) ===\n", .{});
    for (0..4) |pi| {
        items[pi].temp = 1.0;
        items[pi].top_k = 64;
    }
    const ev_audit = try g_slab.engine.submitDecodeBatchChunk(0, &items);
    g_slab.engine.finishDecodeBatchChunk(0, ev_audit, 4, &out_toks);
    for (0..4) |pi| {
        const audit = g_slab.engine.auditBatchedTopK(0, pi);
        printStdout("  Slot {d}: GPU vs CPU Exact Match: {d}/64 | Sampled in Top-64: {} | Max Logit Diff: {d:.5}\n", .{
            pi, audit.matched, audit.sampled_in_topk, audit.max_logit_diff,
        });
        if (audit.matched != 64 or !audit.sampled_in_topk or audit.max_logit_diff > 0.002) return error.BatchedSamplingAuditFailed;
    }
    for (b_slots) |s| {
        g_slab.engine.resetSlot(s);
        g_slab.engine.releaseSlot(s, 10);
    }
    printStdout("\n", .{});

    // 3. Cross-Slot Shared System Prompt Prefix Reuse Test (4 subagents sharing system prompt)
    printStdout("=== 3. Cross-Slot Shared System Prompt Reuse (4 Concurrent Subagents) ===\n", .{});
    const sys_prompt = "You are a distributed systems diagnostic subagent. Follow strict verification rules. " ++
        "Always check telemetry, memory footprint, tail latency, cache hit ratios, and kernel occupancy before reporting. " ++
        "Be concise, precise, and structured in your engineering output. " ++
        "Do not fabricate measurements or skip verification steps under any circumstances. " ++
        "Report exact byte counts, token rates, and bottleneck classifications whenever available.";
    var share_slots: [4]usize = undefined;
    var share_toks: [2048]u32 = undefined;
    for (0..4) |pi| {
        var msgs: [2]wire.MessageView = .{
            .{ .role = .system, .content = sys_prompt, .thinking = "", .tc_start = 0, .n_tool_calls = 0 },
            .{ .role = .user, .content = prompts[pi], .thinking = "", .tc_start = 0, .n_tool_calls = 0 },
        };
        var req = wire.ParsedRequest{
            .hdr = .{ .magic = proto.MAGIC, .payload_bytes = 0, .max_tokens = 16, .temp = 0.0, .repeat_penalty = 1.0, .top_k = 1, .flags = 0, .n_msgs = 2 },
            .msgs = &msgs,
            .n_msgs = 2,
        };
        var marks: proto.TemplateMarks = .{};
        const plen = try proto.renderChatTokens(&g_slab.tokenizer, &req, &share_toks, &marks);
        const s = try g_slab.engine.acquireSlot(share_toks[0..plen], @intCast(20 + pi), @intCast(20 + pi));
        share_slots[pi] = s;
        g_slab.engine.setActiveSlot(s);
        const reused = g_slab.engine.preparePrefixReuseSlot(s, share_toks[0..plen]);
        // Prefill up to sys_end then remainder
        var cur: usize = reused;
        while (cur < plen) {
            var next_stop: usize = @min(cur + metal4.PREFILL_MAX_B, plen);
            if (marks.system_end_pos > cur and marks.system_end_pos < next_stop) next_stop = marks.system_end_pos;
            var sls = [_][]const u32{share_toks[cur..next_stop]};
            var bs = [_]u32{@intCast(cur)};
            if (next_stop == plen) {
                _ = g_slab.engine.prefillMultiSampleSlot(0, &bs, &sls, 0.0, 1, 1.0);
            } else {
                const ev = g_slab.engine.prefillMultiAsync(0, &bs, &sls);
                g_slab.engine.waitEvent(ev);
            }
            cur = next_stop;
            if (cur == marks.system_end_pos) g_slab.engine.saveConvCheckpointSlot(s, @intCast(cur), 1);
        }
        printStdout("  Subagent {d} (slot {d}): prompt={d} tok, reused={d} tok (sys_end={d})\n", .{ pi, s, plen, reused, marks.system_end_pos });
        if (pi > 0 and reused != marks.system_end_pos) return error.CrossSlotPrefixReuseFailed;
    }
    for (share_slots) |s| {
        g_slab.engine.resetSlot(s);
        g_slab.engine.releaseSlot(s, 30);
    }
    g_slab.engine.evictIdleSlots(1000, 10);
    printStdout("\n", .{});

    // 4. Batched Throughput & Memory Scaling Sweep (B = 1, 2, 4, 5, 8, 16, 32)
    printStdout("=== 4. Batched Decode Scaling Sweep (pp128 + 64 decode steps per slot) ===\n", .{});
    printStdout("  B   | Profile         | Time (ms) | Agg tok/s | Per-Agent | Speedup | Live RAM (KV+Slots)\n", .{});
    printStdout("  ----+-----------------+-----------+-----------+-----------+---------+--------------------\n", .{});

    var pbuf: [4096]u8 = undefined;
    const chunk = "The quick brown fox jumps over the lazy dog near the quiet river bank. ";
    var pbytes: usize = 0;
    while (pbytes + chunk.len < 600) {
        @memcpy(pbuf[pbytes .. pbytes + chunk.len], chunk);
        pbytes += chunk.len;
    }
    var raw_msgs: [1]wire.MessageView = .{.{ .role = .raw, .content = pbuf[0..pbytes], .thinking = "", .tc_start = 0, .n_tool_calls = 0 }};
    var raw_req = wire.ParsedRequest{
        .hdr = .{ .magic = proto.MAGIC, .payload_bytes = 0, .max_tokens = 64, .temp = 0.0, .repeat_penalty = 1.0, .top_k = 1, .flags = 0, .n_msgs = 1 },
        .msgs = &raw_msgs,
        .n_msgs = 1,
    };
    var raw_marks: proto.TemplateMarks = .{};
    var base_prompt: [512]u32 = undefined;
    const base_plen = try proto.renderChatTokens(&g_slab.tokenizer, &raw_req, &base_prompt, &raw_marks);

    const batch_sizes = [_]usize{ 1, 2, 3, 4, 5, 6, 8, 16, 32 };
    var b1_agg_x10: u64 = 0;
    var sweep_items: [32]metal4.DecodeItem = undefined;
    var sweep_out: [32]u32 = undefined;
    var sweep_slots: [32]usize = undefined;

    for (batch_sizes) |B| {
        for (0..B) |i| {
            const s = try g_slab.engine.acquireSlot(base_prompt[0..base_plen], @intCast(100 + i), @intCast(100 + i));
            sweep_slots[i] = s;
            g_slab.engine.setActiveSlot(s);
            g_slab.engine.resetSlot(s);
            var cur: usize = 0;
            var tok0: u32 = 0;
            while (cur < base_plen) {
                const next = @min(cur + metal4.PREFILL_MAX_B, base_plen);
                var sls = [_][]const u32{base_prompt[cur..next]};
                var bs = [_]u32{@intCast(cur)};
                if (next == base_plen) {
                    tok0 = g_slab.engine.prefillMultiSampleSlot(0, &bs, &sls, 0.0, 1, 1.0);
                } else {
                    const ev = g_slab.engine.prefillMultiAsync(0, &bs, &sls);
                    g_slab.engine.waitEvent(ev);
                }
                cur = next;
            }
            sweep_items[i] = .{ .slot_idx = s, .pos = @intCast(base_plen), .token_id = tok0, .temp = 0.0, .top_k = 1, .repeat_penalty = 1.0 };
        }

        // Warmup 2 steps
        for (0..2) |_| {
            try g_slab.engine.decodeBatchStep(sweep_items[0..B], sweep_out[0..B]);
            for (0..B) |i| {
                sweep_items[i].pos += 1;
                sweep_items[i].token_id = sweep_out[i];
            }
        }

        const n_steps: usize = 64;
        const t0 = nowNs();
        for (0..n_steps) |_| {
            try g_slab.engine.decodeBatchStep(sweep_items[0..B], sweep_out[0..B]);
            for (0..B) |i| {
                sweep_items[i].pos += 1;
                sweep_items[i].token_id = sweep_out[i];
            }
        }
        const dt_ns = nowNs() - t0;
        g_slab.engine.refreshMemoryStats();
        const ms_x10 = dt_ns / 100_000;
        const agg_x10 = (@as(u64, B * n_steps) * 10_000_000_000) / dt_ns;
        const per_x10 = (@as(u64, n_steps) * 10_000_000_000) / dt_ns;
        if (B == 1) b1_agg_x10 = agg_x10;
        const spd_x100 = if (b1_agg_x10 > 0) (agg_x10 * 100) / b1_agg_x10 else 100;
        const kv_mib = g_slab.engine.kv_bytes / (1024 * 1024);
        const st_mib_x10 = (g_slab.engine.conv_total_bytes * 10) / (1024 * 1024);
        const prof = if (B == 1) "GEMV B=1       " else if (B == 2) "MV4-GEMV B=2   " else if (B <= metal4.Metal4Engine.MV_MAX_B) "MV4-GEMV B=3..4" else if (B <= 8) "MMA NT=1 B=5..8" else "MMA NT=2..4    ";

        printStdout("  {d: >3} | {s} | {d: >7}.{d} | {d: >7}.{d} | {d: >7}.{d} | {d: >3}.{d:0>2}x | {d} MiB KV + {d}.{d} MiB slots\n", .{
            B, prof,
            ms_x10 / 10, ms_x10 % 10,
            agg_x10 / 10, agg_x10 % 10,
            per_x10 / 10, per_x10 % 10,
            spd_x100 / 100, spd_x100 % 100,
            kv_mib, st_mib_x10 / 10, st_mib_x10 % 10,
        });

        for (0..B) |i| {
            g_slab.engine.resetSlot(sweep_slots[i]);
            g_slab.engine.releaseSlot(sweep_slots[i], 200);
        }
        g_slab.engine.evictIdleSlots(1000, 10);
    }

    // 5. Long-Context Batched Decode (pos >= 512, Split-K GQA path)
    printStdout("\n=== 5. Long-Context Batched Decode (B=4, pp512 -> Split-K GQA path, 64 steps) ===\n", .{});
    var lpbytes: usize = 0;
    while (lpbytes + chunk.len < 2400) {
        @memcpy(pbuf[lpbytes .. lpbytes + chunk.len], chunk);
        lpbytes += chunk.len;
    }
    raw_msgs[0].content = pbuf[0..lpbytes];
    var long_prompt: [1024]u32 = undefined;
    const long_plen = try proto.renderChatTokens(&g_slab.tokenizer, &raw_req, &long_prompt, &raw_marks);
    for (0..4) |i| {
        const s = try g_slab.engine.acquireSlot(long_prompt[0..long_plen], @intCast(300 + i), @intCast(300 + i));
        sweep_slots[i] = s;
        g_slab.engine.setActiveSlot(s);
        g_slab.engine.resetSlot(s);
        var cur: usize = 0;
        var tok0: u32 = 0;
        while (cur < long_plen) {
            const next = @min(cur + metal4.PREFILL_MAX_B, long_plen);
            var sls = [_][]const u32{long_prompt[cur..next]};
            var bs = [_]u32{@intCast(cur)};
            if (next == long_plen) {
                tok0 = g_slab.engine.prefillMultiSampleSlot(0, &bs, &sls, 0.0, 1, 1.0);
            } else {
                const ev = g_slab.engine.prefillMultiAsync(0, &bs, &sls);
                g_slab.engine.waitEvent(ev);
            }
            cur = next;
        }
        sweep_items[i] = .{ .slot_idx = s, .pos = @intCast(long_plen), .token_id = tok0, .temp = 0.0, .top_k = 1, .repeat_penalty = 1.0 };
    }
    const lt0 = nowNs();
    for (0..64) |_| {
        try g_slab.engine.decodeBatchStep(sweep_items[0..4], sweep_out[0..4]);
        for (0..4) |i| {
            sweep_items[i].pos += 1;
            sweep_items[i].token_id = sweep_out[i];
        }
    }
    const ldt = nowNs() - lt0;
    const lagg_x10 = (@as(u64, 4 * 64) * 10_000_000_000) / ldt;
    const lper_x10 = (@as(u64, 64) * 10_000_000_000) / ldt;
    printStdout("  B=4 @ {d} ctx (Split-K GQA): {d}.{d} agg tok/s ({d}.{d} tok/s per agent)\n", .{
        long_plen, lagg_x10 / 10, lagg_x10 % 10, lper_x10 / 10, lper_x10 % 10,
    });
    for (0..4) |i| {
        g_slab.engine.resetSlot(sweep_slots[i]);
        g_slab.engine.releaseSlot(sweep_slots[i], 400);
    }
    g_slab.engine.evictIdleSlots(1000, 10);
    g_slab.engine.releaseBdecWork();
}
