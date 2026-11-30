const std = @import("std");
const wire = @import("wire");
const prefix_mod = @import("prefix");
const gguf_common = @import("gguf_common");
const gemma4 = @import("gemma4");
const lfm3 = @import("lfm3");
const bonsai = @import("bonsai");

const HEADER_BUF_CAP: usize = 16 * 1024 * 1024;
const TEXT_IO_CAP: usize = 512 * 1024;
const TOK_IO_CAP: usize = 131072;
const FRAME_IO_CAP: usize = 4096;
const MAX_GENERIC_TENSORS: usize = 1024;

const MAX_WASM_TOOLS: usize = 64;
const MAX_WASM_MSGS: usize = 512;
const MAX_WASM_CALLS: usize = 128;
const MAX_WASM_PARAMS: usize = 512;

pub const ActiveArch = enum(u32) {
    none = 0,
    gemma4 = gemma4.WIRE_ARCH, // 1
    lfm3 = lfm3.WIRE_ARCH, // 2
    bonsai = bonsai.WIRE_ARCH, // 3
};

/// Architecture-agnostic tensor descriptor exported over WASM linear memory (48 B).
/// `name_off` + `name_len` slice directly into the loaded GGUF header buffer (zero-copy).
pub const GenericTensorEntry = extern struct {
    name_off: u32 = 0,
    name_len: u32 = 0,
    offset: u64 = 0,
    bytes: u64 = 0,
    ggml_type: u32 = 0,
    n_dims: u32 = 0,
    dims: [4]u32 = .{ 1, 1, 1, 1 },
};

/// Architecture-agnostic model header metadata exported over WASM linear memory (88 B).
pub const GenericModelInfo = extern struct {
    wire_arch: u32 = 0,
    file_type: u32 = 0,
    data_start: u64 = 0,
    n_tensors: u32 = 0,
    n_layers: u32 = 0,
    d_model: u32 = 0,
    d_ffn: u32 = 0,
    n_vocab: u32 = 0,
    context_length: u32 = 0,
    n_head: u32 = 0,
    n_head_kv: u32 = 0,
    head_dim: u32 = 0,
    rope_dim: u32 = 0,
    swa_window: u32 = 0,
    eos_token_id: u32 = 0,
    bos_token_id: u32 = 0,
    rms_eps: f32 = 1e-6,
    rope_freq_base: f32 = 10000.0,
    rope_freq_base_swa: f32 = 10000.0,
    n_tokens: u32 = 0,
    _pad: u32 = 0,
};

comptime {
    if (@sizeOf(GenericTensorEntry) != 48) @compileError("GenericTensorEntry ABI must be 48 bytes");
    if (@sizeOf(GenericModelInfo) != 88) @compileError("GenericModelInfo ABI must be 88 bytes");
}

/// Only one architecture's tokenizer is live at a time — union keeps BSS at max(arch) (~713 KiB).
const ActiveTokenizer = union(ActiveArch) {
    none: void,
    gemma4: gemma4.tokenizer.Tokenizer,
    lfm3: lfm3.tokenizer.Tokenizer,
    bonsai: bonsai.tokenizer.Tokenizer,
};

const ActiveParser = union(ActiveArch) {
    none: void,
    gemma4: gemma4.protocol.StreamParser,
    lfm3: lfm3.protocol.StreamParser,
    bonsai: bonsai.protocol.StreamParser,
};

var g_header_buf: [HEADER_BUF_CAP]u8 = undefined;
var g_header_len: usize = 0;

var g_active_arch: ActiveArch = .none;
var g_generic_info: GenericModelInfo = .{};
var g_tensors: [MAX_GENERIC_TENSORS]GenericTensorEntry = undefined;
var g_bonsai_parsed: bonsai.gguf.ParsedHeader = undefined;

var g_tokenizer: ActiveTokenizer = .none;
var g_parser: ActiveParser = .none;
var g_prefix: prefix_mod.Prefix = undefined;
var g_last_marks: wire.TemplateMarks = .{};

var g_text_io: [TEXT_IO_CAP]u8 = undefined;
var g_tok_io: [TOK_IO_CAP]u32 = undefined;
var g_frame_io: [FRAME_IO_CAP]u8 = undefined;

var g_req_tools: [MAX_WASM_TOOLS]wire.ToolSpec = undefined;
var g_req_msgs: [MAX_WASM_MSGS]wire.MessageView = undefined;
var g_req_calls: [MAX_WASM_CALLS]wire.ToolCallView = undefined;
var g_req_params: [MAX_WASM_PARAMS]wire.ToolParamView = undefined;

// ============================================================================
// Bounds-checked Generic GGUF Header Scanner (works on header-only prefixes)
// ============================================================================
const Cursor = struct {
    buf: []const u8,
    pos: usize = 0,

    fn take(self: *Cursor, n: u64) ![]const u8 {
        if (n > self.buf.len - self.pos) return error.TruncatedGguf;
        const start = self.pos;
        self.pos += @intCast(n);
        return self.buf[start..self.pos];
    }

    fn read(self: *Cursor, comptime T: type) !T {
        const slice = try self.take(@sizeOf(T));
        return std.mem.readInt(T, slice[0..@sizeOf(T)], .little);
    }

    fn readStr(self: *Cursor) ![]const u8 {
        const slen = try self.read(u64);
        return self.take(slen);
    }

    fn readU32Flex(self: *Cursor, vtype: u32) !?u32 {
        return switch (vtype) {
            4 => try self.read(u32),
            5 => @bitCast(try self.read(i32)),
            10 => @intCast(try self.read(u64)),
            11 => @intCast(@as(u64, @bitCast(try self.read(i64)))),
            else => null,
        };
    }

    fn readF32Flex(self: *Cursor, vtype: u32) !?f32 {
        return switch (vtype) {
            6 => @bitCast(try self.read(u32)),
            12 => @floatCast(@as(f64, @bitCast(try self.read(u64)))),
            else => null,
        };
    }

    fn skipVal(self: *Cursor, vtype: u32) !void {
        const sz = gguf_common.scalarSize(vtype);
        if (sz != 0) {
            _ = try self.take(sz);
            return;
        }
        if (vtype == 8) {
            _ = try self.readStr();
        } else if (vtype == 9) {
            const elem = try self.read(u32);
            const count = try self.read(u64);
            const esz = gguf_common.scalarSize(elem);
            if (esz != 0) {
                if (count > (self.buf.len - self.pos) / esz) return error.TruncatedGguf;
                _ = try self.take(count * esz);
            } else if (elem == 8 and count <= 1_048_576) {
                for (0..@as(usize, @intCast(count))) |_| _ = try self.readStr();
            } else {
                return error.UnsupportedGgufMetadata;
            }
        } else {
            return error.UnsupportedGgufMetadata;
        }
    }
};

const GenericScan = struct {
    arch: ActiveArch = .none,
    info: GenericModelInfo = .{},
    tokens_kv_off: usize = 0,
    n_tokens: u32 = 0,
};

fn classifyArch(name: []const u8) ActiveArch {
    if (std.mem.eql(u8, name, "gemma4")) return .gemma4;
    if (std.mem.eql(u8, name, "lfm3")) return .lfm3;
    if (std.mem.eql(u8, name, "qwen35") or
        std.mem.eql(u8, name, "qwen3") or
        std.mem.eql(u8, name, "qwen3_next") or
        std.mem.eql(u8, name, "bonsai"))
    {
        return .bonsai;
    }
    return .none;
}

fn scanGenericHeader(buf: []const u8, tensors_out: []GenericTensorEntry) !GenericScan {
    var cur = Cursor{ .buf = buf };
    if (!std.mem.eql(u8, try cur.take(4), "GGUF")) return error.InvalidGgufMagic;
    const version = try cur.read(u32);
    if (version < 2 or version > 3) return error.UnsupportedGgufVersion;

    const n_tensors = try cur.read(u64);
    const n_kv = try cur.read(u64);
    if (n_tensors > tensors_out.len or n_kv > 16384) return error.UnsupportedGgufMetadata;

    var res: GenericScan = .{};
    var alignment: usize = 32;

    for (0..@as(usize, @intCast(n_kv))) |_| {
        const key = try cur.readStr();
        const vtype = try cur.read(u32);

        if (std.mem.eql(u8, key, "general.architecture") and vtype == 8) {
            res.arch = classifyArch(try cur.readStr());
        } else if (std.mem.eql(u8, key, "general.alignment")) {
            if (try cur.readU32Flex(vtype)) |a| {
                if (a > 0 and (a & (a - 1)) == 0) alignment = a;
            } else try cur.skipVal(vtype);
        } else if (std.mem.eql(u8, key, "general.file_type")) {
            if (try cur.readU32Flex(vtype)) |ft| res.info.file_type = ft else try cur.skipVal(vtype);
        } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
            const atype = try cur.read(u32);
            const alen = try cur.read(u64);
            if (atype != 8 or alen > 1_048_576) return error.InvalidTokenTable;
            res.tokens_kv_off = cur.pos;
            res.n_tokens = @intCast(alen);
            res.info.n_tokens = res.n_tokens;
            res.info.n_vocab = res.n_tokens;
            for (0..@as(usize, @intCast(alen))) |_| _ = try cur.readStr();
        } else if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id")) {
            if (try cur.readU32Flex(vtype)) |v| res.info.eos_token_id = v else try cur.skipVal(vtype);
        } else if (std.mem.eql(u8, key, "tokenizer.ggml.bos_token_id")) {
            if (try cur.readU32Flex(vtype)) |v| res.info.bos_token_id = v else try cur.skipVal(vtype);
        } else if (std.mem.indexOfScalar(u8, key, '.')) |dot| {
            const suffix = key[dot + 1 ..];
            if (std.mem.eql(u8, suffix, "block_count")) {
                if (try cur.readU32Flex(vtype)) |v| res.info.n_layers = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "context_length")) {
                if (try cur.readU32Flex(vtype)) |v| res.info.context_length = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "embedding_length")) {
                if (try cur.readU32Flex(vtype)) |v| res.info.d_model = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "feed_forward_length")) {
                if (try cur.readU32Flex(vtype)) |v| res.info.d_ffn = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "attention.head_count")) {
                if (try cur.readU32Flex(vtype)) |v| res.info.n_head = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "attention.head_count_kv")) {
                if (vtype == 9) {
                    const elem = try cur.read(u32);
                    const count = try cur.read(u64);
                    const esz = gguf_common.scalarSize(elem);
                    if (esz == 0 or count > 4096) return error.UnsupportedGgufMetadata;
                    var max_kv: u32 = 0;
                    for (0..@as(usize, @intCast(count))) |_| {
                        if (elem == 4 or elem == 5) {
                            const h = try cur.read(u32);
                            if (h > max_kv) max_kv = h;
                        } else {
                            _ = try cur.take(esz);
                        }
                    }
                    res.info.n_head_kv = max_kv;
                } else if (try cur.readU32Flex(vtype)) |v| {
                    res.info.n_head_kv = v;
                } else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "attention.key_length")) {
                if (try cur.readU32Flex(vtype)) |v| res.info.head_dim = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "attention.sliding_window")) {
                if (try cur.readU32Flex(vtype)) |v| res.info.swa_window = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "rope.dimension_count")) {
                if (try cur.readU32Flex(vtype)) |v| res.info.rope_dim = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "rope.freq_base")) {
                if (try cur.readF32Flex(vtype)) |v| res.info.rope_freq_base = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "rope.freq_base_swa")) {
                if (try cur.readF32Flex(vtype)) |v| res.info.rope_freq_base_swa = v else try cur.skipVal(vtype);
            } else if (std.mem.eql(u8, suffix, "attention.layer_norm_rms_epsilon")) {
                if (try cur.readF32Flex(vtype)) |v| res.info.rms_eps = v else try cur.skipVal(vtype);
            } else {
                try cur.skipVal(vtype);
            }
        } else {
            try cur.skipVal(vtype);
        }
    }

    if (res.arch == .none) return error.UnsupportedArchitecture;
    if (res.tokens_kv_off == 0 or res.n_tokens == 0) return error.MissingTokenTable;
    res.info.wire_arch = @intFromEnum(res.arch);
    if (res.info.head_dim == 0 and res.info.n_head > 0 and res.info.d_model > 0) {
        res.info.head_dim = res.info.d_model / res.info.n_head;
    }

    const n_t: usize = @intCast(n_tensors);
    for (0..n_t) |ti| {
        const name = try cur.readStr();
        const name_off: u32 = @intCast(@intFromPtr(name.ptr) - @intFromPtr(buf.ptr));
        const n_dims = try cur.read(u32);
        if (n_dims == 0 or n_dims > 4) return error.InvalidTensorShape;
        var dims: [4]u32 = .{ 1, 1, 1, 1 };
        var ne_rows: u64 = 1;
        var ne0: u64 = 1;
        for (0..n_dims) |di| {
            const d = try cur.read(u64);
            dims[di] = @intCast(@min(d, std.math.maxInt(u32)));
            if (di == 0) ne0 = d else ne_rows = std.math.mul(u64, ne_rows, d) catch return error.InvalidTensorShape;
        }
        const ggml_type = try cur.read(u32);
        const rel_off = try cur.read(u64);
        const t_bytes = gguf_common.ggmlTensorBytes(ggml_type, ne0, ne_rows) catch 0;
        tensors_out[ti] = .{
            .name_off = name_off,
            .name_len = @intCast(name.len),
            .offset = rel_off,
            .bytes = t_bytes,
            .ggml_type = ggml_type,
            .n_dims = n_dims,
            .dims = dims,
        };
    }

    const data_start: u64 = @intCast(std.mem.alignForward(usize, cur.pos, alignment));
    res.info.data_start = data_start;
    res.info.n_tensors = @intCast(n_t);
    for (0..n_t) |ti| {
        tensors_out[ti].offset += data_start;
    }

    return res;
}

// ============================================================================
// Shared Buffer Locations
// ============================================================================
export fn nanite_header_buf_ptr() usize {
    return @intFromPtr(&g_header_buf);
}

export fn nanite_header_buf_cap() usize {
    return HEADER_BUF_CAP;
}

export fn nanite_text_io_ptr() usize {
    return @intFromPtr(&g_text_io);
}

export fn nanite_text_io_cap() usize {
    return TEXT_IO_CAP;
}

export fn nanite_tok_io_ptr() usize {
    return @intFromPtr(&g_tok_io);
}

export fn nanite_tok_io_cap() usize {
    return TOK_IO_CAP;
}

export fn nanite_frame_io_ptr() usize {
    return @intFromPtr(&g_frame_io);
}

// ============================================================================
// Generic Header Init, Architecture Discovery & Tensor Catalog
// ============================================================================
export fn nanite_init_header(len: u32) i32 {
    g_active_arch = .none;
    g_tokenizer = .none;
    g_parser = .none;
    g_generic_info = .{};
    if (len == 0 or len > HEADER_BUF_CAP) return -1;
    g_header_len = len;
    const buf = g_header_buf[0..g_header_len];

    var scan = scanGenericHeader(buf, &g_tensors) catch |err| {
        return if (err == error.UnsupportedArchitecture) -3 else -2;
    };

    switch (scan.arch) {
        .gemma4 => {
            if (scan.info.eos_token_id == 0) scan.info.eos_token_id = gemma4.tokenizer.TOK_EOS;
            if (scan.info.bos_token_id == 0) scan.info.bos_token_id = gemma4.tokenizer.TOK_BOS;
            if (scan.info.swa_window == 0) scan.info.swa_window = gemma4.gguf.SWA_WINDOW;
            g_tokenizer = .{ .gemma4 = undefined };
            g_tokenizer.gemma4.initInPlaceSlice(buf, scan.tokens_kv_off, scan.n_tokens);
            g_parser = .{ .gemma4 = gemma4.protocol.StreamParser.init(false) };
        },
        .lfm3 => {
            if (scan.info.eos_token_id == 0) scan.info.eos_token_id = lfm3.tokenizer.TOK_IM_END;
            if (scan.info.bos_token_id == 0) scan.info.bos_token_id = lfm3.tokenizer.TOK_BOS;
            if (scan.info.swa_window == 0) scan.info.swa_window = lfm3.gguf.SWA_WINDOW;
            g_tokenizer = .{ .lfm3 = undefined };
            g_tokenizer.lfm3.initInPlaceSlice(buf, scan.tokens_kv_off, scan.n_tokens);
            g_parser = .{ .lfm3 = lfm3.protocol.StreamParser.init(false) };
        },
        .bonsai => {
            g_bonsai_parsed.parse(buf) catch return -2;
            g_tokenizer = .{ .bonsai = undefined };
            g_tokenizer.bonsai.initInPlaceHeader(buf, &g_bonsai_parsed);
            g_parser = .{ .bonsai = bonsai.protocol.StreamParser.init(false) };
            scan.info.eos_token_id = g_bonsai_parsed.info.eos_token_id;
            scan.info.bos_token_id = g_bonsai_parsed.info.bos_token_id;
            scan.info.rms_eps = g_bonsai_parsed.info.rms_eps;
            scan.info.rope_freq_base = g_bonsai_parsed.info.rope_freq_base;
        },
        .none => return -3,
    }

    g_generic_info = scan.info;
    g_active_arch = scan.arch;
    g_prefix = .{};
    return 0;
}

export fn nanite_active_arch() u32 {
    return @intFromEnum(g_active_arch);
}

export fn nanite_generic_info_ptr() usize {
    return @intFromPtr(&g_generic_info);
}

export fn nanite_generic_info_size() usize {
    return @sizeOf(GenericModelInfo);
}

export fn nanite_tensor_count() u32 {
    return g_generic_info.n_tensors;
}

export fn nanite_tensors_ptr() usize {
    return @intFromPtr(&g_tensors);
}

export fn nanite_tensor_entry_size() usize {
    return @sizeOf(GenericTensorEntry);
}

export fn nanite_data_start() u64 {
    return g_generic_info.data_start;
}

// ============================================================================
// Bonsai Structured Descriptors (active when nanite_active_arch() == 3)
// ============================================================================
export fn nanite_model_info_ptr() usize {
    return @intFromPtr(&g_bonsai_parsed.info);
}

export fn nanite_model_info_size() usize {
    return @sizeOf(bonsai.gguf.ModelInfo);
}

export fn nanite_layers_ptr() usize {
    return @intFromPtr(&g_bonsai_parsed.layers);
}

export fn nanite_layer_desc_size() usize {
    return @sizeOf(bonsai.gguf.LayerDesc);
}

export fn nanite_signs_ptr() usize {
    return @intFromPtr(&g_bonsai_parsed.signs_f32);
}

// ============================================================================
// Runtime-Dispatched Zero-Copy Tokenizer
// ============================================================================
export fn nanite_encode(text_len: u32, parse_special: u32) i32 {
    if (text_len > TEXT_IO_CAP) return -1;
    var out_len: usize = 0;
    const text = g_text_io[0..text_len];
    const special = parse_special != 0;
    switch (g_tokenizer) {
        .none => return -3,
        .gemma4 => |*t| t.encode(text, special, &g_tok_io, &out_len) catch return -2,
        .lfm3 => |*t| t.encode(text, special, &g_tok_io, &out_len) catch return -2,
        .bonsai => |*t| t.encode(text, special, &g_tok_io, &out_len) catch return -2,
    }
    return @intCast(out_len);
}

export fn nanite_decode_token(tid: u32) u32 {
    var tmp: [256]u8 = undefined;
    const bytes: []const u8 = switch (g_tokenizer) {
        .none => "",
        .gemma4 => |*t| if (tid < gemma4.gguf.N_VOCAB_TOTAL) t.decodeTokenBytes(tid, &tmp) else "",
        .lfm3 => |*t| if (tid < lfm3.gguf.N_VOCAB_TOTAL) t.decodeTokenBytes(tid, &tmp) else "",
        .bonsai => |*t| t.decodeTokenBytes(tid, &tmp),
    };
    @memcpy(g_text_io[0..bytes.len], bytes);
    return @intCast(bytes.len);
}

export fn nanite_is_eos(tid: u32) u32 {
    const is_eos = switch (g_active_arch) {
        .none => false,
        .gemma4 => gemma4.isEosToken(tid),
        .lfm3 => lfm3.isEosToken(tid),
        .bonsai => bonsai.isEosToken(tid),
    };
    return @intFromBool(is_eos);
}

// ============================================================================
// Runtime-Dispatched Chat Template Renderer (NNT1 Binary Payload -> Tokens)
// ============================================================================
export fn nanite_render_chat_nnt1(flags: u32, payload_len: u32) i32 {
    if (g_active_arch == .none) return -3;
    if (payload_len > TEXT_IO_CAP) return -1;
    const f8: u8 = @intCast(flags & 0xFF);
    if (!wire.validRequestFlags(f8)) return -4;

    const hdr: wire.RequestHeader = .{
        .magic = wire.MAGIC,
        .payload_bytes = payload_len,
        .max_tokens = 0,
        .temp = 0,
        .repeat_penalty = 1.0,
        .top_k = 1,
        .flags = f8,
        .n_msgs = 0,
    };
    var req: wire.ParsedRequest = .{
        .hdr = hdr,
        .tools = &g_req_tools,
        .msgs = &g_req_msgs,
        .tool_calls = &g_req_calls,
        .tool_params = &g_req_params,
    };
    wire.ParsedRequest.parseZeroCopy(hdr, g_text_io[0..payload_len], &req) catch return -2;

    g_last_marks = .{};
    const n: usize = switch (g_tokenizer) {
        .none => return -3,
        .gemma4 => |*t| gemma4.protocol.renderChatTokens(t, &req, &g_tok_io, &g_last_marks) catch return -5,
        .lfm3 => |*t| lfm3.protocol.renderChatTokens(t, &req, &g_tok_io, &g_last_marks) catch return -5,
        .bonsai => |*t| bonsai.protocol.renderChatTokens(t, &req, &g_tok_io, &g_last_marks) catch return -5,
    };
    return @intCast(n);
}

export fn nanite_render_system_end_pos() u32 {
    return g_last_marks.system_end_pos;
}

// ============================================================================
// Runtime-Dispatched Streaming <think> & <tool_call> Parser
// ============================================================================
const BufSink = struct {
    out: []u8,
    out_len: *usize,

    fn emit(ctx: *anyopaque, kind: wire.FrameKind, payload: []const u8) void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        if (s.out_len.* + 4 + payload.len > s.out.len) return;
        const p = s.out_len.*;
        s.out[p] = @backingInt(kind);
        s.out[p + 1] = 0;
        std.mem.writeInt(u16, s.out[p + 2 ..][0..2], @intCast(payload.len), .little);
        if (payload.len > 0) {
            @memcpy(s.out[p + 4 .. p + 4 + payload.len], payload);
        }
        s.out_len.* = p + 4 + payload.len;
    }
};

export fn nanite_parser_reset(start_in_think: u32) void {
    const think = start_in_think != 0;
    g_parser = switch (g_active_arch) {
        .none => .none,
        .gemma4 => .{ .gemma4 = gemma4.protocol.StreamParser.init(think) },
        .lfm3 => .{ .lfm3 = lfm3.protocol.StreamParser.init(think) },
        .bonsai => .{ .bonsai = bonsai.protocol.StreamParser.init(think) },
    };
}

export fn nanite_parser_feed(tid: u32) u32 {
    var flen: usize = 0;
    var sink = BufSink{ .out = &g_frame_io, .out_len = &flen };
    const stop: bool = switch (g_parser) {
        .none => true,
        .gemma4 => |*p| p.feedToken(&g_tokenizer.gemma4, tid, &sink, BufSink.emit),
        .lfm3 => |*p| p.feedToken(&g_tokenizer.lfm3, tid, &sink, BufSink.emit),
        .bonsai => |*p| p.feedToken(&g_tokenizer.bonsai, tid, &sink, BufSink.emit),
    };
    return (@as(u32, if (stop) 0x80000000 else 0)) | @as(u32, @intCast(flen));
}

export fn nanite_parser_finish(stop_reason: u32) u32 {
    const reason = std.enums.fromInt(wire.Stop, stop_reason) orelse .eos;
    const finalized: wire.Stop = switch (g_parser) {
        .none => reason,
        .gemma4 => |*p| p.finish(reason),
        .lfm3 => |*p| p.finish(reason),
        .bonsai => |*p| p.finish(reason),
    };
    return @intFromEnum(finalized);
}

// ============================================================================
// Architecture-Agnostic BLAKE3 Prefix Cache
// ============================================================================
export fn nanite_prefix_reset() void {
    g_prefix.len = 0;
}

export fn nanite_prefix_match(prompt_len: u32) u32 {
    if (prompt_len <= 1 or prompt_len > TOK_IO_CAP or g_prefix.len == 0) return 0;
    return g_prefix.match(g_tok_io[0..prompt_len]);
}

export fn nanite_prefix_record(pos: u32, tid: u32) void {
    if (pos != g_prefix.len or pos >= prefix_mod.Prefix.max_context) return;
    g_prefix.record(pos, tid);
}

export fn nanite_prefix_rewind(matched: u32, prompt_len: u32) void {
    if (prompt_len > TOK_IO_CAP or matched > prompt_len) return;
    g_prefix.rewind(matched, g_tok_io[0..prompt_len]);
}

/// Reference PTQ1_0 128-weight block dequantizer (PrismML spec) for parity verification.
export fn nanite_dequant_ptq1_block() void {
    const src = g_text_io[0..28];
    const d_bits = std.mem.readInt(u16, src[26..28], .little);
    const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
    var out: [128]f32 = undefined;
    var idx: usize = 0;

    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    for (0..5) |n| {
        for (0..16) |m| {
            const q: u8 = src[m] *% pow3[n];
            const xi: i32 = @intCast((@as(u16, q) * 3) >> 8);
            out[idx] = @as(f32, @floatFromInt(xi - 1)) * d;
            idx += 1;
        }
    }
    for (0..5) |n| {
        for (0..8) |m| {
            const q: u8 = src[16 + m] *% pow3[n];
            const xi: i32 = @intCast((@as(u16, q) * 3) >> 8);
            out[idx] = @as(f32, @floatFromInt(xi - 1)) * d;
            idx += 1;
        }
    }
    for (0..4) |n| {
        for (0..2) |h| {
            const q: u8 = src[24 + h] *% pow3[n];
            const xi: i32 = @intCast((@as(u16, q) * 3) >> 8);
            out[idx] = @as(f32, @floatFromInt(xi - 1)) * d;
            idx += 1;
        }
    }
    @memcpy(g_text_io[256 .. 256 + 512], std.mem.sliceAsBytes(&out));
}

// ============================================================================
// Host Unit Tests
// ============================================================================
const TestGgufBuilder = struct {
    buf: []u8,
    pos: usize = 0,

    fn writeBytes(self: *TestGgufBuilder, b: []const u8) void {
        @memcpy(self.buf[self.pos .. self.pos + b.len], b);
        self.pos += b.len;
    }
    fn writeInt(self: *TestGgufBuilder, comptime T: type, v: T) void {
        std.mem.writeInt(T, self.buf[self.pos..][0..@sizeOf(T)], v, .little);
        self.pos += @sizeOf(T);
    }
    fn writeStr(self: *TestGgufBuilder, s: []const u8) void {
        self.writeInt(u64, s.len);
        self.writeBytes(s);
    }
    fn writeKvStr(self: *TestGgufBuilder, k: []const u8, v: []const u8) void {
        self.writeStr(k);
        self.writeInt(u32, 8);
        self.writeStr(v);
    }
    fn writeKvU32(self: *TestGgufBuilder, k: []const u8, v: u32) void {
        self.writeStr(k);
        self.writeInt(u32, 4);
        self.writeInt(u32, v);
    }
    fn writeTensor(self: *TestGgufBuilder, name: []const u8, d0: u64, d1: u64, ggml_type: u32, rel_off: u64) void {
        self.writeStr(name);
        self.writeInt(u32, 2);
        self.writeInt(u64, d0);
        self.writeInt(u64, d1);
        self.writeInt(u32, ggml_type);
        self.writeInt(u64, rel_off);
    }
};

fn buildSyntheticHeader(arch_name: []const u8, is_sp: bool, out: []u8) usize {
    var b = TestGgufBuilder{ .buf = out };
    b.writeBytes("GGUF");
    b.writeInt(u32, 3); // version
    b.writeInt(u64, 1); // n_tensors
    b.writeInt(u64, 4); // n_kv

    b.writeKvStr("general.architecture", arch_name);
    b.writeKvU32("general.file_type", 2);
    // Include architecture block_count key
    var blk_key: [64]u8 = undefined;
    const bk = std.fmt.bufPrint(&blk_key, "{s}.block_count", .{arch_name}) catch unreachable;
    b.writeKvU32(bk, 2);

    // Token table: for SentencePiece (Gemma 4), ensure >= 500 tokens with '▁' and ASCII;
    // for GPT-2 byte BPE (LFM3 / Bonsai), provide full 256 byte tokens in GPT-2 encoding.
    b.writeStr("tokenizer.ggml.tokens");
    b.writeInt(u32, 9); // array
    b.writeInt(u32, 8); // string
    if (is_sp) {
        const n_toks: usize = 600;
        b.writeInt(u64, n_toks);
        for (0..n_toks) |tid| {
            if (tid == 500) {
                b.writeStr("\xE2\x96\x81"); // '▁'
            } else if (tid >= 501 and tid < 501 + 95) {
                const ch = [1]u8{@intCast(32 + (tid - 501))};
                b.writeStr(&ch);
            } else {
                b.writeStr("");
            }
        }
    } else {
        // 256 single-byte GPT-2 BPE tokens
        var byte_to_cp: [256]u16 = undefined;
        var handled: [256]bool = @splat(false);
        var cp_i: usize = '!';
        while (cp_i <= '~') : (cp_i += 1) {
            byte_to_cp[cp_i] = @intCast(cp_i);
            handled[cp_i] = true;
        }
        cp_i = 0xA1;
        while (cp_i <= 0xAC) : (cp_i += 1) {
            byte_to_cp[cp_i] = @intCast(cp_i);
            handled[cp_i] = true;
        }
        cp_i = 0xAE;
        while (cp_i <= 0xFF) : (cp_i += 1) {
            byte_to_cp[cp_i] = @intCast(cp_i);
            handled[cp_i] = true;
        }
        var extra: u16 = 0;
        for (0..256) |bv| {
            if (!handled[bv]) {
                byte_to_cp[bv] = 256 + extra;
                extra += 1;
            }
        }
        b.writeInt(u64, 256);
        for (0..256) |bv| {
            const cp = byte_to_cp[bv];
            if (cp < 0x80) {
                const s = [1]u8{@intCast(cp)};
                b.writeStr(&s);
            } else {
                const s = [2]u8{
                    @intCast(0xC0 | (cp >> 6)),
                    @intCast(0x80 | (cp & 0x3F)),
                };
                b.writeStr(&s);
            }
        }
    }

    b.writeTensor("token_embd.weight", 128, 256, 1, 0);
    return b.pos;
}

test "generic WASM runtime dispatches gemma4, lfm3, and bonsai from GGUF headers" {
    // 1. Gemma 4
    var len = buildSyntheticHeader("gemma4", true, &g_header_buf);
    try std.testing.expectEqual(@as(i32, 0), nanite_init_header(@intCast(len)));
    try std.testing.expectEqual(@as(u32, gemma4.WIRE_ARCH), nanite_active_arch());
    try std.testing.expectEqual(@as(u32, 1), nanite_tensor_count());
    try std.testing.expectEqual(@as(u32, 1), nanite_is_eos(gemma4.tokenizer.TOK_TURN_END));
    try std.testing.expectEqual(@as(u32, 0), nanite_is_eos(505));
    @memcpy(g_text_io[0..5], "Hi ok");
    var n_toks = nanite_encode(5, 0);
    try std.testing.expect(n_toks >= 5);
    const g_dec_len = nanite_decode_token(g_tok_io[0]);
    try std.testing.expectEqualStrings("H", g_text_io[0..g_dec_len]);

    // 2. LFM3
    len = buildSyntheticHeader("lfm3", false, &g_header_buf);
    try std.testing.expectEqual(@as(i32, 0), nanite_init_header(@intCast(len)));
    try std.testing.expectEqual(@as(u32, lfm3.WIRE_ARCH), nanite_active_arch());
    try std.testing.expectEqual(@as(u32, 1), nanite_is_eos(lfm3.tokenizer.TOK_IM_END));
    @memcpy(g_text_io[0..5], "Hello");
    n_toks = nanite_encode(5, 0);
    try std.testing.expectEqual(@as(i32, 5), n_toks);
    const l_dec_len = nanite_decode_token(g_tok_io[0]);
    try std.testing.expectEqualStrings("H", g_text_io[0..l_dec_len]);

    // 3. Bonsai (qwen35) + NNT1 chat template render with xhigh reasoning effort
    len = buildSyntheticHeader("qwen35", false, &g_header_buf);
    try std.testing.expectEqual(@as(i32, 0), nanite_init_header(@intCast(len)));
    try std.testing.expectEqual(@as(u32, bonsai.WIRE_ARCH), nanite_active_arch());
    try std.testing.expectEqual(@as(u32, 1), nanite_is_eos(bonsai.tokenizer.TOK_IM_END));
    // Build a 1-message extended NNT1 payload: user "Hi"
    var p: usize = 0;
    std.mem.writeInt(u16, g_text_io[p..][0..2], 0, .little); // n_tools = 0
    p += 2;
    std.mem.writeInt(u16, g_text_io[p..][0..2], 1, .little); // ext_msgs = 1
    p += 2;
    g_text_io[p] = @backingInt(wire.Role.user);
    g_text_io[p + 1] = 0;
    p += 2;
    std.mem.writeInt(u16, g_text_io[p..][0..2], 0, .little); // tool_ref
    p += 2;
    std.mem.writeInt(u32, g_text_io[p..][0..4], 2, .little); // content len = 2
    p += 4;
    std.mem.writeInt(u32, g_text_io[p..][0..4], 0, .little); // thinking len = 0
    p += 4;
    @memcpy(g_text_io[p .. p + 2], "Hi");
    p += 2;

    const xhigh_flags: u32 = wire.FLAG_EXTENDED_MESSAGES | wire.reasoningFlags(.xhigh);
    const med_flags: u32 = wire.FLAG_EXTENDED_MESSAGES | wire.reasoningFlags(.medium);
    const n_xhigh = nanite_render_chat_nnt1(xhigh_flags, @intCast(p));
    try std.testing.expect(n_xhigh > 100);
    try std.testing.expect(nanite_render_system_end_pos() > 0);
    const n_med = nanite_render_chat_nnt1(med_flags, @intCast(p));
    try std.testing.expect(n_med > 0 and n_med < n_xhigh);
    try std.testing.expectEqual(@as(u32, 0), nanite_render_system_end_pos());

    // 4. Unsupported architecture returns -3
    len = buildSyntheticHeader("llama", false, &g_header_buf);
    try std.testing.expectEqual(@as(i32, -3), nanite_init_header(@intCast(len)));
    try std.testing.expectEqual(@as(u32, 0), nanite_active_arch());
}

test "PTQ1_0 dequant matches iterative base-3 recurrence" {
    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    for (0..256) |bv| {
        var iter_b: u32 = @intCast(bv);
        for (0..5) |n| {
            const ref_q: u8 = @as(u8, @intCast(bv)) *% pow3[n];
            const ref_xi: u32 = (@as(u32, ref_q) * 3) >> 8;

            const prod: u32 = iter_b * 3;
            const fast_xi: u32 = prod >> 8;
            iter_b = prod & 255;

            try std.testing.expectEqual(ref_xi, fast_xi);
        }
    }
}
