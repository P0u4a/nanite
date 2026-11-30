const std = @import("std");

// ============================================================================
// Nanite zero-allocation Binary Wire Format (NNT1)
// ============================================================================
pub const MAGIC = [4]u8{ 'N', 'N', 'T', 1 };

pub const FLAG_ENABLE_THINKING: u8 = 1 << 0;
pub const FLAG_PRESERVE_THINKING: u8 = 1 << 1;
pub const FLAG_RESET_CACHE: u8 = 1 << 2;
pub const FLAG_COUNT_ONLY: u8 = 1 << 3;
pub const FLAG_EXTENDED_MESSAGES: u8 = 1 << 4;
pub const FLAG_NATIVE_ARGS: u8 = 1 << 5;
pub const FLAG_INFO: u8 = 1 << 6;
/// Bits 7..6 encode reasoning effort when `FLAG_ENABLE_THINKING` is set:
///   0b00 (0x00): medium (backwards-compatible default)
///   0b01 (0x40): FLAG_INFO (standalone info probe only; rejected on normal requests)
///   0b10 (0x80): low
///   0b11 (0xC0): xhigh
pub const FLAG_REASONING_LOW: u8 = 1 << 7;
pub const FLAG_REASONING_XHIGH: u8 = (1 << 7) | (1 << 6);
pub const FLAG_REASONING_MASK: u8 = 0xC0;
pub const KNOWN_FLAGS: u8 = 0xff;
pub const MAX_MESSAGES: usize = 8192;
pub const MAX_TOOLS: usize = 256;
pub const MAX_CALLS: usize = 8192;
pub const MAX_PARAMS: usize = 32768;

pub const ReasoningEffort = enum(u8) {
    none = 0,
    low = 1,
    medium = 2,
    xhigh = 3,
};

/// Returns true if `flags` is valid for a normal (non-INFO) NNT1 request.
/// Bit pattern `0b01` in bits 7..6 (`FLAG_INFO`) is reserved strictly for
/// standalone info probes (`flags == FLAG_INFO`, `payload_bytes == 0`, `n_msgs == 0`).
pub fn validRequestFlags(flags: u8) bool {
    return (flags & FLAG_REASONING_MASK) != FLAG_INFO;
}

/// Decodes the effective reasoning effort from NNT1 request flags.
/// When `FLAG_ENABLE_THINKING` is unset, effort is always `.none`.
pub fn reasoningEffort(flags: u8) ReasoningEffort {
    if ((flags & FLAG_ENABLE_THINKING) == 0) return .none;
    return switch (flags & FLAG_REASONING_MASK) {
        FLAG_REASONING_LOW => .low,
        FLAG_REASONING_XHIGH => .xhigh,
        else => .medium,
    };
}

/// Encodes a `ReasoningEffort` into NNT1 header flag bits (`FLAG_ENABLE_THINKING` + bits 7..6).
pub fn reasoningFlags(effort: ReasoningEffort) u8 {
    return switch (effort) {
        .none => 0,
        .low => FLAG_ENABLE_THINKING | FLAG_REASONING_LOW,
        .medium => FLAG_ENABLE_THINKING,
        .xhigh => FLAG_ENABLE_THINKING | FLAG_REASONING_XHIGH,
    };
}

/// Parses a CLI or OpenAI JSON `reasoning_effort` value.
/// Supports Bonsai native levels (`none`, `low`, `medium`, `xhigh`) and
/// OpenAI-style aliases (`off` -> `none`, `minimal` -> `low`, `med` -> `medium`, `high` -> `xhigh`).
pub fn parseReasoningEffort(s: []const u8) ?ReasoningEffort {
    if (std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off")) return .none;
    if (std.ascii.eqlIgnoreCase(s, "low") or std.ascii.eqlIgnoreCase(s, "minimal")) return .low;
    if (std.ascii.eqlIgnoreCase(s, "medium") or std.ascii.eqlIgnoreCase(s, "med")) return .medium;
    if (std.ascii.eqlIgnoreCase(s, "xhigh") or std.ascii.eqlIgnoreCase(s, "high")) return .xhigh;
    return null;
}

pub const Stop = enum(u32) { eos = 0, length = 1, tool_calls = 2, invalid_tool_call = 3, counted = 4 };

pub const Role = enum(u8) {
    system = 0,
    user = 1,
    assistant = 2,
    tool = 3,
    raw = 4,
};

pub const RequestHeader = extern struct {
    magic: [4]u8,
    payload_bytes: u32,
    max_tokens: u32,
    temp: f32,
    repeat_penalty: f32,
    top_k: u16,
    flags: u8,
    n_msgs: u8,
};

comptime {
    if (@sizeOf(RequestHeader) != 24) @compileError("RequestHeader must be 24 bytes");
}

pub const FrameKind = enum(u8) {
    think_delta = 0x01,
    text_delta = 0x02,
    tool_call_start = 0x03,
    tool_param_start = 0x04,
    tool_param_delta = 0x05,
    tool_param_end = 0x06,
    tool_call_end = 0x07,
    done = 0x08,
    tool_param_quote = 0x09, // Gemma native string delimiter (opt-in)
    info = 0x0a,
    err = 0xFF,
};

pub const DoneStats = extern struct {
    prompt_tokens: u32,
    cached_tokens: u32,
    generated_tokens: u32,
    stop_reason: u32, // see Stop
    prefill_ns: u64,
    decode_ns: u64,
};

comptime {
    if (@sizeOf(DoneStats) != 32) @compileError("DoneStats must be 32 bytes");
}

pub const ToolSpec = struct {
    name: []const u8,
    description: []const u8,
    params_schema_json: []const u8,
};

pub const ToolParamView = struct {
    key: []const u8,
    val: []const u8,
};

pub const ToolCallView = struct {
    fn_name: []const u8,
    param_start: u16,
    n_params: u16,
};

pub const MessageView = struct {
    role: Role,
    content: []const u8,
    thinking: []const u8,
    tc_start: u16,
    n_tool_calls: u16,
    tool_ref: u16 = 0, // 1-based index in request's tool_calls (0 = positional legacy association)
};

pub fn validName(name: []const u8) bool {
    if (name.len == 0 or name.len > 256) return false;
    for (name) |b| if (!(std.ascii.isAlphanumeric(b) or b == '_' or b == '-' or b == '.')) return false;
    return true;
}

pub const TemplateMarks = struct {
    system_end_pos: u32 = 0,
    last_asst_think_pos: u32 = 0,
};

pub const EmitFn = *const fn (ctx: *anyopaque, kind: FrameKind, payload: []const u8) void;

pub const ParsedRequest = struct {
    hdr: RequestHeader,
    tools: []ToolSpec = &.{},
    n_tools: usize = 0,
    msgs: []MessageView = &.{},
    n_msgs: usize = 0,
    tool_calls: []ToolCallView = &.{},
    n_tool_calls: usize = 0,
    tool_params: []ToolParamView = &.{},
    n_tool_params: usize = 0,

    pub fn parseZeroCopy(hdr: RequestHeader, payload: []const u8, out: *ParsedRequest) !void {
        out.hdr = hdr;
        out.n_tools = 0;
        out.n_msgs = 0;
        out.n_tool_calls = 0;
        out.n_tool_params = 0;

        var pos: usize = 0;
        const ext_msgs = try parseTools(payload, &pos, out);
        const extended = hdr.flags & FLAG_EXTENDED_MESSAGES != 0;
        if ((extended and hdr.n_msgs != 0) or (!extended and ext_msgs != 0)) return error.InvalidMessageCount;
        try parseMessages(if (extended) ext_msgs else hdr.n_msgs, payload, &pos, out);
        if (pos != payload.len) return error.TrailingPayload;
    }
};

fn parseTools(payload: []const u8, pos: *usize, out: *ParsedRequest) !u16 {
    if (payload.len < 4) return error.TruncatedPayload;
    const n_tools = readU16(payload, pos);
    const ext_msgs = readU16(payload, pos);
    if (n_tools > out.tools.len) return error.TooManyTools;

    for (0..n_tools) |ti| {
        if (pos.* + 8 > payload.len) return error.TruncatedPayload;
        const n_len = readU16(payload, pos);
        const d_len = readU16(payload, pos);
        const p_len = readU32(payload, pos);
        const name = try readSlice(payload, pos, n_len);
        const desc = try readSlice(payload, pos, d_len);
        const params = try readSlice(payload, pos, p_len);
        if (!validName(name)) return error.InvalidToolName;
        out.tools[ti] = .{ .name = name, .description = desc, .params_schema_json = params };
    }
    out.n_tools = n_tools;
    return ext_msgs;
}

fn parseMessages(n_msgs: u16, payload: []const u8, pos: *usize, out: *ParsedRequest) !void {
    if (n_msgs > out.msgs.len) return error.TooManyMessages;
    var last_asst: ?MessageView = null;
    var seen_refs: [256]bool = @splat(false);
    for (0..n_msgs) |mi| {
        if (pos.* + 12 > payload.len) return error.TruncatedPayload;
        const role_raw = payload[pos.*];
        const n_tc = payload[pos.* + 1];
        pos.* += 2;
        const tool_ref = readU16(payload, pos);
        const c_len = readU32(payload, pos);
        const t_len = readU32(payload, pos);
        const content = try readSlice(payload, pos, c_len);
        const thinking = try readSlice(payload, pos, t_len);

        const role: Role = switch (role_raw) {
            0 => .system,
            1 => .user,
            2 => .assistant,
            3 => .tool,
            4 => .raw,
            else => return error.InvalidRole,
        };
        if (n_tc != 0 and role != .assistant) return error.UnexpectedToolCalls;
        if (role == .tool and out.hdr.flags & FLAG_EXTENDED_MESSAGES != 0 and tool_ref == 0) return error.MissingToolReference;
        if (tool_ref != 0) {
            if (role != .tool or out.hdr.flags & FLAG_EXTENDED_MESSAGES == 0) return error.InvalidToolReference;
            const asst = last_asst orelse return error.InvalidToolReference;
            const idx = tool_ref - 1;
            if (idx < asst.tc_start or idx >= asst.tc_start + asst.n_tool_calls) return error.InvalidToolReference;
            const local = idx - asst.tc_start;
            if (seen_refs[local]) return error.DuplicateToolResult;
            seen_refs[local] = true;
        }
        const tc_base: u16 = @intCast(out.n_tool_calls);
        try parseToolCalls(n_tc, payload, pos, out);
        out.msgs[mi] = .{
            .role = role,
            .content = content,
            .thinking = thinking,
            .tc_start = tc_base,
            .n_tool_calls = n_tc,
            .tool_ref = tool_ref,
        };
        if (role != .tool) {
            last_asst = if (role == .assistant) out.msgs[mi] else null;
            if (role == .assistant) seen_refs = @splat(false);
        }
    }
    out.n_msgs = n_msgs;
}

fn parseToolCalls(n_tc: u8, payload: []const u8, pos: *usize, out: *ParsedRequest) !void {
    if (out.n_tool_calls + n_tc > out.tool_calls.len) return error.TooManyToolCalls;
    for (0..n_tc) |_| {
        if (pos.* + 4 > payload.len) return error.TruncatedPayload;
        const fn_len = readU16(payload, pos);
        const np = readU16(payload, pos);
        const fn_name = try readSlice(payload, pos, fn_len);
        if (!validName(fn_name)) return error.InvalidToolName;
        const p_base: u16 = @intCast(out.n_tool_params);
        if (out.n_tool_params + np > out.tool_params.len) return error.TooManyToolParams;
        for (0..np) |_| {
            if (pos.* + 6 > payload.len) return error.TruncatedPayload;
            const kl = readU16(payload, pos);
            const vl = readU32(payload, pos);
            const k = try readSlice(payload, pos, kl);
            const v = try readSlice(payload, pos, vl);
            if (!validName(k)) return error.InvalidParameterName;
            out.tool_params[out.n_tool_params] = .{ .key = k, .val = v };
            out.n_tool_params += 1;
        }
        out.tool_calls[out.n_tool_calls] = .{
            .fn_name = fn_name,
            .param_start = p_base,
            .n_params = np,
        };
        out.n_tool_calls += 1;
    }
}

inline fn readU16(buf: []const u8, pos: *usize) u16 {
    const v = std.mem.readInt(u16, buf[pos.*..][0..2], .little);
    pos.* += 2;
    return v;
}

inline fn readU32(buf: []const u8, pos: *usize) u32 {
    const v = std.mem.readInt(u32, buf[pos.*..][0..4], .little);
    pos.* += 4;
    return v;
}

inline fn readSlice(buf: []const u8, pos: *usize, len: usize) ![]const u8 {
    if (len > buf.len - pos.*) return error.TruncatedPayload;
    const s = buf[pos.* .. pos.* + len];
    if (!std.unicode.utf8ValidateSlice(s)) return error.InvalidUtf8;
    pos.* += len;
    return s;
}

/// Streaming UTF-8 boundary buffer ensuring split multi-byte UTF-8 sequences stay intact.
pub const Utf8StreamBuffer = struct {
    carry: [4]u8 = @splat(0),
    carry_len: u8 = 0,
    invalid: bool = false,

    pub fn reset(self: *Utf8StreamBuffer) void {
        self.carry_len = 0;
        self.invalid = false;
    }

    pub fn push(self: *Utf8StreamBuffer, raw: []const u8, out: *[260]u8) []const u8 {
        var total: usize = 0;
        if (self.carry_len > 0) {
            @memcpy(out[0..self.carry_len], self.carry[0..self.carry_len]);
            total = self.carry_len;
            self.carry_len = 0;
        }
        const copy_n = @min(raw.len, out.len - total);
        @memcpy(out[total .. total + copy_n], raw[0..copy_n]);
        total += copy_n;

        var i: usize = 0;
        while (i < total) {
            const width = std.unicode.utf8ByteSequenceLength(out[i]) catch {
                self.invalid = true;
                out[i] = '?';
                i += 1;
                continue;
            };
            if (width == 1) {
                i += 1;
            } else if (width > total - i) {
                @memcpy(self.carry[0 .. total - i], out[i..total]);
                self.carry_len = @intCast(total - i);
                break;
            } else if (std.unicode.utf8ValidateSlice(out[i..][0..width])) {
                i += width;
            } else {
                self.invalid = true;
                out[i] = '?';
                i += 1;
            }
        }
        return out[0..i];
    }
};

test "UTF-8 stream retains all four emoji bytes across separate chunks" {
    var decoder: Utf8StreamBuffer = .{};
    var out: [260]u8 = undefined;
    const emoji = "🙂";
    for (0..3) |i| try std.testing.expectEqualSlices(u8, "", decoder.push(emoji[i..][0..1], &out));
    try std.testing.expectEqualSlices(u8, emoji, decoder.push(emoji[3..], &out));
    try std.testing.expectEqualSlices(u8, "?x", decoder.push(&.{ 0xA0, 'x' }, &out));
    try std.testing.expect(decoder.invalid);
}

test "extended requests accept more than 255 messages and borrow their content" {
    const count = 300;
    const text_len = 64;
    var payload: [4 + count * (12 + text_len)]u8 = @splat(0);
    std.mem.writeInt(u16, payload[2..4], count, .little);
    for (0..count) |i| {
        const record = payload[4 + i * (12 + text_len) ..][0 .. 12 + text_len];
        record[0] = @backingInt(Role.user);
        std.mem.writeInt(u32, record[4..8], text_len, .little);
        @memset(record[12..], 'x');
    }
    const hdr: RequestHeader = .{ .magic = MAGIC, .payload_bytes = payload.len, .max_tokens = 0, .temp = 0, .repeat_penalty = 0, .top_k = 0, .flags = FLAG_EXTENDED_MESSAGES, .n_msgs = 0 };
    var msgs: [count]MessageView = undefined;
    var out = ParsedRequest{ .hdr = hdr, .msgs = &msgs };
    try ParsedRequest.parseZeroCopy(hdr, &payload, &out);
    try std.testing.expectEqual(@as(usize, count), out.n_msgs);
    try std.testing.expectEqual(@as(usize, text_len), out.msgs[count - 1].content.len);
    try std.testing.expect(out.msgs[count - 1].content.ptr == payload[payload.len - text_len ..].ptr);
}

test "extended tool result references associate out of order and reject duplicates" {
    const hdr: RequestHeader = .{ .magic = MAGIC, .payload_bytes = 0, .max_tokens = 0, .temp = 0, .repeat_penalty = 0, .top_k = 0, .flags = FLAG_EXTENDED_MESSAGES, .n_msgs = 0 };
    var payload = [_]u8{
        0,   0,   3, 0,
        2,   2,   0, 0,
        0,   0,   0, 0,
        0,   0,   0, 0,
        1,   0,   0, 0,
        'a', 1,   0, 0,
        0,   'b', 3, 0,
        2,   0,   0, 0,
        0,   0,   0, 0,
        0,   0,   3, 0,
        1,   0,   0, 0,
        0,   0,   0, 0,
        0,   0,
    };
    var msgs: [3]MessageView = undefined;
    var calls: [2]ToolCallView = undefined;
    var out = ParsedRequest{ .hdr = hdr, .msgs = &msgs, .tool_calls = &calls };
    try ParsedRequest.parseZeroCopy(hdr, &payload, &out);
    try std.testing.expectEqualStrings("b", out.tool_calls[out.msgs[1].tool_ref - 1].fn_name);
    try std.testing.expectEqualStrings("a", out.tool_calls[out.msgs[2].tool_ref - 1].fn_name);
    payload[payload.len - 10] = 2;
    try std.testing.expectError(error.DuplicateToolResult, ParsedRequest.parseZeroCopy(hdr, &payload, &out));
    try std.testing.expectError(error.TruncatedPayload, ParsedRequest.parseZeroCopy(hdr, payload[0 .. payload.len - 1], &out));
}

test "reasoning effort flags round-trip without colliding with FLAG_INFO" {
    const efforts = [_]ReasoningEffort{ .none, .low, .medium, .xhigh };
    for (efforts) |e| {
        const f = reasoningFlags(e);
        try std.testing.expect(validRequestFlags(f));
        try std.testing.expect(validRequestFlags(f | FLAG_EXTENDED_MESSAGES | FLAG_NATIVE_ARGS | FLAG_PRESERVE_THINKING));
        try std.testing.expectEqual(e, reasoningEffort(f));
        try std.testing.expectEqual(e, reasoningEffort(f | FLAG_EXTENDED_MESSAGES | FLAG_COUNT_ONLY));
    }

    // Standalone FLAG_INFO (bits 7..6 == 0b01) is rejected on normal requests.
    try std.testing.expect(!validRequestFlags(FLAG_INFO));
    try std.testing.expect(!validRequestFlags(FLAG_INFO | FLAG_ENABLE_THINKING));
    try std.testing.expect(!validRequestFlags(FLAG_INFO | FLAG_EXTENDED_MESSAGES));

    // Disabling FLAG_ENABLE_THINKING forces .none regardless of bits 7..6.
    try std.testing.expectEqual(ReasoningEffort.none, reasoningEffort(FLAG_REASONING_LOW));
    try std.testing.expectEqual(ReasoningEffort.none, reasoningEffort(FLAG_REASONING_XHIGH));

    // String parsing (native Bonsai levels + OpenAI aliases).
    try std.testing.expectEqual(ReasoningEffort.none, parseReasoningEffort("none").?);
    try std.testing.expectEqual(ReasoningEffort.none, parseReasoningEffort("OFF").?);
    try std.testing.expectEqual(ReasoningEffort.low, parseReasoningEffort("low").?);
    try std.testing.expectEqual(ReasoningEffort.low, parseReasoningEffort("minimal").?);
    try std.testing.expectEqual(ReasoningEffort.medium, parseReasoningEffort("medium").?);
    try std.testing.expectEqual(ReasoningEffort.medium, parseReasoningEffort("Med").?);
    try std.testing.expectEqual(ReasoningEffort.xhigh, parseReasoningEffort("xhigh").?);
    try std.testing.expectEqual(ReasoningEffort.xhigh, parseReasoningEffort("HIGH").?);
    try std.testing.expect(parseReasoningEffort("ultra") == null);
}
