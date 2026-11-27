const std = @import("std");

// ============================================================================
// Nanite zero-allocation Binary Wire Format (NNT1)
// ============================================================================
pub const MAGIC = [4]u8{ 'N', 'N', 'T', 1 };

pub const FLAG_ENABLE_THINKING: u8 = 1 << 0;
pub const FLAG_PRESERVE_THINKING: u8 = 1 << 1;
pub const FLAG_RESET_CACHE: u8 = 1 << 2;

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
    err = 0xFF,
};

pub const DoneStats = extern struct {
    prompt_tokens: u32,
    cached_tokens: u32,
    generated_tokens: u32,
    stop_reason: u32, // 0=eos, 1=max_tokens, 2=tool_call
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
};

pub const TemplateMarks = struct {
    system_end_pos: u32 = 0,
    last_asst_think_pos: u32 = 0,
};

pub const EmitFn = *const fn (ctx: *anyopaque, kind: FrameKind, payload: []const u8) void;

pub const ParsedRequest = struct {
    hdr: RequestHeader,
    tools: [16]ToolSpec = undefined,
    n_tools: usize = 0,
    msgs: [32]MessageView = undefined,
    n_msgs: usize = 0,
    tool_calls: [32]ToolCallView = undefined,
    n_tool_calls: usize = 0,
    tool_params: [64]ToolParamView = undefined,
    n_tool_params: usize = 0,

    pub fn parseZeroCopy(hdr: RequestHeader, payload: []const u8, out: *ParsedRequest) !void {
        out.hdr = hdr;
        out.n_tools = 0;
        out.n_msgs = 0;
        out.n_tool_calls = 0;
        out.n_tool_params = 0;

        var pos: usize = 0;
        try parseTools(payload, &pos, out);
        try parseMessages(hdr.n_msgs, payload, &pos, out);
    }
};

fn parseTools(payload: []const u8, pos: *usize, out: *ParsedRequest) !void {
    if (pos.* + 4 > payload.len) return error.TruncatedPayload;
    const n_tools = readU16(payload, pos);
    _ = readU16(payload, pos);
    if (n_tools > out.tools.len) return error.TooManyTools;

    for (0..n_tools) |ti| {
        if (pos.* + 8 > payload.len) return error.TruncatedPayload;
        const n_len = readU16(payload, pos);
        const d_len = readU16(payload, pos);
        const p_len = readU32(payload, pos);
        const name = try readSlice(payload, pos, n_len);
        const desc = try readSlice(payload, pos, d_len);
        const params = try readSlice(payload, pos, p_len);
        out.tools[ti] = .{ .name = name, .description = desc, .params_schema_json = params };
    }
    out.n_tools = n_tools;
}

fn parseMessages(n_msgs: u8, payload: []const u8, pos: *usize, out: *ParsedRequest) !void {
    if (n_msgs > out.msgs.len) return error.TooManyMessages;
    for (0..n_msgs) |mi| {
        if (pos.* + 12 > payload.len) return error.TruncatedPayload;
        const role_raw = payload[pos.*];
        const n_tc = payload[pos.* + 1];
        pos.* += 4;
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
        const tc_base: u16 = @intCast(out.n_tool_calls);
        try parseToolCalls(n_tc, payload, pos, out);
        out.msgs[mi] = .{
            .role = role,
            .content = content,
            .thinking = thinking,
            .tc_start = tc_base,
            .n_tool_calls = n_tc,
        };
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
        const p_base: u16 = @intCast(out.n_tool_params);
        if (out.n_tool_params + np > out.tool_params.len) return error.TooManyToolParams;
        for (0..np) |_| {
            if (pos.* + 6 > payload.len) return error.TruncatedPayload;
            const kl = readU16(payload, pos);
            const vl = readU32(payload, pos);
            const k = try readSlice(payload, pos, kl);
            const v = try readSlice(payload, pos, vl);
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
    if (pos.* + len > buf.len) return error.TruncatedPayload;
    const s = buf[pos.* .. pos.* + len];
    pos.* += len;
    return s;
}

/// Streaming UTF-8 boundary buffer ensuring split multi-byte UTF-8 sequences stay intact.
pub const Utf8StreamBuffer = struct {
    carry: [4]u8 = @splat(0),
    carry_len: u8 = 0,

    pub fn reset(self: *Utf8StreamBuffer) void {
        self.carry_len = 0;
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

        const valid_end = findCompleteUtf8End(out[0..total]);
        const rem = total - valid_end;
        if (rem > 0 and rem <= 4) {
            @memcpy(self.carry[0..rem], out[valid_end..total]);
            self.carry_len = @intCast(rem);
        }
        return out[0..valid_end];
    }
};

fn findCompleteUtf8End(buf: []const u8) usize {
    if (buf.len == 0) return 0;
    var back: usize = 1;
    while (back <= 3 and back <= buf.len) : (back += 1) {
        const idx = buf.len - back;
        const b = buf[idx];
        if (b < 0x80) return buf.len;
        if ((b & 0xC0) != 0x80) {
            const need: usize = if ((b & 0xE0) == 0xC0)
                2
            else if ((b & 0xF0) == 0xE0)
                3
            else if ((b & 0xF8) == 0xF0)
                4
            else
                1;
            return if (back < need) idx else buf.len;
        }
    }
    return buf.len;
}
