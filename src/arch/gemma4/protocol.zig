const std = @import("std");
const wire = @import("wire");
const gguf = @import("gguf.zig");
const tok_mod = @import("tokenizer.zig");
const Tokenizer = tok_mod.Tokenizer;

const assert = gguf.assert;

pub const MAGIC = wire.MAGIC;
pub const FLAG_ENABLE_THINKING = wire.FLAG_ENABLE_THINKING;
pub const FLAG_PRESERVE_THINKING = wire.FLAG_PRESERVE_THINKING;
pub const FLAG_RESET_CACHE = wire.FLAG_RESET_CACHE;
pub const Role = wire.Role;
pub const RequestHeader = wire.RequestHeader;
pub const FrameKind = wire.FrameKind;
pub const DoneStats = wire.DoneStats;
pub const ToolSpec = wire.ToolSpec;
pub const ToolParamView = wire.ToolParamView;
pub const ToolCallView = wire.ToolCallView;
pub const MessageView = wire.MessageView;
pub const ParsedRequest = wire.ParsedRequest;
pub const TemplateMarks = wire.TemplateMarks;
pub const EmitFn = wire.EmitFn;

// ============================================================================
// Gemma 4 Canonical Chat Template Renderer -> Direct Token Stream + Checkpoints
// ============================================================================
pub fn renderChatTokens(
    tok: *const Tokenizer,
    req: *const ParsedRequest,
    out: []u32,
    marks: *TemplateMarks,
) !usize {
    assert(out.len > 0);
    assert(req.n_msgs <= req.msgs.len);
    assert(req.n_tools <= req.tools.len);

    var len: usize = 0;
    marks.* = .{};

    if (req.n_msgs == 1 and req.msgs[0].role == .raw) {
        try pushTok(out, &len, tok_mod.TOK_BOS);
        try tok.encode(req.msgs[0].content, true, out, &len);
        return len;
    }

    const enable_thinking = (req.hdr.flags & FLAG_ENABLE_THINKING) != 0;
    const preserve_thinking = (req.hdr.flags & FLAG_PRESERVE_THINKING) != 0;
    try pushTok(out, &len, tok_mod.TOK_BOS);

    const msg_start = try renderSystemTurn(tok, req, enable_thinking, out, &len, marks);

    var last_user_idx: isize = -1;
    for (msg_start..req.n_msgs) |mi| {
        if (req.msgs[mi].role == .user) last_user_idx = @intCast(mi);
    }

    var prev_was_tool_resp = false;
    var mi: usize = msg_start;
    while (mi < req.n_msgs) : (mi += 1) {
        prev_was_tool_resp = try renderMessageTurn(
            tok,
            req,
            &mi,
            last_user_idx,
            preserve_thinking,
            out,
            &len,
        );
    }

    if (!prev_was_tool_resp) {
        try pushTok(out, &len, tok_mod.TOK_TURN_OPEN);
        try tok.encode("model\n", false, out, &len);
    } else if (enable_thinking) {
        try pushTok(out, &len, tok_mod.TOK_CHANNEL_OPEN);
        try tok.encode("thought\n", false, out, &len);
        marks.last_asst_think_pos = @intCast(len);
    }
    assert(len <= out.len);
    return len;
}

fn renderSystemTurn(
    tok: *const Tokenizer,
    req: *const ParsedRequest,
    enable_thinking: bool,
    out: []u32,
    len: *usize,
    marks: *TemplateMarks,
) !usize {
    const has_sys = (req.n_msgs > 0 and req.msgs[0].role == .system);
    const sys_text = if (has_sys) std.mem.trim(u8, req.msgs[0].content, " \t\r\n") else "";
    const msg_start: usize = if (has_sys) 1 else 0;

    if (!enable_thinking and req.n_tools == 0 and !has_sys) return msg_start;

    try pushTok(out, len, tok_mod.TOK_TURN_OPEN);
    try tok.encode("system\n", false, out, len);
    if (enable_thinking) {
        try pushTok(out, len, tok_mod.TOK_THINK);
        try pushTok(out, len, tok_mod.TOK_NL);
    }
    if (sys_text.len > 0) try tok.encode(sys_text, false, out, len);

    for (0..req.n_tools) |ti| {
        const t = req.tools[ti];
        try pushTok(out, len, tok_mod.TOK_TOOL_OPEN);
        try tok.encode("declaration:", false, out, len);
        try tok.encode(t.name, false, out, len);
        try tok.encode("{description:", false, out, len);
        try pushTok(out, len, tok_mod.TOK_QUOTE);
        try tok.encode(t.description, false, out, len);
        try pushTok(out, len, tok_mod.TOK_QUOTE);
        if (t.params_schema_json.len > 0) {
            try tok.encode(",parameters:", false, out, len);
            try tok.encode(t.params_schema_json, false, out, len);
        }
        try tok.encode("}", false, out, len);
        try pushTok(out, len, tok_mod.TOK_TOOL_CLOSE);
    }
    try pushTok(out, len, tok_mod.TOK_TURN_END);
    try pushTok(out, len, tok_mod.TOK_NL);
    marks.system_end_pos = @intCast(len.*);
    return msg_start;
}

fn renderMessageTurn(
    tok: *const Tokenizer,
    req: *const ParsedRequest,
    mi: *usize,
    last_user_idx: isize,
    preserve_thinking: bool,
    out: []u32,
    len: *usize,
) !bool {
    const m = req.msgs[mi.*];
    switch (m.role) {
        .user => {
            try pushTok(out, len, tok_mod.TOK_TURN_OPEN);
            try tok.encode("user\n", false, out, len);
            try tok.encode(std.mem.trim(u8, m.content, " \t\r\n"), false, out, len);
            try pushTok(out, len, tok_mod.TOK_TURN_END);
            try pushTok(out, len, tok_mod.TOK_NL);
            return false;
        },
        .system => {
            try pushTok(out, len, tok_mod.TOK_TURN_OPEN);
            try tok.encode("system\n", false, out, len);
            try tok.encode(std.mem.trim(u8, m.content, " \t\r\n"), false, out, len);
            try pushTok(out, len, tok_mod.TOK_TURN_END);
            try pushTok(out, len, tok_mod.TOK_NL);
            return false;
        },
        .assistant => return renderAssistantTurn(
            tok,
            req,
            mi,
            last_user_idx,
            preserve_thinking,
            out,
            len,
        ),
        .tool => {
            try pushTok(out, len, tok_mod.TOK_TOOL_RESP_OPEN);
            try tok.encode("response:tool{value:", false, out, len);
            try pushTok(out, len, tok_mod.TOK_QUOTE);
            try tok.encode(m.content, false, out, len);
            try pushTok(out, len, tok_mod.TOK_QUOTE);
            try tok.encode("}", false, out, len);
            try pushTok(out, len, tok_mod.TOK_TOOL_RESP_CLOSE);
            return true;
        },
        .raw => {
            try tok.encode(m.content, true, out, len);
            return false;
        },
    }
}

fn renderAssistantTurn(
    tok: *const Tokenizer,
    req: *const ParsedRequest,
    mi: *usize,
    last_user_idx: isize,
    preserve_thinking: bool,
    out: []u32,
    len: *usize,
) !bool {
    const m = req.msgs[mi.*];
    try pushTok(out, len, tok_mod.TOK_TURN_OPEN);
    try tok.encode("model\n", false, out, len);

    const keep_think =
        (@as(isize, @intCast(mi.*)) > last_user_idx) or (preserve_thinking and m.n_tool_calls > 0);
    if (keep_think and m.thinking.len > 0) {
        try pushTok(out, len, tok_mod.TOK_CHANNEL_OPEN);
        try tok.encode("thought\n", false, out, len);
        try tok.encode(m.thinking, false, out, len);
        try pushTok(out, len, tok_mod.TOK_NL);
        try pushTok(out, len, tok_mod.TOK_CHANNEL_CLOSE);
    }

    for (0..m.n_tool_calls) |tci| {
        const tc = req.tool_calls[m.tc_start + tci];
        try pushTok(out, len, tok_mod.TOK_TOOL_CALL_OPEN);
        try tok.encode("call:", false, out, len);
        try tok.encode(tc.fn_name, false, out, len);
        try tok.encode("{", false, out, len);
        for (0..tc.n_params) |pi| {
            if (pi > 0) try tok.encode(",", false, out, len);
            const kv = req.tool_params[tc.param_start + pi];
            try tok.encode(kv.key, false, out, len);
            try tok.encode(":", false, out, len);
            if (req.hdr.flags & wire.FLAG_NATIVE_ARGS != 0) {
                try encodeNativeArgument(tok, kv.val, out, len);
            } else {
                try pushTok(out, len, tok_mod.TOK_QUOTE);
                try tok.encode(kv.val, false, out, len);
                try pushTok(out, len, tok_mod.TOK_QUOTE);
            }
        }
        try tok.encode("}", false, out, len);
        try pushTok(out, len, tok_mod.TOK_TOOL_CALL_CLOSE);
    }

    const saw_tool_resp = try renderTrailingToolResps(tok, req, mi, m, out, len);
    const trimmed = std.mem.trim(u8, m.content, " \t\r\n");
    if (trimmed.len > 0) try tok.encode(trimmed, false, out, len);

    if (saw_tool_resp and trimmed.len == 0 and mi.* + 1 == req.n_msgs) {
        return true;
    }
    try pushTok(out, len, tok_mod.TOK_TURN_END);
    try pushTok(out, len, tok_mod.TOK_NL);
    return false;
}

fn renderTrailingToolResps(
    tok: *const Tokenizer,
    req: *const ParsedRequest,
    mi: *usize,
    m: MessageView,
    out: []u32,
    len: *usize,
) !bool {
    var saw_tool_resp = false;
    var tr_i: usize = mi.* + 1;
    while (tr_i < req.n_msgs and req.msgs[tr_i].role == .tool) : (tr_i += 1) {
        const tr = req.msgs[tr_i];
        const fn_name: []const u8 = if (tr.tool_ref != 0)
            req.tool_calls[tr.tool_ref - 1].fn_name
        else if (m.n_tool_calls > 0)
            req.tool_calls[m.tc_start + @min(tr_i - (mi.* + 1), m.n_tool_calls - 1)].fn_name
        else
            "tool";
        try pushTok(out, len, tok_mod.TOK_TOOL_RESP_OPEN);
        try tok.encode("response:", false, out, len);
        try tok.encode(fn_name, false, out, len);
        try tok.encode("{value:", false, out, len);
        try pushTok(out, len, tok_mod.TOK_QUOTE);
        try tok.encode(tr.content, false, out, len);
        try pushTok(out, len, tok_mod.TOK_QUOTE);
        try tok.encode("}", false, out, len);
        try pushTok(out, len, tok_mod.TOK_TOOL_RESP_CLOSE);
        saw_tool_resp = true;
    }
    if (saw_tool_resp) mi.* = tr_i - 1;
    return saw_tool_resp;
}

fn encodeNativeArgument(tok: *const Tokenizer, val: []const u8, out: []u32, len: *usize) !void {
    var parts = std.mem.splitSequence(u8, val, "<|\"|>");
    try tok.encode(parts.first(), false, out, len);
    while (parts.next()) |part| {
        try pushTok(out, len, tok_mod.TOK_QUOTE);
        try tok.encode(part, false, out, len);
    }
}

inline fn pushTok(out: []u32, len: *usize, t: u32) !void {
    if (len.* >= out.len) return error.PromptTooLong;
    out[len.*] = t;
    len.* += 1;
}

// ============================================================================
// Gemma 4 Streaming Zero-Allocation Channel & Tool-Call Parser
// ============================================================================
pub const StreamParser = struct {
    const State = enum(u8) {
        text,
        channel_header,
        think,
        tool_call_prefix,
        tool_fn_name,
        tool_param_key,
        tool_param_val,
        tool_call_closed,
    };

    state: State,
    utf8_buf: tok_mod.Utf8StreamBuffer = .{},
    name_buf: [256]u8 = undefined,
    name_len: usize = 0,
    in_quote: bool = false,
    has_value: bool = false,
    after_comma: bool = false,
    nesting: [64]u8 = undefined,
    depth: usize = 0,
    prefix_len: usize = 0,
    active: bool = false,
    malformed: bool = false,
    completed: bool = false,
    native_args: bool = false,

    pub fn finish(self: *const StreamParser, reason: wire.Stop) wire.Stop {
        if (self.malformed or self.active) return .invalid_tool_call;
        return if (self.completed) .tool_calls else reason;
    }

    pub fn init(start_in_think: bool) StreamParser {
        return .{ .state = if (start_in_think) .think else .text };
    }

    /// Feed a generated token ID. Returns `true` if generation should stop.
    pub fn feedToken(
        self: *StreamParser,
        tok: *const Tokenizer,
        tid: u32,
        ctx: *anyopaque,
        emit: EmitFn,
    ) bool {
        if (tid == tok_mod.TOK_TURN_END or tid == tok_mod.TOK_EOS or tid == tok_mod.TOK_TOOL_RESP_OPEN) {
            if (tid == tok_mod.TOK_TOOL_RESP_OPEN and !self.completed) self.malformed = true;
            self.utf8_buf.reset();
            return true;
        }
        if (self.handleSpecialToken(tid, ctx, emit)) return false;
        if (tid < tok_mod.TOK_NL) return false;

        var raw_dec: [256]u8 = undefined;
        var utf8_out: [260]u8 = undefined;
        const raw_bytes = tok.decodeTokenBytes(tid, &raw_dec);
        const bytes = self.utf8_buf.push(raw_bytes, &utf8_out);
        if (self.active and self.utf8_buf.invalid) self.malformed = true;
        if (bytes.len == 0) return false;

        self.feedBytes(bytes, ctx, emit);
        return false;
    }

    fn handleSpecialToken(
        self: *StreamParser,
        tid: u32,
        ctx: *anyopaque,
        emit: EmitFn,
    ) bool {
        switch (tid) {
            tok_mod.TOK_CHANNEL_OPEN => {
                if (self.active) self.malformed = true;
                self.utf8_buf.reset();
                self.name_len = 0;
                self.state = .channel_header;
            },
            tok_mod.TOK_CHANNEL_CLOSE => {
                if (self.active) self.malformed = true;
                self.utf8_buf.reset();
                self.state = .text;
            },
            tok_mod.TOK_TOOL_CALL_OPEN => {
                self.utf8_buf.reset();
                if (self.active) self.malformed = true;
                self.active = true;
                self.name_len = 0;
                self.depth = 0;
                self.prefix_len = 0;
                self.in_quote = false;
                self.after_comma = false;
                self.state = .tool_call_prefix;
            },
            tok_mod.TOK_TOOL_CALL_CLOSE => {
                if (!self.active or self.state != .tool_call_closed or self.utf8_buf.carry_len != 0) self.malformed = true;
                self.utf8_buf.reset();
                if (!self.malformed) {
                    emit(ctx, .tool_call_end, "");
                    self.completed = true;
                }
                self.active = false;
                self.state = .text;
            },
            tok_mod.TOK_QUOTE => {
                if (self.state == .tool_param_val and self.utf8_buf.carry_len == 0) {
                    self.in_quote = !self.in_quote;
                    self.has_value = true;
                    if (self.native_args and !self.malformed) emit(ctx, .tool_param_quote, "");
                } else if (self.active) self.malformed = true;
            },
            else => return false,
        }
        return true;
    }

    fn appendName(self: *StreamParser, part: []const u8) void {
        const cn = @min(part.len, self.name_buf.len - self.name_len);
        if (cn != part.len) self.malformed = true;
        @memcpy(self.name_buf[self.name_len .. self.name_len + cn], part[0..cn]);
        self.name_len += cn;
    }

    fn feedBytes(self: *StreamParser, bytes: []const u8, ctx: *anyopaque, emit: EmitFn) void {
        var i: usize = 0;
        while (i < bytes.len) {
            if (self.malformed) return;
            switch (self.state) {
                .text => {
                    emit(ctx, .text_delta, bytes[i..]);
                    return;
                },
                .think => {
                    emit(ctx, .think_delta, bytes[i..]);
                    return;
                },
                .channel_header => {
                    const nl = std.mem.indexOfScalarPos(u8, bytes, i, '\n') orelse return;
                    self.state = .think;
                    i = nl + 1;
                },
                .tool_call_prefix => {
                    const prefix = "call:";
                    if (bytes[i] != prefix[self.prefix_len]) {
                        self.malformed = true;
                        return;
                    }
                    self.prefix_len += 1;
                    i += 1;
                    if (self.prefix_len == prefix.len) self.state = .tool_fn_name;
                },
                .tool_fn_name => {
                    if (std.mem.indexOfScalarPos(u8, bytes, i, '{')) |lb| {
                        self.appendName(bytes[i..lb]);
                        if (self.malformed or !wire.validName(self.name_buf[0..self.name_len])) {
                            self.malformed = true;
                            return;
                        }
                        emit(ctx, .tool_call_start, self.name_buf[0..self.name_len]);
                        self.name_len = 0;
                        self.state = .tool_param_key;
                        i = lb + 1;
                    } else {
                        self.appendName(bytes[i..]);
                        return;
                    }
                },
                .tool_param_key => {
                    if (!self.feedParamKey(bytes, &i, ctx, emit)) return;
                },
                .tool_param_val => {
                    if (!self.feedParamVal(bytes, &i, ctx, emit)) return;
                },
                .tool_call_closed => {
                    if (!std.ascii.isWhitespace(bytes[i])) self.malformed = true;
                    i += 1;
                },
            }
        }
    }

    fn feedParamKey(
        self: *StreamParser,
        bytes: []const u8,
        i: *usize,
        ctx: *anyopaque,
        emit: EmitFn,
    ) bool {
        const b = bytes[i.*];
        i.* += 1;
        if (std.ascii.isWhitespace(b) and self.name_len == 0) return true;
        if (b == '}' and self.name_len == 0 and !self.after_comma) {
            self.state = .tool_call_closed;
            return true;
        }
        if (b == ':') {
            const key = std.mem.trim(u8, self.name_buf[0..self.name_len], " \r\n\t");
            if (!wire.validName(key)) {
                self.malformed = true;
                return false;
            }
            emit(ctx, .tool_param_start, key);
            self.name_len = 0;
            self.has_value = false;
            self.state = .tool_param_val;
            return true;
        }
        if (b == ',' or b == '}') self.malformed = true else self.appendName(&.{b});
        return !self.malformed;
    }

    fn feedParamVal(
        self: *StreamParser,
        bytes: []const u8,
        i: *usize,
        ctx: *anyopaque,
        emit: EmitFn,
    ) bool {
        if (self.in_quote) {
            emit(ctx, .tool_param_delta, bytes[i.*..]);
            return false;
        }
        var j = i.*;
        while (j < bytes.len) : (j += 1) {
            const b = bytes[j];
            if (self.depth == 0 and (b == ',' or b == '}')) break;
            switch (b) {
                '[', '{' => {
                    if (self.depth == self.nesting.len) {
                        self.malformed = true;
                        return false;
                    }
                    self.nesting[self.depth] = if (b == '[') ']' else '}';
                    self.depth += 1;
                },
                ']', '}' => {
                    if (self.depth == 0 or self.nesting[self.depth - 1] != b) {
                        self.malformed = true;
                        return false;
                    }
                    self.depth -= 1;
                },
                else => {},
            }
            if (!std.ascii.isWhitespace(b)) self.has_value = true;
        }
        if (j > i.*) emit(ctx, .tool_param_delta, bytes[i.*..j]);
        if (j == bytes.len) return false;
        if (!self.has_value) {
            self.malformed = true;
            return false;
        }
        emit(ctx, .tool_param_end, "");
        self.after_comma = bytes[j] == ',';
        self.state = if (self.after_comma) .tool_param_key else .tool_call_closed;
        i.* = j + 1;
        return true;
    }
};

test "nested Gemma values stream losslessly; a complete call needs no EOS" {
    const Sink = struct {
        buf: [64]u8 = undefined,
        len: usize = 0,
        ended: bool = false,
        fn emit(ctx: *anyopaque, kind: FrameKind, data: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (kind == .tool_call_end) self.ended = true;
            if (kind != .tool_param_delta and kind != .tool_param_quote) return;
            const s = if (kind == .tool_param_quote) "<|\"|>" else data;
            @memcpy(self.buf[self.len..][0..s.len], s);
            self.len += s.len;
        }
    };
    var sink: Sink = .{};
    var parser = StreamParser.init(false);
    parser.native_args = true;
    _ = parser.handleSpecialToken(tok_mod.TOK_TOOL_CALL_OPEN, &sink, Sink.emit);
    parser.feedBytes("ca", &sink, Sink.emit);
    parser.feedBytes("ll:save{data:[17,{name:", &sink, Sink.emit);
    _ = parser.handleSpecialToken(tok_mod.TOK_QUOTE, &sink, Sink.emit);
    parser.feedBytes("a,}]", &sink, Sink.emit);
    _ = parser.handleSpecialToken(tok_mod.TOK_QUOTE, &sink, Sink.emit);
    parser.feedBytes("},true]}", &sink, Sink.emit);
    try std.testing.expectEqual(wire.Stop.invalid_tool_call, parser.finish(.length));
    _ = parser.handleSpecialToken(tok_mod.TOK_TOOL_CALL_CLOSE, &sink, Sink.emit);
    try std.testing.expectEqual(wire.Stop.tool_calls, parser.finish(.length));
    try std.testing.expect(sink.ended);
    try std.testing.expectEqualStrings("[17,{name:<|\"|>a,}]<|\"|>},true]", sink.buf[0..sink.len]);

    parser = StreamParser.init(false);
    sink = .{};
    _ = parser.handleSpecialToken(tok_mod.TOK_TOOL_CALL_OPEN, &sink, Sink.emit);
    parser.feedBytes("call:save{data:[1}", &sink, Sink.emit);
    _ = parser.handleSpecialToken(tok_mod.TOK_TOOL_CALL_CLOSE, &sink, Sink.emit);
    try std.testing.expectEqual(wire.Stop.invalid_tool_call, parser.finish(.eos));
    try std.testing.expect(!sink.ended);
}
