const std = @import("std");
const wire = @import("wire");
const tok_mod = @import("tokenizer.zig");
const Tokenizer = tok_mod.Tokenizer;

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
// Native LFM3 Chat Template Renderer -> Direct Token Stream + Checkpoint Positions
// Matches LFM3-1.7B's Jinja template byte-for-byte & special-token-for-special-token
// ============================================================================

pub fn renderChatTokens(
    tok: *const Tokenizer,
    req: *const ParsedRequest,
    out: []u32,
    marks: *TemplateMarks,
) !usize {
    var len: usize = 0;
    marks.* = .{};

    // Raw bypass mode if single message has role == .raw
    if (req.n_msgs == 1 and req.msgs[0].role == .raw) {
        try tok.encode(req.msgs[0].content, true, out, &len);
        return len;
    }

    const enable_thinking = (req.hdr.flags & FLAG_ENABLE_THINKING) != 0;
    const preserve_thinking = (req.hdr.flags & FLAG_PRESERVE_THINKING) != 0;

    try pushTok(out, &len, tok_mod.TOK_BOS); // <|startoftext|>

    var msg_start: usize = 0;
    const has_sys_msg = (req.n_msgs > 0 and req.msgs[0].role == .system);
    const sys_text: []const u8 = if (has_sys_msg) req.msgs[0].content else "";
    if (has_sys_msg) msg_start = 1;

    if (sys_text.len > 0 or req.n_tools > 0) {
        try pushTok(out, &len, tok_mod.TOK_IM_START);
        try tok.encode("system\n", false, out, &len);
        if (sys_text.len > 0) {
            try tok.encode(sys_text, false, out, &len);
            if (req.n_tools > 0) try tok.encode("\n\n", false, out, &len);
        }
        if (req.n_tools > 0) {
            try pushTok(out, &len, tok_mod.TOK_TOOLS_OPEN);
            try tok.encode("\n", false, out, &len);
            for (0..req.n_tools) |ti| {
                if (ti > 0) try tok.encode("\n", false, out, &len);
                const t = req.tools[ti];
                // Render {"name": "...", "description": "...", "parameters": {...}}
                try tok.encode("{\"name\": \"", false, out, &len);
                try encodeJsonText(tok, t.name, out, &len);
                if (t.description.len > 0) {
                    try tok.encode("\", \"description\": \"", false, out, &len);
                    try encodeJsonText(tok, t.description, out, &len);
                }
                try tok.encode("\", \"parameters\": ", false, out, &len);
                try tok.encode(if (t.params_schema_json.len > 0) t.params_schema_json else "{\"type\": \"object\", \"properties\": {}}", false, out, &len);
                try tok.encode("}", false, out, &len);
            }
            try tok.encode("\n", false, out, &len);
            try pushTok(out, &len, tok_mod.TOK_TOOLS_CLOSE);
        }
        try pushTok(out, &len, tok_mod.TOK_IM_END);
        try tok.encode("\n", false, out, &len);
        marks.system_end_pos = @intCast(len);
    }

    // Find last user index among remaining messages
    var last_user_idx: isize = -1;
    for (msg_start..req.n_msgs) |mi| {
        if (req.msgs[mi].role == .user) last_user_idx = @intCast(mi);
    }

    var mi: usize = msg_start;
    while (mi < req.n_msgs) : (mi += 1) {
        const m = req.msgs[mi];
        if (m.role == .tool and m.tool_ref != 0) {
            // LFM's native format has no ID field, so replay results in call order.
            const previous = req.msgs[mi - 1];
            var ordered: [256]?usize = @splat(null);
            var n: usize = 0;
            while (mi < req.n_msgs and req.msgs[mi].role == .tool) : (mi += 1) {
                const position = req.msgs[mi].tool_ref - 1 - previous.tc_start;
                ordered[position] = mi;
                n += 1;
            }
            if (n != previous.n_tool_calls) return error.MissingToolResult;
            for (ordered[0..n]) |idx| {
                try pushTok(out, &len, tok_mod.TOK_IM_START);
                try renderToolResult(tok, req.msgs[idx.?].content, out, &len);
            }
            mi -= 1;
            continue;
        }
        try pushTok(out, &len, tok_mod.TOK_IM_START);

        switch (m.role) {
            .user => {
                try tok.encode("user\n", false, out, &len);
                try tok.encode(m.content, false, out, &len);
                try pushTok(out, &len, tok_mod.TOK_IM_END);
                try tok.encode("\n", false, out, &len);
            },
            .system => {
                try tok.encode("system\n", false, out, &len);
                try tok.encode(m.content, false, out, &len);
                try pushTok(out, &len, tok_mod.TOK_IM_END);
                try tok.encode("\n", false, out, &len);
            },
            .tool => try renderToolResult(tok, m.content, out, &len),
            .assistant => {
                try tok.encode("assistant\n", false, out, &len);
                const keep_thinking = preserve_thinking or (@as(isize, @intCast(mi)) > last_user_idx);
                try pushTok(out, &len, tok_mod.TOK_THINK_OPEN);
                if (keep_thinking and m.thinking.len > 0) {
                    try tok.encode(m.thinking, false, out, &len);
                }
                try pushTok(out, &len, tok_mod.TOK_THINK_CLOSE);

                if (m.content.len > 0) {
                    try tok.encode(m.content, false, out, &len);
                }
                for (0..m.n_tool_calls) |tci| {
                    if (tci > 0) try tok.encode("\n\n", false, out, &len);
                    const tc = req.tool_calls[m.tc_start + tci];
                    try pushTok(out, &len, tok_mod.TOK_TOOL_CALL_OPEN);
                    try tok.encode("\n", false, out, &len);
                    try pushTok(out, &len, tok_mod.TOK_FN_OPEN);
                    try tok.encode(tc.fn_name, false, out, &len);
                    try tok.encode(">\n", false, out, &len);
                    for (0..tc.n_params) |pi| {
                        const kv = req.tool_params[tc.param_start + pi];
                        try pushTok(out, &len, tok_mod.TOK_PARAM_OPEN);
                        try tok.encode(kv.key, false, out, &len);
                        try tok.encode(">\n", false, out, &len);
                        try tok.encode(kv.val, false, out, &len);
                        try tok.encode("\n", false, out, &len);
                        try pushTok(out, &len, tok_mod.TOK_PARAM_CLOSE);
                        try tok.encode("\n", false, out, &len);
                    }
                    try pushTok(out, &len, tok_mod.TOK_FN_CLOSE);
                    try tok.encode("\n", false, out, &len);
                    try pushTok(out, &len, tok_mod.TOK_TOOL_CALL_CLOSE);
                }
                try pushTok(out, &len, tok_mod.TOK_IM_END);
                try tok.encode("\n", false, out, &len);
            },
            .raw => {
                try tok.encode(m.content, true, out, &len);
            },
        }
    }

    // Generation prompt: <|im_start|>assistant\n<think> (or <think></think> if thinking disabled)
    try pushTok(out, &len, tok_mod.TOK_IM_START);
    try tok.encode("assistant\n", false, out, &len);
    try pushTok(out, &len, tok_mod.TOK_THINK_OPEN);
    marks.last_asst_think_pos = @intCast(len);
    if (!enable_thinking) {
        try pushTok(out, &len, tok_mod.TOK_THINK_CLOSE);
    }

    return len;
}

fn renderToolResult(tok: *const Tokenizer, content: []const u8, out: []u32, len: *usize) !void {
    try tok.encode("tool\n", false, out, len);
    try pushTok(out, len, tok_mod.TOK_TOOL_RESP_OPEN);
    try tok.encode("\n", false, out, len);
    try tok.encode(content, false, out, len);
    try tok.encode("\n", false, out, len);
    try pushTok(out, len, tok_mod.TOK_TOOL_RESP_CLOSE);
    try pushTok(out, len, tok_mod.TOK_IM_END);
    try tok.encode("\n", false, out, len);
}

fn encodeJsonText(tok: *const Tokenizer, text: []const u8, out: []u32, len: *usize) !void {
    const hex = "0123456789abcdef";
    var start: usize = 0;
    for (text, 0..) |b, i| {
        if (b >= 32 and b != '\\' and b != '"') continue;
        try tok.encode(text[start..i], false, out, len);
        if (b < 32) {
            try tok.encode(&.{ '\\', 'u', '0', '0', hex[b >> 4], hex[b & 15] }, false, out, len);
        } else {
            try tok.encode(&.{ '\\', b }, false, out, len);
        }
        start = i + 1;
    }
    try tok.encode(text[start..], false, out, len);
}

inline fn pushTok(out: []u32, len: *usize, t: u32) !void {
    if (len.* >= out.len) return error.PromptTooLong;
    out[len.*] = t;
    len.* += 1;
}

// ============================================================================
// Streaming Zero-Allocation <think> & <tool_call> State-Machine Parser
// Dispatches on LFM3 special token IDs (124901..125024) + XML parameter syntax
// ============================================================================
pub const StreamParser = struct {
    const State = enum(u8) {
        think,
        after_think_nl,
        text,
        tool_wait_fn,
        tool_fn_name,
        tool_in_fn,
        tool_param_name,
        tool_param_val_lead_nl,
        tool_param_val,
        tool_end_fn,
        after_tool_nl,
    };

    state: State,
    utf8_buf: tok_mod.Utf8StreamBuffer = .{},
    name_buf: [256]u8 = undefined,
    name_len: usize = 0,
    pending_param_nl: bool = false,
    active: bool = false,
    malformed: bool = false,
    completed: bool = false,
    native_args: bool = false, // LFM3 parameters are text, with JSON for structured values.

    pub fn finish(self: *const StreamParser, reason: wire.Stop) wire.Stop {
        if (self.malformed or self.active) return .invalid_tool_call;
        return if (self.completed) .tool_calls else reason;
    }

    fn expect(self: *StreamParser, ok: bool) void {
        if (!ok) self.malformed = true;
    }

    fn appendName(self: *StreamParser, part: []const u8) void {
        const n = @min(part.len, self.name_buf.len - self.name_len);
        self.expect(n == part.len);
        @memcpy(self.name_buf[self.name_len .. self.name_len + n], part[0..n]);
        self.name_len += n;
    }

    pub fn init(start_in_think: bool) StreamParser {
        return .{
            .state = if (start_in_think) .think else .after_think_nl,
        };
    }

    /// Feed a generated token ID. Returns `true` if generation should stop (`<|im_end|>` or `<|endoftext|>`).
    pub fn feedToken(
        self: *StreamParser,
        tok: *const Tokenizer,
        tid: u32,
        ctx: *anyopaque,
        emit: EmitFn,
    ) bool {
        if (tid == tok_mod.TOK_IM_END or tid == tok_mod.TOK_EOS_TEXT) {
            self.utf8_buf.reset();
            return true;
        }

        // Fast special-token transitions
        switch (tid) {
            tok_mod.TOK_THINK_OPEN => {
                self.expect(!self.active);
                self.utf8_buf.reset();
                self.state = .think;
                return false;
            },
            tok_mod.TOK_THINK_CLOSE => {
                self.expect(!self.active);
                self.utf8_buf.reset();
                self.state = .after_think_nl;
                return false;
            },
            tok_mod.TOK_TOOL_CALL_OPEN => {
                self.utf8_buf.reset();
                self.expect(!self.active);
                self.active = true;
                self.state = .tool_wait_fn;
                return false;
            },
            tok_mod.TOK_TOOL_CALL_CLOSE => {
                self.utf8_buf.reset();
                self.expect(self.active and self.state == .tool_end_fn);
                if (!self.malformed) {
                    emit(ctx, .tool_call_end, "");
                    self.completed = true;
                }
                self.active = false;
                self.state = .after_tool_nl;
                return false;
            },
            tok_mod.TOK_FN_OPEN => {
                self.expect(self.active and self.state == .tool_wait_fn and self.utf8_buf.carry_len == 0);
                self.utf8_buf.reset();
                self.name_len = 0;
                self.state = .tool_fn_name;
                return false;
            },
            tok_mod.TOK_FN_CLOSE => {
                self.expect(self.active and self.state == .tool_in_fn and self.utf8_buf.carry_len == 0);
                self.utf8_buf.reset();
                self.state = .tool_end_fn;
                return false;
            },
            tok_mod.TOK_PARAM_OPEN => {
                self.expect(self.active and self.state == .tool_in_fn and self.utf8_buf.carry_len == 0);
                self.utf8_buf.reset();
                self.name_len = 0;
                self.pending_param_nl = false;
                self.state = .tool_param_name;
                return false;
            },
            tok_mod.TOK_PARAM_CLOSE => {
                self.expect(self.active and self.utf8_buf.carry_len == 0 and (self.state == .tool_param_val or self.state == .tool_param_val_lead_nl));
                self.utf8_buf.reset();
                self.pending_param_nl = false; // Strip formatting newline before </parameter>
                if (!self.malformed) emit(ctx, .tool_param_end, "");
                self.state = .tool_in_fn;
                return false;
            },
            else => {},
        }

        if (tid >= 124893) return false; // Ignore any other non-printable control token

        var raw_dec: [256]u8 = undefined;
        var utf8_out: [260]u8 = undefined;
        const raw_bytes = tok.decodeTokenBytes(tid, &raw_dec);
        const bytes = self.utf8_buf.push(raw_bytes, &utf8_out);
        self.expect(!self.active or !self.utf8_buf.invalid);
        if (bytes.len == 0) return false;

        self.feedBytes(bytes, ctx, emit);
        return false;
    }

    fn feedBytes(self: *StreamParser, bytes: []const u8, ctx: *anyopaque, emit: EmitFn) void {
        var i: usize = 0;
        while (i < bytes.len) {
            if (self.malformed) return;
            switch (self.state) {
                .think => {
                    emit(ctx, .think_delta, bytes[i..]);
                    return;
                },
                .after_think_nl => {
                    if (bytes[i] == '\n' or bytes[i] == '\r') {
                        i += 1;
                    }
                    self.state = .text;
                },
                .after_tool_nl => {
                    if (bytes[i] == '\n' or bytes[i] == '\r') {
                        i += 1;
                    }
                    self.state = .text;
                },
                .text => {
                    emit(ctx, .text_delta, bytes[i..]);
                    return;
                },
                .tool_wait_fn, .tool_in_fn, .tool_end_fn => {
                    self.expect(std.ascii.isWhitespace(bytes[i]));
                    i += 1;
                },
                .tool_fn_name, .tool_param_name => {
                    const gt = std.mem.indexOfScalarPos(u8, bytes, i, '>') orelse {
                        self.appendName(bytes[i..]);
                        return;
                    };
                    self.appendName(bytes[i..gt]);
                    const name = self.name_buf[0..self.name_len];
                    self.expect(wire.validName(name));
                    if (self.malformed) return;
                    const is_fn = self.state == .tool_fn_name;
                    emit(ctx, if (is_fn) .tool_call_start else .tool_param_start, name);
                    self.state = if (is_fn) .tool_in_fn else .tool_param_val_lead_nl;
                    i = gt + 1;
                },
                .tool_param_val_lead_nl => {
                    if (bytes[i] == '\n') i += 1;
                    self.state = .tool_param_val;
                },
                .tool_param_val => {
                    const chunk = bytes[i..];
                    if (self.pending_param_nl) {
                        emit(ctx, .tool_param_delta, "\n");
                        self.pending_param_nl = false;
                    }
                    if (chunk[chunk.len - 1] == '\n') {
                        if (chunk.len > 1) {
                            emit(ctx, .tool_param_delta, chunk[0 .. chunk.len - 1]);
                        }
                        self.pending_param_nl = true;
                    } else {
                        emit(ctx, .tool_param_delta, chunk);
                    }
                    return;
                },
            }
        }
    }
};

test "LFM requires the matching parameter, function and call terminators" {
    const Sink = struct {
        ended: bool = false,
        fn emit(ctx: *anyopaque, kind: FrameKind, _: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (kind == .tool_call_end) self.ended = true;
        }
    };
    var tok: Tokenizer = undefined; // feedToken only sees control IDs here
    var sink: Sink = .{};
    var parser = StreamParser.init(false);
    _ = parser.feedToken(&tok, tok_mod.TOK_TOOL_CALL_OPEN, &sink, Sink.emit);
    _ = parser.feedToken(&tok, tok_mod.TOK_FN_OPEN, &sink, Sink.emit);
    parser.feedBytes("save>\n", &sink, Sink.emit);
    _ = parser.feedToken(&tok, tok_mod.TOK_PARAM_OPEN, &sink, Sink.emit);
    parser.feedBytes("x>\n[1, 2]\n", &sink, Sink.emit);
    _ = parser.feedToken(&tok, tok_mod.TOK_PARAM_CLOSE, &sink, Sink.emit);
    try std.testing.expectEqual(wire.Stop.invalid_tool_call, parser.finish(.length));
    var malformed = parser;
    _ = malformed.feedToken(&tok, tok_mod.TOK_TOOL_CALL_CLOSE, &sink, Sink.emit);
    try std.testing.expectEqual(wire.Stop.invalid_tool_call, malformed.finish(.eos));
    try std.testing.expect(!sink.ended);
    _ = parser.feedToken(&tok, tok_mod.TOK_FN_CLOSE, &sink, Sink.emit);
    _ = parser.feedToken(&tok, tok_mod.TOK_TOOL_CALL_CLOSE, &sink, Sink.emit);
    try std.testing.expectEqual(wire.Stop.tool_calls, parser.finish(.length));
    try std.testing.expect(sink.ended);
}
