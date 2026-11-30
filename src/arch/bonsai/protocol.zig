const std = @import("std");
const wire = @import("wire");
const tok_mod = @import("tokenizer.zig");
const Tokenizer = tok_mod.Tokenizer;

pub const MAGIC = wire.MAGIC;
pub const FLAG_ENABLE_THINKING = wire.FLAG_ENABLE_THINKING;
pub const FLAG_PRESERVE_THINKING = wire.FLAG_PRESERVE_THINKING;
pub const FLAG_RESET_CACHE = wire.FLAG_RESET_CACHE;
pub const FLAG_REASONING_LOW = wire.FLAG_REASONING_LOW;
pub const FLAG_REASONING_XHIGH = wire.FLAG_REASONING_XHIGH;
pub const ReasoningEffort = wire.ReasoningEffort;
pub const reasoningEffort = wire.reasoningEffort;
pub const reasoningFlags = wire.reasoningFlags;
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
// Native Ternary-Bonsai-2.5 (Qwen3.5/3.8) Chat Template Renderer
// Matches the GGUF Jinja template token-for-token across all reasoning efforts
// (`none`, `low`, `medium`, `xhigh`).
// ============================================================================

pub const REASONING_XHIGH =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
pub const REASONING_LOW =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

pub fn reasoningInstructions(effort: ReasoningEffort) []const u8 {
    return switch (effort) {
        .xhigh => REASONING_XHIGH,
        .low => REASONING_LOW,
        .medium, .none => "",
    };
}

const TOOL_HEADER = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOL_FOOTER =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" ++
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" ++
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n" ++
    "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" ++
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" ++
    "- Required parameters MUST be specified\n" ++
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" ++
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n" ++
    "</IMPORTANT>";

pub fn renderChatTokens(
    tok: *const Tokenizer,
    req: *const ParsedRequest,
    out: []u32,
    marks: *TemplateMarks,
) !usize {
    var len: usize = 0;
    marks.* = .{};

    if (req.n_msgs == 1 and req.msgs[0].role == .raw) {
        try tok.encode(req.msgs[0].content, true, out, &len);
        return len;
    }

    const effort = wire.reasoningEffort(req.hdr.flags);
    const enable_thinking = effort != .none;
    const preserve_thinking = (req.hdr.flags & FLAG_PRESERVE_THINKING) != 0;
    const reasoning_instr = reasoningInstructions(effort);

    var msg_start: usize = 0;
    const has_sys_msg = (req.n_msgs > 0 and req.msgs[0].role == .system);
    const sys_text = std.mem.trim(u8, if (has_sys_msg) req.msgs[0].content else "", " \t\r\n");
    if (has_sys_msg) msg_start = 1;

    if (req.n_tools > 0) {
        try pushTok(out, &len, tok_mod.TOK_IM_START);
        try tok.encode("system\n", false, out, &len);
        if (reasoning_instr.len > 0) {
            try tok.encode(reasoning_instr, false, out, &len);
            try tok.encode("\n\n", false, out, &len);
        }
        try tok.encode(TOOL_HEADER, false, out, &len);
        for (0..req.n_tools) |ti| {
            const t = req.tools[ti];
            try tok.encode("\n{\"type\": \"function\", \"function\": {\"name\": \"", false, out, &len);
            try encodeJsonText(tok, t.name, out, &len);
            if (t.description.len > 0) {
                try tok.encode("\", \"description\": \"", false, out, &len);
                try encodeJsonText(tok, t.description, out, &len);
            }
            try tok.encode("\", \"parameters\": ", false, out, &len);
            try tok.encode(if (t.params_schema_json.len > 0) t.params_schema_json else "{\"type\": \"object\", \"properties\": {}}", false, out, &len);
            try tok.encode("}}", false, out, &len);
        }
        try tok.encode(TOOL_FOOTER, true, out, &len);
        if (sys_text.len > 0) {
            try tok.encode("\n\n", false, out, &len);
            try tok.encode(sys_text, false, out, &len);
        }
        try pushTok(out, &len, tok_mod.TOK_IM_END);
        try tok.encode("\n", false, out, &len);
        marks.system_end_pos = @intCast(len);
    } else if (sys_text.len > 0 or reasoning_instr.len > 0) {
        try pushTok(out, &len, tok_mod.TOK_IM_START);
        try tok.encode("system\n", false, out, &len);
        if (reasoning_instr.len > 0) {
            try tok.encode(reasoning_instr, false, out, &len);
            if (sys_text.len > 0) {
                try tok.encode("\n\n", false, out, &len);
                try tok.encode(sys_text, false, out, &len);
            }
        } else {
            try tok.encode(sys_text, false, out, &len);
        }
        try pushTok(out, &len, tok_mod.TOK_IM_END);
        try tok.encode("\n", false, out, &len);
        marks.system_end_pos = @intCast(len);
    }

    var last_user_idx: isize = -1;
    for (msg_start..req.n_msgs) |mi| {
        if (req.msgs[mi].role == .user) last_user_idx = @intCast(mi);
    }

    var mi: usize = msg_start;
    while (mi < req.n_msgs) : (mi += 1) {
        const m = req.msgs[mi];
        switch (m.role) {
            .user => {
                try pushTok(out, &len, tok_mod.TOK_IM_START);
                try tok.encode("user\n", false, out, &len);
                try tok.encode(std.mem.trim(u8, m.content, " \t\r\n"), false, out, &len);
                try pushTok(out, &len, tok_mod.TOK_IM_END);
                try tok.encode("\n", false, out, &len);
            },
            .system => {
                try pushTok(out, &len, tok_mod.TOK_IM_START);
                try tok.encode("system\n", false, out, &len);
                try tok.encode(std.mem.trim(u8, m.content, " \t\r\n"), false, out, &len);
                try pushTok(out, &len, tok_mod.TOK_IM_END);
                try tok.encode("\n", false, out, &len);
            },
            .tool => {
                // Qwen3.5 wraps consecutive tool responses inside a single <|im_start|>user block.
                try pushTok(out, &len, tok_mod.TOK_IM_START);
                try tok.encode("user", false, out, &len);
                while (mi < req.n_msgs and req.msgs[mi].role == .tool) : (mi += 1) {
                    try tok.encode("\n", false, out, &len);
                    try pushTok(out, &len, tok_mod.TOK_TOOL_RESP_OPEN);
                    try tok.encode("\n", false, out, &len);
                    try tok.encode(std.mem.trim(u8, req.msgs[mi].content, " \t\r\n"), false, out, &len);
                    try tok.encode("\n", false, out, &len);
                    try pushTok(out, &len, tok_mod.TOK_TOOL_RESP_CLOSE);
                }
                try pushTok(out, &len, tok_mod.TOK_IM_END);
                try tok.encode("\n", false, out, &len);
                mi -= 1;
            },
            .assistant => {
                const content = std.mem.trim(u8, m.content, " \t\r\n");
                const thinking = std.mem.trim(u8, m.thinking, " \t\r\n");
                const keep_thinking = preserve_thinking or (@as(isize, @intCast(mi)) > last_user_idx);

                try pushTok(out, &len, tok_mod.TOK_IM_START);
                try tok.encode("assistant\n", false, out, &len);
                if (keep_thinking) {
                    try pushTok(out, &len, tok_mod.TOK_THINK_OPEN);
                    try tok.encode("\n", false, out, &len);
                    if (thinking.len > 0) try tok.encode(thinking, false, out, &len);
                    try tok.encode("\n", false, out, &len);
                    try pushTok(out, &len, tok_mod.TOK_THINK_CLOSE);
                    try tok.encode("\n\n", false, out, &len);
                }
                if (content.len > 0) {
                    try tok.encode(content, false, out, &len);
                }
                for (0..m.n_tool_calls) |tci| {
                    if (tci == 0) {
                        if (content.len > 0) try tok.encode("\n\n", false, out, &len);
                    } else {
                        try tok.encode("\n", false, out, &len);
                    }
                    const tc = req.tool_calls[m.tc_start + tci];
                    try pushTok(out, &len, tok_mod.TOK_TOOL_CALL_OPEN);
                    try tok.encode("\n<function=", false, out, &len);
                    try tok.encode(tc.fn_name, false, out, &len);
                    try tok.encode(">\n", false, out, &len);
                    for (0..tc.n_params) |pi| {
                        const kv = req.tool_params[tc.param_start + pi];
                        try tok.encode("<parameter=", false, out, &len);
                        try tok.encode(kv.key, false, out, &len);
                        try tok.encode(">\n", false, out, &len);
                        try tok.encode(kv.val, false, out, &len);
                        try tok.encode("\n</parameter>\n", false, out, &len);
                    }
                    try tok.encode("</function>\n", false, out, &len);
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

    // Generation prompt: <|im_start|>assistant\n<think>\n (or <think>\n\n</think>\n\n if no-think)
    try pushTok(out, &len, tok_mod.TOK_IM_START);
    try tok.encode("assistant\n", false, out, &len);
    try pushTok(out, &len, tok_mod.TOK_THINK_OPEN);
    try tok.encode("\n", false, out, &len);
    marks.last_asst_think_pos = @intCast(len);
    if (!enable_thinking) {
        try tok.encode("\n", false, out, &len);
        try pushTok(out, &len, tok_mod.TOK_THINK_CLOSE);
        try tok.encode("\n\n", false, out, &len);
    }

    return len;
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
// ============================================================================
pub const StreamParser = struct {
    const State = enum(u8) {
        think,
        after_think_ws,
        text,
        tool_body,
        tool_param_val,
    };

    state: State = .think,
    utf8_buf: wire.Utf8StreamBuffer = .{},
    tag_buf: [512]u8 = undefined,
    tag_len: usize = 0,
    in_tag: bool = false,
    tail_buf: [32]u8 = undefined,
    tail_len: usize = 0,
    strip_lead_nl: bool = false,
    active_call: bool = false,
    active_fn: bool = false,
    active_param: bool = false,
    malformed: bool = false,
    completed: bool = false,
    native_args: bool = false,

    pub fn init(start_in_think: bool) StreamParser {
        return .{
            .state = if (start_in_think) .think else .text,
        };
    }

    pub fn isEos(tid: u32) bool {
        return tid == tok_mod.TOK_IM_END or tid == tok_mod.TOK_EOS_TEXT;
    }

    pub fn finish(self: *const StreamParser, reason: wire.Stop) wire.Stop {
        if (self.malformed or self.active_call) return .invalid_tool_call;
        return if (self.completed) .tool_calls else reason;
    }

    pub fn feedToken(
        self: *StreamParser,
        tok: *const Tokenizer,
        tid: u32,
        ctx: *anyopaque,
        emit: EmitFn,
    ) bool {
        if (isEos(tid)) {
            self.flushParamTail(ctx, emit);
            self.utf8_buf.reset();
            return true;
        }

        switch (tid) {
            tok_mod.TOK_THINK_OPEN => {
                if (self.active_call) self.malformed = true;
                self.utf8_buf.reset();
                self.state = .think;
                return false;
            },
            tok_mod.TOK_THINK_CLOSE => {
                if (self.active_call) self.malformed = true;
                self.utf8_buf.reset();
                self.state = .after_think_ws;
                return false;
            },
            tok_mod.TOK_TOOL_CALL_OPEN => {
                if (self.active_call) self.malformed = true;
                self.utf8_buf.reset();
                self.state = .tool_body;
                self.tag_len = 0;
                self.in_tag = false;
                self.active_call = true;
                self.active_fn = false;
                self.active_param = false;
                return false;
            },
            tok_mod.TOK_TOOL_CALL_CLOSE => {
                self.flushParamTail(ctx, emit);
                if (self.active_param) {
                    if (!self.malformed) emit(ctx, .tool_param_end, "");
                    self.active_param = false;
                }
                if (self.active_call) {
                    if (!self.active_fn) self.malformed = true;
                    if (!self.malformed) {
                        emit(ctx, .tool_call_end, "");
                        self.completed = true;
                    }
                    self.active_call = false;
                    self.active_fn = false;
                } else {
                    self.malformed = true;
                }
                self.utf8_buf.reset();
                self.state = .text;
                return false;
            },
            else => {},
        }

        if (tid >= 248044) return false;

        var raw_dec: [256]u8 = undefined;
        var utf8_out: [260]u8 = undefined;
        const raw_bytes = tok.decodeTokenBytes(tid, &raw_dec);
        const bytes = self.utf8_buf.push(raw_bytes, &utf8_out);
        if (bytes.len == 0) return false;

        self.feedBytes(bytes, ctx, emit);
        return false;
    }

    pub fn feedBytes(self: *StreamParser, bytes: []const u8, ctx: *anyopaque, emit: EmitFn) void {
        var i: usize = 0;
        while (i < bytes.len) {
            if (self.malformed) return;
            switch (self.state) {
                .think => {
                    emit(ctx, .think_delta, bytes[i..]);
                    return;
                },
                .after_think_ws => {
                    while (i < bytes.len and (bytes[i] == '\n' or bytes[i] == '\r')) : (i += 1) {}
                    if (i < bytes.len) self.state = .text;
                },
                .text => {
                    emit(ctx, .text_delta, bytes[i..]);
                    return;
                },
                .tool_body => {
                    const b = bytes[i];
                    i += 1;
                    if (!self.in_tag) {
                        if (b == '<') {
                            self.in_tag = true;
                            self.tag_len = 0;
                        }
                    } else {
                        if (b == '>') {
                            self.in_tag = false;
                            const tag = self.tag_buf[0..self.tag_len];
                            if (std.mem.startsWith(u8, tag, "function=")) {
                                const fn_name = tag["function=".len..];
                                if (wire.validName(fn_name)) {
                                    emit(ctx, .tool_call_start, fn_name);
                                    self.active_fn = true;
                                } else {
                                    self.malformed = true;
                                }
                            } else if (std.mem.startsWith(u8, tag, "parameter=")) {
                                const p_name = tag["parameter=".len..];
                                if (self.active_fn and wire.validName(p_name)) {
                                    emit(ctx, .tool_param_start, p_name);
                                    self.active_param = true;
                                    self.strip_lead_nl = true;
                                    self.tail_len = 0;
                                    self.state = .tool_param_val;
                                } else {
                                    self.malformed = true;
                                }
                            }
                            self.tag_len = 0;
                        } else if (self.tag_len < self.tag_buf.len) {
                            self.tag_buf[self.tag_len] = b;
                            self.tag_len += 1;
                        }
                    }
                },
                .tool_param_val => {
                    if (self.strip_lead_nl) {
                        if (bytes[i] == '\n') i += 1;
                        self.strip_lead_nl = false;
                        continue;
                    }
                    const b = bytes[i];
                    i += 1;
                    if (self.tail_len < self.tail_buf.len) {
                        self.tail_buf[self.tail_len] = b;
                        self.tail_len += 1;
                    }
                    const close_tag = "</parameter>";
                    if (self.tail_len >= close_tag.len and
                        std.mem.eql(u8, self.tail_buf[self.tail_len - close_tag.len .. self.tail_len], close_tag))
                    {
                        var prefix_len = self.tail_len - close_tag.len;
                        if (prefix_len > 0 and self.tail_buf[prefix_len - 1] == '\n') {
                            prefix_len -= 1;
                        }
                        if (prefix_len > 0) {
                            emit(ctx, .tool_param_delta, self.tail_buf[0..prefix_len]);
                        }
                        emit(ctx, .tool_param_end, "");
                        self.active_param = false;
                        self.tail_len = 0;
                        self.state = .tool_body;
                    } else if (self.tail_len > 14) {
                        const flush_n = self.tail_len - 13;
                        emit(ctx, .tool_param_delta, self.tail_buf[0..flush_n]);
                        std.mem.copyForwards(u8, self.tail_buf[0..13], self.tail_buf[flush_n..self.tail_len]);
                        self.tail_len = 13;
                    }
                },
            }
        }
    }

    fn flushParamTail(self: *StreamParser, ctx: *anyopaque, emit: EmitFn) void {
        if (self.state == .tool_param_val and self.tail_len > 0) {
            if (!self.malformed) emit(ctx, .tool_param_delta, self.tail_buf[0..self.tail_len]);
            self.tail_len = 0;
        }
    }

    /// Convenience helper for WASM ring-buffer framing.
    pub fn feedTokenToBuf(
        self: *StreamParser,
        tok: *const Tokenizer,
        tid: u32,
        frame_out: []u8,
        frame_len: *usize,
    ) bool {
        const BufSink = struct {
            out: []u8,
            out_len: *usize,
            fn emit(ctx: *anyopaque, kind: FrameKind, payload: []const u8) void {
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
        var sink = BufSink{ .out = frame_out, .out_len = frame_len };
        return self.feedToken(tok, tid, &sink, BufSink.emit);
    }
};

test "Bonsai StreamParser handles think and tool_call XML across chunk splits" {
    const Sink = struct {
        first_kind: ?FrameKind = null,
        ended: bool = false,
        fn emit(ctx: *anyopaque, kind: FrameKind, _: []const u8) void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            if (s.first_kind == null) s.first_kind = kind;
            if (kind == .tool_call_end) s.ended = true;
        }
    };
    var sink: Sink = .{};
    var parser = StreamParser.init(true);
    var dummy_tok: tok_mod.Tokenizer = .{};

    parser.feedBytes("thinking step", &sink, Sink.emit);
    try std.testing.expectEqual(FrameKind.think_delta, sink.first_kind.?);

    _ = parser.feedToken(&dummy_tok, tok_mod.TOK_THINK_CLOSE, &sink, Sink.emit);
    parser.feedBytes("\n\nHello", &sink, Sink.emit);

    _ = parser.feedToken(&dummy_tok, tok_mod.TOK_TOOL_CALL_OPEN, &sink, Sink.emit);
    parser.feedBytes("\n<func", &sink, Sink.emit);
    parser.feedBytes("tion=bash>\n<parameter=command>\npython3 -c 'print(42)'\n</para", &sink, Sink.emit);
    parser.feedBytes("meter>\n</function>\n", &sink, Sink.emit);
    _ = parser.feedToken(&dummy_tok, tok_mod.TOK_TOOL_CALL_CLOSE, &sink, Sink.emit);
    try std.testing.expect(parser.completed);
    try std.testing.expect(sink.ended);
    try std.testing.expectEqual(wire.Stop.tool_calls, parser.finish(.eos));
}

fn decodeSyntheticTokens(toks: []const u32, buf: []u8) []const u8 {
    var pos: usize = 0;
    for (toks) |tid| {
        if (tid < 256) {
            buf[pos] = @intCast(tid);
            pos += 1;
        } else {
            for (tok_mod.SPECIAL_TOKENS) |sp| {
                if (sp.id == tid) {
                    @memcpy(buf[pos .. pos + sp.text.len], sp.text);
                    pos += sp.text.len;
                    break;
                }
            }
        }
    }
    return buf[0..pos];
}

test "Bonsai renderChatTokens matches GGUF template across all reasoning efforts" {
    var tok: tok_mod.Tokenizer = .{};
    for (0..256) |b| tok.byte_to_tok[b] = @intCast(b);

    var tok_out: [8192]u32 = undefined;
    var text_buf: [8192]u8 = undefined;
    var marks: TemplateMarks = .{};

    // 1. User-only message across none / low / medium / xhigh
    var user_only = [_]MessageView{.{
        .role = .user,
        .content = "Hi",
        .thinking = "",
        .tc_start = 0,
        .n_tool_calls = 0,
    }};
    var req: ParsedRequest = .{
        .hdr = .{ .magic = MAGIC, .payload_bytes = 0, .max_tokens = 16, .temp = 0, .repeat_penalty = 1, .top_k = 1, .flags = 0, .n_msgs = 1 },
        .msgs = &user_only,
        .n_msgs = 1,
    };

    req.hdr.flags = reasoningFlags(.none);
    var n = try renderChatTokens(&tok, &req, &tok_out, &marks);
    try std.testing.expectEqual(@as(u32, 0), marks.system_end_pos);
    try std.testing.expectEqualStrings(
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        decodeSyntheticTokens(tok_out[0..n], &text_buf),
    );

    req.hdr.flags = reasoningFlags(.medium);
    n = try renderChatTokens(&tok, &req, &tok_out, &marks);
    try std.testing.expectEqual(@as(u32, 0), marks.system_end_pos);
    try std.testing.expectEqualStrings(
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
        decodeSyntheticTokens(tok_out[0..n], &text_buf),
    );

    req.hdr.flags = reasoningFlags(.low);
    n = try renderChatTokens(&tok, &req, &tok_out, &marks);
    try std.testing.expect(marks.system_end_pos > 0);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\n" ++ REASONING_LOW ++ "<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
        decodeSyntheticTokens(tok_out[0..n], &text_buf),
    );

    req.hdr.flags = reasoningFlags(.xhigh);
    n = try renderChatTokens(&tok, &req, &tok_out, &marks);
    try std.testing.expect(marks.system_end_pos > 0);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\n" ++ REASONING_XHIGH ++ "<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
        decodeSyntheticTokens(tok_out[0..n], &text_buf),
    );

    // 2. System + User with xhigh prepends instruction + "\n\n" + system prompt
    var sys_user = [_]MessageView{
        .{ .role = .system, .content = "Be concise.", .thinking = "", .tc_start = 0, .n_tool_calls = 0 },
        .{ .role = .user, .content = "Hi", .thinking = "", .tc_start = 0, .n_tool_calls = 0 },
    };
    req.msgs = &sys_user;
    req.n_msgs = 2;
    req.hdr.flags = reasoningFlags(.xhigh);
    n = try renderChatTokens(&tok, &req, &tok_out, &marks);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\n" ++ REASONING_XHIGH ++ "\n\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
        decodeSyntheticTokens(tok_out[0..n], &text_buf),
    );

    // 3. Tools + System + User with low places reasoning instruction BEFORE "# Tools" and system AFTER TOOL_FOOTER
    var tools = [_]ToolSpec{.{
        .name = "ping",
        .description = "Ping host",
        .params_schema_json = "{\"type\": \"object\", \"properties\": {}}",
    }};
    req.tools = &tools;
    req.n_tools = 1;
    req.hdr.flags = reasoningFlags(.low);
    n = try renderChatTokens(&tok, &req, &tok_out, &marks);
    const rendered_tools = decodeSyntheticTokens(tok_out[0..n], &text_buf);
    try std.testing.expect(std.mem.startsWith(u8, rendered_tools, "<|im_start|>system\n" ++ REASONING_LOW ++ "\n\n" ++ TOOL_HEADER));
    try std.testing.expect(std.mem.indexOf(u8, rendered_tools, "</IMPORTANT>\n\nBe concise.<|im_end|>\n") != null);
}
