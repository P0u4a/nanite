const std = @import("std");
const wire = @import("wire");
const tok_mod = @import("tokenizer.zig");

/// Streaming Zero-Allocation Bonsai 2.5 (Qwen3.5/3.8) <think> & <tool_call> parser.
/// Uses Nanite's shared `wire.FrameKind`, `wire.validName`, and `wire.Utf8StreamBuffer`.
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
    active_param: bool = false,
    completed: bool = false,

    pub fn init(start_in_think: bool) StreamParser {
        return .{
            .state = if (start_in_think) .think else .text,
        };
    }

    pub fn isEos(tid: u32) bool {
        return tid == tok_mod.TOK_IM_END or tid == tok_mod.TOK_EOS_TEXT;
    }

    /// Appends emitted NNT1 frames into `frame_out` as `[kind:u8, pad:u8, len:u16 LE, payload[len]]`.
    pub fn feedToken(
        self: *StreamParser,
        tok: *const tok_mod.Tokenizer,
        tid: u32,
        frame_out: []u8,
        frame_len: *usize,
    ) bool {
        if (isEos(tid)) {
            self.flushParamTail(frame_out, frame_len);
            self.utf8_buf.reset();
            return true;
        }

        switch (tid) {
            tok_mod.TOK_THINK_OPEN => {
                self.utf8_buf.reset();
                self.state = .think;
                return false;
            },
            tok_mod.TOK_THINK_CLOSE => {
                self.utf8_buf.reset();
                self.state = .after_think_ws;
                return false;
            },
            tok_mod.TOK_TOOL_CALL_OPEN => {
                self.utf8_buf.reset();
                self.state = .tool_body;
                self.tag_len = 0;
                self.in_tag = false;
                self.active_call = true;
                return false;
            },
            tok_mod.TOK_TOOL_CALL_CLOSE => {
                self.flushParamTail(frame_out, frame_len);
                if (self.active_param) {
                    emitFrame(frame_out, frame_len, .tool_param_end, "");
                    self.active_param = false;
                }
                if (self.active_call) {
                    emitFrame(frame_out, frame_len, .tool_call_end, "");
                    self.active_call = false;
                    self.completed = true;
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

        self.feedBytes(bytes, frame_out, frame_len);
        return false;
    }

    pub fn feedBytes(self: *StreamParser, bytes: []const u8, frame_out: []u8, frame_len: *usize) void {
        var i: usize = 0;
        while (i < bytes.len) {
            switch (self.state) {
                .think => {
                    emitFrame(frame_out, frame_len, .think_delta, bytes[i..]);
                    return;
                },
                .after_think_ws => {
                    while (i < bytes.len and (bytes[i] == '\n' or bytes[i] == '\r')) : (i += 1) {}
                    if (i < bytes.len) self.state = .text;
                },
                .text => {
                    emitFrame(frame_out, frame_len, .text_delta, bytes[i..]);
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
                                    emitFrame(frame_out, frame_len, .tool_call_start, fn_name);
                                }
                            } else if (std.mem.startsWith(u8, tag, "parameter=")) {
                                const p_name = tag["parameter=".len..];
                                if (wire.validName(p_name)) {
                                    emitFrame(frame_out, frame_len, .tool_param_start, p_name);
                                    self.active_param = true;
                                    self.strip_lead_nl = true;
                                    self.tail_len = 0;
                                    self.state = .tool_param_val;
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
                            emitFrame(frame_out, frame_len, .tool_param_delta, self.tail_buf[0..prefix_len]);
                        }
                        emitFrame(frame_out, frame_len, .tool_param_end, "");
                        self.active_param = false;
                        self.tail_len = 0;
                        self.state = .tool_body;
                    } else if (self.tail_len > 14) {
                        const flush_n = self.tail_len - 13;
                        emitFrame(frame_out, frame_len, .tool_param_delta, self.tail_buf[0..flush_n]);
                        std.mem.copyForwards(u8, self.tail_buf[0..13], self.tail_buf[flush_n..self.tail_len]);
                        self.tail_len = 13;
                    }
                },
            }
        }
    }

    fn flushParamTail(self: *StreamParser, frame_out: []u8, frame_len: *usize) void {
        if (self.state == .tool_param_val and self.tail_len > 0) {
            emitFrame(frame_out, frame_len, .tool_param_delta, self.tail_buf[0..self.tail_len]);
            self.tail_len = 0;
        }
    }

    fn emitFrame(out: []u8, out_len: *usize, kind: wire.FrameKind, payload: []const u8) void {
        if (out_len.* + 4 + payload.len > out.len) return;
        const p = out_len.*;
        out[p] = @intFromEnum(kind);
        out[p + 1] = 0;
        std.mem.writeInt(u16, out[p + 2 ..][0..2], @intCast(payload.len), .little);
        if (payload.len > 0) {
            @memcpy(out[p + 4 .. p + 4 + payload.len], payload);
        }
        out_len.* = p + 4 + payload.len;
    }
};

test "Bonsai StreamParser handles think and tool_call XML across chunk splits" {
    var parser = StreamParser.init(true);
    var out: [1024]u8 = undefined;
    var flen: usize = 0;

    parser.feedBytes("thinking step", &out, &flen);
    try std.testing.expectEqual(@intFromEnum(wire.FrameKind.think_delta), out[0]);

    var dummy_tok: tok_mod.Tokenizer = .{};
    _ = parser.feedToken(&dummy_tok, tok_mod.TOK_THINK_CLOSE, &out, &flen);
    parser.feedBytes("\n\nHello", &out, &flen);

    _ = parser.feedToken(&dummy_tok, tok_mod.TOK_TOOL_CALL_OPEN, &out, &flen);
    parser.feedBytes("\n<func", &out, &flen);
    parser.feedBytes("tion=bash>\n<parameter=command>\npython3 -c 'print(42)'\n</para", &out, &flen);
    parser.feedBytes("meter>\n</function>\n", &out, &flen);
    _ = parser.feedToken(&dummy_tok, tok_mod.TOK_TOOL_CALL_CLOSE, &out, &flen);
    try std.testing.expect(parser.completed);
}
