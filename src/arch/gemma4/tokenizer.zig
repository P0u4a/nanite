const std = @import("std");
const gguf = @import("gguf.zig");
const wire = @import("wire");

const assert = gguf.assert;
pub const Utf8StreamBuffer = wire.Utf8StreamBuffer;

// Exact Gemma 4 control & user-defined token IDs from GGUF
pub const TOK_PAD: u32 = 0;
pub const TOK_EOS: u32 = 1; // <eos>
pub const TOK_BOS: u32 = 2; // <bos>
pub const TOK_UNK: u32 = 3; // <unk>
pub const TOK_MASK: u32 = 4;
pub const TOK_TOOL_OPEN: u32 = 46; // <|tool>
pub const TOK_TOOL_CLOSE: u32 = 47; // <tool|>
pub const TOK_TOOL_CALL_OPEN: u32 = 48; // <|tool_call>
pub const TOK_TOOL_CALL_CLOSE: u32 = 49; // <tool_call|>
pub const TOK_TOOL_RESP_OPEN: u32 = 50; // <|tool_response>
pub const TOK_TOOL_RESP_CLOSE: u32 = 51; // <tool_response|>
pub const TOK_QUOTE: u32 = 52; // <|"|>
pub const TOK_THINK: u32 = 98; // <|think|>
pub const TOK_CHANNEL_OPEN: u32 = 100; // <|channel>
pub const TOK_CHANNEL_CLOSE: u32 = 101; // <channel|>
pub const TOK_TURN_OPEN: u32 = 105; // <|turn>
pub const TOK_TURN_END: u32 = 106; // <turn|>
pub const TOK_NL: u32 = 107; // \n
pub const TOK_BYTE_BASE: u32 = 238; // <0x00> .. <0xFF> -> 238..493

const ANCHOR_STRIDE: usize = 64;
const N_ANCHORS: usize = gguf.N_VOCAB_TOTAL / ANCHOR_STRIDE; // 4,096 * 4 B = 16.0 KiB
// 278,528 slots packed as 2 x 20-bit (18-bit tid + 2-bit tag) per 5 bytes = 680.0 KiB.
const HASH_SLOTS: usize = 278_528;
const EMPTY_ID: u32 = 0x3FFFF; // 262143 (<unused...>)
const BPE_NONE: u16 = 0xFFFF;

comptime {
    if ((HASH_SLOTS & 1) != 0) @compileError("HASH_SLOTS must be even for 2-per-5B packing");
    if (HASH_SLOTS <= gguf.N_VOCAB_TOTAL) @compileError("HASH_SLOTS must exceed vocab size");
}

const SpecialEntry = struct {
    text: []const u8,
    id: u32,
};

const SPECIAL_TOKENS = [_]SpecialEntry{
    .{ .text = "<bos>", .id = TOK_BOS },
    .{ .text = "<eos>", .id = TOK_EOS },
    .{ .text = "<|turn>", .id = TOK_TURN_OPEN },
    .{ .text = "<turn|>", .id = TOK_TURN_END },
    .{ .text = "<|think|>", .id = TOK_THINK },
    .{ .text = "<|channel>", .id = TOK_CHANNEL_OPEN },
    .{ .text = "<channel|>", .id = TOK_CHANNEL_CLOSE },
    .{ .text = "<|tool>", .id = TOK_TOOL_OPEN },
    .{ .text = "<tool|>", .id = TOK_TOOL_CLOSE },
    .{ .text = "<|tool_call>", .id = TOK_TOOL_CALL_OPEN },
    .{ .text = "<tool_call|>", .id = TOK_TOOL_CALL_CLOSE },
    .{ .text = "<|tool_response>", .id = TOK_TOOL_RESP_OPEN },
    .{ .text = "<tool_response|>", .id = TOK_TOOL_RESP_CLOSE },
    .{ .text = "<|\"|>", .id = TOK_QUOTE },
};

const BpeWork = struct {
    starts: [768]u16 = undefined,
    ends: [768]u16 = undefined,
    ids: [768]u32 = undefined,
    next_idx: [768]u16 = undefined,
    n_syms: usize = 0,
};

/// Zero-Copy 262K Gemma 4 SentencePiece BPE Tokenizer (~696.5 KiB BSS).
/// Token strings remain in the mmap'd GGUF; 2 slots pack into 5 bytes (18b tid + 2b tag).
pub const Tokenizer = struct {
    gguf_buf: []const u8,
    ascii_to_tok: [128]u32,
    space_tok: u32,
    anchor_off: [N_ANCHORS]u32,
    hash_pairs: [HASH_SLOTS / 2][5]u8,

    pub fn initInPlace(self: *Tokenizer, model: *const gguf.MappedModel) void {
        assert(model.file_size > 0);
        assert(model.tokens_kv_off > 0);
        self.initInPlaceSlice(model.mmap_ptr[0..model.file_size], model.tokens_kv_off, model.n_tokens);
    }

    pub fn initInPlaceSlice(self: *Tokenizer, gguf_buf: []const u8, tokens_kv_off: usize, n_tokens: u32) void {
        assert(gguf_buf.len > 0);
        assert(tokens_kv_off > 0);
        self.gguf_buf = gguf_buf;
        for (&self.ascii_to_tok) |*slot| slot.* = EMPTY_ID;
        self.space_tok = EMPTY_ID;
        @memset(std.mem.asBytes(&self.hash_pairs), 0xFF); // tid == EMPTY_ID

        var pos: usize = tokens_kv_off;
        const n_toks: usize = @min(@as(usize, n_tokens), gguf.N_VOCAB_TOTAL);

        for (0..n_toks) |tid_usize| {
            if ((tid_usize & (ANCHOR_STRIDE - 1)) == 0) {
                self.anchor_off[tid_usize / ANCHOR_STRIDE] = @intCast(pos);
            }
            const raw_tok = gguf.readGgufStr(self.gguf_buf, &pos);
            const tid: u32 = @intCast(tid_usize);

            if (tid < TOK_NL) continue;
            if (tid >= TOK_BYTE_BASE and tid < TOK_BYTE_BASE + 256) continue;
            if (tid == EMPTY_ID) continue;
            if (raw_tok.len >= 7 and std.mem.startsWith(u8, raw_tok, "<unused")) continue;

            if (raw_tok.len == 1 and raw_tok[0] < 128) {
                self.ascii_to_tok[raw_tok[0]] = tid;
            } else if (isSpSpace(raw_tok)) {
                self.space_tok = tid;
            }
            self.insertSlot(raw_tok, tid);
        }
        assert(self.space_tok != EMPTY_ID);
    }

    inline fn isSpSpace(bytes: []const u8) bool {
        return bytes.len == 3 and bytes[0] == 0xE2 and bytes[1] == 0x96 and bytes[2] == 0x81;
    }

    inline fn getSlot(self: *const Tokenizer, idx: usize) struct { tid: u32, tag2: u8 } {
        const p = &self.hash_pairs[idx >> 1];
        if ((idx & 1) == 0) {
            const v: u32 =
                @as(u32, p[0]) | (@as(u32, p[1]) << 8) | ((@as(u32, p[2]) & 0x0F) << 16);
            return .{ .tid = v & 0x3FFFF, .tag2 = @intCast((v >> 18) & 0x3) };
        } else {
            const v: u32 =
                (@as(u32, p[2]) >> 4) | (@as(u32, p[3]) << 4) | (@as(u32, p[4]) << 12);
            return .{ .tid = v & 0x3FFFF, .tag2 = @intCast((v >> 18) & 0x3) };
        }
    }

    inline fn setSlot(self: *Tokenizer, idx: usize, tid: u32, tag2: u8) void {
        const v: u32 = (tid & 0x3FFFF) | (@as(u32, tag2 & 0x3) << 18);
        const p = &self.hash_pairs[idx >> 1];
        if ((idx & 1) == 0) {
            p[0] = @intCast(v & 0xFF);
            p[1] = @intCast((v >> 8) & 0xFF);
            p[2] = (p[2] & 0xF0) | @as(u8, @intCast((v >> 16) & 0x0F));
        } else {
            p[2] = (p[2] & 0x0F) | @as(u8, @intCast((v & 0x0F) << 4));
            p[3] = @intCast((v >> 4) & 0xFF);
            p[4] = @intCast((v >> 12) & 0xFF);
        }
    }

    inline fn fastSlotIndex(h: u64) usize {
        const lo32: u64 = @as(u32, @truncate(h));
        return @intCast((lo32 * @as(u64, HASH_SLOTS)) >> 32);
    }

    fn insertSlot(self: *Tokenizer, raw_bytes: []const u8, tid: u32) void {
        const h = gguf.hashBytes(raw_bytes);
        const tag2: u8 = @intCast((h >> 62) & 0x3);
        var idx = fastSlotIndex(h);
        for (0..HASH_SLOTS) |_| {
            const cur = self.getSlot(idx);
            if (cur.tid == EMPTY_ID) {
                self.setSlot(idx, tid, tag2);
                return;
            }
            idx += 1;
            if (idx == HASH_SLOTS) idx = 0;
        }
        @panic("gemma4 tokenizer hash table full");
    }

    pub fn lookupSpBytes(self: *const Tokenizer, bytes: []const u8) ?u32 {
        if (bytes.len == 0 or bytes.len > 96) return null;
        if (bytes.len == 1 and bytes[0] < 128) {
            const t = self.ascii_to_tok[bytes[0]];
            return if (t != EMPTY_ID) t else null;
        }
        if (isSpSpace(bytes)) {
            return if (self.space_tok != EMPTY_ID) self.space_tok else null;
        }

        const h = gguf.hashBytes(bytes);
        const tag2: u8 = @intCast((h >> 62) & 0x3);
        var idx = fastSlotIndex(h);
        for (0..HASH_SLOTS) |_| {
            const cur = self.getSlot(idx);
            if (cur.tid == EMPTY_ID) return null;
            if (cur.tag2 == tag2) {
                if (std.mem.eql(u8, self.rawTokenSlice(cur.tid), bytes)) return cur.tid;
            }
            idx += 1;
            if (idx == HASH_SLOTS) idx = 0;
        }
        return null;
    }

    pub fn rawTokenSlice(self: *const Tokenizer, tid: u32) []const u8 {
        assert(tid < gguf.N_VOCAB_TOTAL);
        return gguf.readAnchoredToken(self.gguf_buf, &self.anchor_off, ANCHOR_STRIDE, tid);
    }

    pub fn decodeTokenBytes(self: *const Tokenizer, tid: u32, out: *[256]u8) []const u8 {
        assert(tid < gguf.N_VOCAB_TOTAL);
        if (tid >= TOK_BYTE_BASE and tid < TOK_BYTE_BASE + 256) {
            out[0] = @intCast(tid - TOK_BYTE_BASE);
            return out[0..1];
        }
        if (tid < TOK_NL) {
            for (SPECIAL_TOKENS) |sp| {
                if (sp.id == tid) return sp.text;
            }
            return "";
        }
        const raw = self.rawTokenSlice(tid);
        var ri: usize = 0;
        var oi: usize = 0;
        while (ri < raw.len and oi < 256) {
            // Convert SentencePiece U+2581 (`▁`) back to ASCII space.
            if (ri + 2 < raw.len and isSpSpace(raw[ri .. ri + 3])) {
                out[oi] = ' ';
                oi += 1;
                ri += 3;
            } else {
                out[oi] = raw[ri];
                oi += 1;
                ri += 1;
            }
        }
        return out[0..oi];
    }

    /// Encode UTF-8 text into `out[out_len..]` using Gemma 4 SentencePiece BPE.
    pub fn encode(
        self: *const Tokenizer,
        text: []const u8,
        parse_special: bool,
        out: []u32,
        out_len: *usize,
    ) !void {
        assert(out_len.* <= out.len);
        var i: usize = 0;
        while (i < text.len) {
            if (parse_special) {
                if (std.mem.indexOfScalarPos(u8, text, i, '<')) |lt_pos| {
                    if (lt_pos > i) {
                        try self.encodePlain(text[i..lt_pos], out, out_len);
                        i = lt_pos;
                    }
                    if (try self.matchSpecial(text[i..], out, out_len)) |adv| {
                        i += adv;
                        continue;
                    }
                    const next_lt =
                        std.mem.indexOfScalarPos(u8, text, i + 1, '<') orelse text.len;
                    try self.encodePlain(text[i..next_lt], out, out_len);
                    i = next_lt;
                    continue;
                }
            }
            try self.encodePlain(text[i..], out, out_len);
            break;
        }
    }

    fn matchSpecial(
        _: *const Tokenizer,
        tail: []const u8,
        out: []u32,
        out_len: *usize,
    ) !?usize {
        for (SPECIAL_TOKENS) |sp| {
            if (std.mem.startsWith(u8, tail, sp.text)) {
                if (out_len.* >= out.len) return error.PromptTooLong;
                out[out_len.*] = sp.id;
                out_len.* += 1;
                return sp.text.len;
            }
        }
        return null;
    }

    fn encodePlain(
        self: *const Tokenizer,
        text: []const u8,
        out: []u32,
        out_len: *usize,
    ) !void {
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            if (text[i] == '\n') {
                while (i < text.len and text[i] == '\n') : (i += 1) {}
            } else {
                while (i < text.len and text[i] != '\n') : (i += 1) {}
            }
            try self.encodeSegment(text[start..i], out, out_len);
        }
    }

    fn encodeSegment(
        self: *const Tokenizer,
        seg: []const u8,
        out: []u32,
        out_len: *usize,
    ) !void {
        var pos: usize = 0;
        while (pos < seg.len) {
            var end = @min(pos + 256, seg.len);
            if (end < seg.len) {
                var sp = end;
                while (sp > pos + 64 and seg[sp] != ' ') : (sp -= 1) {}
                if (seg[sp] == ' ') {
                    end = sp;
                } else {
                    while (end > pos and (seg[end] & 0xC0) == 0x80) : (end -= 1) {}
                    if (end == pos) end = @min(pos + 256, seg.len);
                }
            }
            try self.encodeSpChunk(seg[pos..end], out, out_len);
            pos = end;
        }
    }

    /// Normalize `' '` -> `▁` into a stack buffer and run zero-allocation in-place BPE.
    fn encodeSpChunk(
        self: *const Tokenizer,
        chunk: []const u8,
        out: []u32,
        out_len: *usize,
    ) !void {
        if (chunk.len == 0) return;

        var norm: [768]u8 = undefined;
        const piece = normalizeSpChunk(chunk, &norm);
        if (self.lookupSpBytes(piece)) |whole_id| {
            if (out_len.* >= out.len) return error.PromptTooLong;
            out[out_len.*] = whole_id;
            out_len.* += 1;
            return;
        }

        var work: BpeWork = .{};
        self.initUtf8Symbols(piece, &work);
        if (work.n_syms == 0) return;
        self.runBpeMerges(piece, &work);

        var cur: u16 = 0;
        for (0..work.n_syms) |_| {
            if (cur == BPE_NONE) break;
            if (out_len.* >= out.len) return error.PromptTooLong;
            out[out_len.*] = work.ids[cur];
            out_len.* += 1;
            cur = work.next_idx[cur];
        }
    }

    fn initUtf8Symbols(self: *const Tokenizer, piece: []const u8, work: *BpeWork) void {
        var p: usize = 0;
        var n_syms: usize = 0;
        while (p < piece.len) {
            const b0 = piece[p];
            var clen: usize = if (b0 < 0x80)
                1
            else if ((b0 & 0xE0) == 0xC0)
                2
            else if ((b0 & 0xF0) == 0xE0)
                3
            else if ((b0 & 0xF8) == 0xF0)
                4
            else
                1;
            if (p + clen > piece.len) clen = 1;

            if (self.lookupSpBytes(piece[p .. p + clen])) |cid| {
                work.starts[n_syms] = @intCast(p);
                work.ends[n_syms] = @intCast(p + clen);
                work.ids[n_syms] = cid;
                n_syms += 1;
                p += clen;
            } else {
                for (piece[p .. p + clen]) |raw_b| {
                    work.starts[n_syms] = @intCast(p);
                    work.ends[n_syms] = @intCast(p + 1);
                    work.ids[n_syms] = TOK_BYTE_BASE + raw_b;
                    n_syms += 1;
                    p += 1;
                }
            }
        }
        for (0..n_syms) |k| {
            work.next_idx[k] = if (k + 1 < n_syms) @intCast(k + 1) else BPE_NONE;
        }
        work.n_syms = n_syms;
    }

    fn runBpeMerges(self: *const Tokenizer, piece: []const u8, work: *BpeWork) void {
        // Each merge strictly decreases the active symbol count by 1 (max n_syms - 1 merges).
        for (0..work.n_syms) |_| {
            var best_rank: u32 = EMPTY_ID;
            var best_pos: u16 = BPE_NONE;

            var cur: u16 = 0;
            for (0..work.n_syms) |_| {
                if (cur == BPE_NONE) break;
                const nxt = work.next_idx[cur];
                if (nxt == BPE_NONE) break;
                const merged = piece[work.starts[cur]..work.ends[nxt]];
                if (self.lookupSpBytes(merged)) |cand_id| {
                    if (cand_id < best_rank) {
                        best_rank = cand_id;
                        best_pos = cur;
                    }
                }
                cur = nxt;
            }

            if (best_pos == BPE_NONE) break;
            const victim = work.next_idx[best_pos];
            work.ends[best_pos] = work.ends[victim];
            work.ids[best_pos] = best_rank;
            work.next_idx[best_pos] = work.next_idx[victim];
        }
    }
};

fn normalizeSpChunk(chunk: []const u8, norm: *[768]u8) []const u8 {
    var norm_len: usize = 0;
    for (chunk) |b| {
        if (b == ' ') {
            if (norm_len + 3 > norm.len) break;
            norm[norm_len] = 0xE2;
            norm[norm_len + 1] = 0x96;
            norm[norm_len + 2] = 0x81;
            norm_len += 3;
        } else {
            if (norm_len + 1 > norm.len) break;
            norm[norm_len] = b;
            norm_len += 1;
        }
    }
    return norm[0..norm_len];
}
