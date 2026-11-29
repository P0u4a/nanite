const std = @import("std");
const common = @import("gguf_common");
const bonsai = @import("gguf.zig");

// Exact Ternary-Bonsai-2.5-27B (Qwen3.5/3.8) special token IDs from GGUF
pub const TOK_EOS_TEXT: u32 = 248044; // <|endoftext|>
pub const TOK_IM_START: u32 = 248045; // <|im_start|>
pub const TOK_IM_END: u32 = 248046; // <|im_end|>
pub const TOK_TOOL_CALL_OPEN: u32 = 248058; // <tool_call>
pub const TOK_TOOL_CALL_CLOSE: u32 = 248059; // </tool_call>
pub const TOK_TOOL_RESP_OPEN: u32 = 248066; // <tool_response>
pub const TOK_TOOL_RESP_CLOSE: u32 = 248067; // </tool_response>
pub const TOK_THINK_OPEN: u32 = 248068; // <think>
pub const TOK_THINK_CLOSE: u32 = 248069; // </think>

const N_VOCAB_NORMAL: usize = 248044;
const ANCHOR_STRIDE: usize = 64;
const N_ANCHORS: usize = (bonsai.N_VOCAB_MAX + ANCHOR_STRIDE - 1) / ANCHOR_STRIDE; // 3,880 anchors
const HASH_SLOTS: usize = 524288; // 2^19 * 4B = 2.0 MiB (47% load, 14-bit tag)
const MERGE_SLOTS: usize = 524288; // 2^19 slots for 247,587 BPE merges
const EMPTY_ID: u32 = 0x3FFFF;
const EMPTY_MERGE: u32 = 0xFFFFFFFF;

const SpecialEntry = struct {
    text: []const u8,
    id: u32,
};

pub const SPECIAL_TOKENS = [_]SpecialEntry{
    .{ .text = "<|endoftext|>", .id = TOK_EOS_TEXT },
    .{ .text = "<|im_start|>", .id = TOK_IM_START },
    .{ .text = "<|im_end|>", .id = TOK_IM_END },
    .{ .text = "<tool_call>", .id = TOK_TOOL_CALL_OPEN },
    .{ .text = "</tool_call>", .id = TOK_TOOL_CALL_CLOSE },
    .{ .text = "<tool_response>", .id = TOK_TOOL_RESP_OPEN },
    .{ .text = "</tool_response>", .id = TOK_TOOL_RESP_CLOSE },
    .{ .text = "<think>", .id = TOK_THINK_OPEN },
    .{ .text = "</think>", .id = TOK_THINK_CLOSE },
};

/// Nanite Zero-Copy 248K Qwen3.5/Bonsai BPE Tokenizer.
pub const Tokenizer = struct {
    gguf_buf: []const u8 = &.{},
    n_tokens: u32 = 0,
    cp_to_byte: [324]u8 = @splat(0),
    byte_to_tok: [256]u32 = @splat(EMPTY_ID),
    anchor_off: [N_ANCHORS]u32 = @splat(0),
    hash_slots: [HASH_SLOTS]u32 = @splat(EMPTY_ID),
    merge_keys: [MERGE_SLOTS]u64 = @splat(0xFFFFFFFFFFFFFFFF),
    merge_ranks: [MERGE_SLOTS]u32 = @splat(EMPTY_MERGE),
    has_merges: bool = false,

    pub fn initInPlace(self: *Tokenizer, gguf_buf: []const u8, hdr: *const bonsai.ParsedHeader) void {
        self.gguf_buf = gguf_buf;
        self.n_tokens = hdr.n_tokens;
        self.buildGpt2ByteMap();
        for (&self.byte_to_tok) |*slot| slot.* = EMPTY_ID;
        for (&self.hash_slots) |*slot| slot.* = EMPTY_ID;
        for (&self.merge_keys) |*k| k.* = 0xFFFFFFFFFFFFFFFF;
        for (&self.merge_ranks) |*r| r.* = EMPTY_MERGE;
        self.has_merges = hdr.n_merges > 0;

        var pos: usize = hdr.tokens_kv_off;
        var decoded_tmp: [256]u8 = undefined;
        const limit: usize = @min(@as(usize, hdr.n_tokens), bonsai.N_VOCAB_MAX);

        for (0..limit) |tid_usize| {
            if ((tid_usize & (ANCHOR_STRIDE - 1)) == 0) {
                self.anchor_off[tid_usize / ANCHOR_STRIDE] = @intCast(pos);
            }
            const raw_tok = common.readGgufStr(self.gguf_buf, &pos);
            if (tid_usize < N_VOCAB_NORMAL) {
                const dec_len = self.decodeGpt2Str(raw_tok, &decoded_tmp);
                const dec_bytes = decoded_tmp[0..dec_len];
                const tid: u32 = @intCast(tid_usize);
                if (dec_len == 1) {
                    self.byte_to_tok[dec_bytes[0]] = tid;
                }
                self.insertSlot(dec_bytes, tid);
            }
        }

        if (hdr.n_merges > 0 and hdr.merges_kv_off > 0) {
            var mpos: usize = hdr.merges_kv_off;
            var left_buf: [256]u8 = undefined;
            var right_buf: [256]u8 = undefined;
            for (0..hdr.n_merges) |rank_usize| {
                const merge_str = common.readGgufStr(self.gguf_buf, &mpos);
                const sp = std.mem.indexOfScalar(u8, merge_str, ' ') orelse continue;
                const left_raw = merge_str[0..sp];
                const right_raw = merge_str[sp + 1 ..];
                const l_len = self.decodeGpt2Str(left_raw, &left_buf);
                const r_len = self.decodeGpt2Str(right_raw, &right_buf);
                const l_id = self.lookupBytes(left_buf[0..l_len]) orelse continue;
                const r_id = self.lookupBytes(right_buf[0..r_len]) orelse continue;
                self.insertMerge(l_id, r_id, @intCast(rank_usize));
            }
        }
    }

    fn buildGpt2ByteMap(self: *Tokenizer) void {
        self.cp_to_byte = @splat(0);
        var handled: [256]bool = @splat(false);

        var b: usize = '!';
        while (b <= '~') : (b += 1) {
            self.cp_to_byte[b] = @intCast(b);
            handled[b] = true;
        }
        b = 0xA1;
        while (b <= 0xAC) : (b += 1) {
            self.cp_to_byte[b] = @intCast(b);
            handled[b] = true;
        }
        b = 0xAE;
        while (b <= 0xFF) : (b += 1) {
            self.cp_to_byte[b] = @intCast(b);
            handled[b] = true;
        }
        var extra: usize = 0;
        for (0..256) |byte_val| {
            if (!handled[byte_val]) {
                self.cp_to_byte[256 + extra] = @intCast(byte_val);
                extra += 1;
            }
        }
    }

    inline fn packSlot(tid: u32, tag14: u16) u32 {
        return (tid & 0x3FFFF) | (@as(u32, tag14 & 0x3FFF) << 18);
    }

    inline fn unpackTid(slot: u32) u32 {
        return slot & 0x3FFFF;
    }

    inline fn unpackTag(slot: u32) u16 {
        return @intCast((slot >> 18) & 0x3FFF);
    }

    fn insertSlot(self: *Tokenizer, dec_bytes: []const u8, tid: u32) void {
        const h = common.hashBytes(dec_bytes);
        const tag14: u16 = @intCast((h >> 50) & 0x3FFF);
        var idx: usize = @intCast(h & (HASH_SLOTS - 1));
        for (0..HASH_SLOTS) |_| {
            const cur = self.hash_slots[idx];
            if (unpackTid(cur) == EMPTY_ID) {
                self.hash_slots[idx] = packSlot(tid, tag14);
                return;
            }
            idx = (idx + 1) & (HASH_SLOTS - 1);
        }
    }

    fn insertMerge(self: *Tokenizer, left: u32, right: u32, rank: u32) void {
        const key: u64 = (@as(u64, left) << 20) | @as(u64, right);
        var idx: usize = @intCast(common.hashPair(left, right) & (MERGE_SLOTS - 1));
        for (0..MERGE_SLOTS) |_| {
            const cur = self.merge_keys[idx];
            if (cur == 0xFFFFFFFFFFFFFFFF) {
                self.merge_keys[idx] = key;
                self.merge_ranks[idx] = rank;
                return;
            }
            if (cur == key) return;
            idx = (idx + 1) & (MERGE_SLOTS - 1);
        }
    }

    fn lookupMergeRank(self: *const Tokenizer, left: u32, right: u32) u32 {
        const key: u64 = (@as(u64, left) << 20) | @as(u64, right);
        var idx: usize = @intCast(common.hashPair(left, right) & (MERGE_SLOTS - 1));
        for (0..MERGE_SLOTS) |_| {
            const cur = self.merge_keys[idx];
            if (cur == 0xFFFFFFFFFFFFFFFF) return EMPTY_MERGE;
            if (cur == key) return self.merge_ranks[idx];
            idx = (idx + 1) & (MERGE_SLOTS - 1);
        }
        return EMPTY_MERGE;
    }

    pub fn lookupBytes(self: *const Tokenizer, bytes: []const u8) ?u32 {
        if (bytes.len == 0) return null;
        if (bytes.len == 1) {
            const t = self.byte_to_tok[bytes[0]];
            return if (t != EMPTY_ID) t else null;
        }
        if (bytes.len > 256) return null;

        const h = common.hashBytes(bytes);
        const tag14: u16 = @intCast((h >> 50) & 0x3FFF);
        var idx: usize = @intCast(h & (HASH_SLOTS - 1));

        for (0..HASH_SLOTS) |_| {
            const cur = self.hash_slots[idx];
            const tid = unpackTid(cur);
            if (tid == EMPTY_ID) return null;
            if (unpackTag(cur) == tag14) {
                if (self.tokenMatchesBytes(tid, bytes)) return tid;
            }
            idx = (idx + 1) & (HASH_SLOTS - 1);
        }
        return null;
    }

    pub fn rawGpt2TokenSlice(self: *const Tokenizer, tid: u32) []const u8 {
        return common.readAnchoredToken(self.gguf_buf, &self.anchor_off, ANCHOR_STRIDE, tid);
    }

    fn tokenMatchesBytes(self: *const Tokenizer, tid: u32, target: []const u8) bool {
        const raw = self.rawGpt2TokenSlice(tid);
        if (raw.len < target.len or raw.len > target.len * 2) return false;
        var ri: usize = 0;
        var ti: usize = 0;
        while (ri < raw.len) {
            if (ti >= target.len) return false;
            const b0 = raw[ri];
            var cp: usize = b0;
            if (b0 < 0x80) {
                ri += 1;
            } else {
                if (ri + 1 >= raw.len) return false;
                cp = ((@as(usize, b0 & 0x1F)) << 6) | (@as(usize, raw[ri + 1] & 0x3F));
                ri += 2;
            }
            if (cp >= 324 or self.cp_to_byte[cp] != target[ti]) return false;
            ti += 1;
        }
        return ti == target.len;
    }

    pub fn decodeGpt2Str(self: *const Tokenizer, raw: []const u8, out: *[256]u8) usize {
        var ri: usize = 0;
        var oi: usize = 0;
        while (ri < raw.len and oi < 256) {
            const b0 = raw[ri];
            var cp: usize = b0;
            if (b0 < 0x80) {
                ri += 1;
            } else if (ri + 1 < raw.len) {
                cp = ((@as(usize, b0 & 0x1F)) << 6) | (@as(usize, raw[ri + 1] & 0x3F));
                ri += 2;
            } else {
                break;
            }
            out[oi] = if (cp < 324) self.cp_to_byte[cp] else '?';
            oi += 1;
        }
        return oi;
    }

    pub fn decodeTokenBytes(self: *const Tokenizer, tid: u32, out: *[256]u8) []const u8 {
        if (tid < N_VOCAB_NORMAL) {
            const raw = self.rawGpt2TokenSlice(tid);
            const n = self.decodeGpt2Str(raw, out);
            return out[0..n];
        }
        for (SPECIAL_TOKENS) |sp| {
            if (sp.id == tid) return sp.text;
        }
        if (tid < self.n_tokens) {
            return self.rawGpt2TokenSlice(tid);
        }
        return "";
    }

    pub fn encode(self: *const Tokenizer, text: []const u8, parse_special: bool, out: []u32, out_len: *usize) !void {
        var i: usize = 0;
        while (i < text.len) {
            if (parse_special) {
                if (std.mem.indexOfScalarPos(u8, text, i, '<')) |lt_pos| {
                    if (lt_pos > i) {
                        try self.encodePlain(text[i..lt_pos], out, out_len);
                        i = lt_pos;
                    }
                    var matched = false;
                    for (SPECIAL_TOKENS) |sp| {
                        if (std.mem.startsWith(u8, text[i..], sp.text)) {
                            if (out_len.* >= out.len) return error.PromptTooLong;
                            out[out_len.*] = sp.id;
                            out_len.* += 1;
                            i += sp.text.len;
                            matched = true;
                            break;
                        }
                    }
                    if (matched) continue;
                    const next_lt = std.mem.indexOfScalarPos(u8, text, i + 1, '<') orelse text.len;
                    try self.encodePlain(text[i..next_lt], out, out_len);
                    i = next_lt;
                    continue;
                }
            }
            try self.encodePlain(text[i..], out, out_len);
            break;
        }
    }

    fn encodePlain(self: *const Tokenizer, text: []const u8, out: []u32, out_len: *usize) !void {
        var i: usize = 0;
        while (i < text.len) {
            const piece_end = nextQwenPretokenEnd(text, i);
            try self.encodePiece(text[i..piece_end], out, out_len);
            i = piece_end;
        }
    }

    fn encodePiece(self: *const Tokenizer, piece: []const u8, out: []u32, out_len: *usize) !void {
        if (piece.len == 0) return;
        if (piece.len == 1) {
            if (out_len.* >= out.len) return error.PromptTooLong;
            out[out_len.*] = self.byte_to_tok[piece[0]];
            out_len.* += 1;
            return;
        }
        if (piece.len > 128) {
            var off: usize = 0;
            while (off < piece.len) {
                var end = @min(off + 128, piece.len);
                while (end > off and (piece[end - 1] & 0xC0) == 0x80) end -= 1;
                if (end == off) end = @min(off + 128, piece.len);
                try self.bpeMerge128(piece[off..end], out, out_len);
                off = end;
            }
            return;
        }
        try self.bpeMerge128(piece, out, out_len);
    }

    fn bpeMerge128(self: *const Tokenizer, piece: []const u8, out: []u32, out_len: *usize) !void {
        const n = piece.len;
        var starts: [129]u16 = undefined;
        var ends: [129]u16 = undefined;
        var ids: [129]u32 = undefined;
        var next_idx: [129]u16 = undefined;
        const NONE: u16 = 0xFFFF;

        for (0..n) |k| {
            starts[k] = @intCast(k);
            ends[k] = @intCast(k + 1);
            ids[k] = self.byte_to_tok[piece[k]];
            next_idx[k] = if (k + 1 < n) @intCast(k + 1) else NONE;
        }

        for (0..n) |_| {
            var best_rank: u32 = EMPTY_MERGE;
            var best_id: u32 = EMPTY_ID;
            var best_pos: u16 = NONE;

            var cur: u16 = 0;
            for (0..n) |_| {
                if (cur == NONE) break;
                const nxt = next_idx[cur];
                if (nxt == NONE) break;

                if (self.has_merges) {
                    const rank = self.lookupMergeRank(ids[cur], ids[nxt]);
                    if (rank < best_rank) {
                        const merged_slice = piece[starts[cur]..ends[nxt]];
                        if (self.lookupBytes(merged_slice)) |cand_id| {
                            best_rank = rank;
                            best_id = cand_id;
                            best_pos = cur;
                        }
                    }
                } else {
                    const merged_slice = piece[starts[cur]..ends[nxt]];
                    if (self.lookupBytes(merged_slice)) |cand_id| {
                        if (cand_id < best_rank) {
                            best_rank = cand_id;
                            best_id = cand_id;
                            best_pos = cur;
                        }
                    }
                }
                cur = nxt;
            }

            if (best_pos == NONE) break;
            const victim = next_idx[best_pos];
            ends[best_pos] = ends[victim];
            ids[best_pos] = best_id;
            next_idx[best_pos] = next_idx[victim];
        }

        var cur: u16 = 0;
        while (cur != NONE) : (cur = next_idx[cur]) {
            if (out_len.* >= out.len) return error.PromptTooLong;
            out[out_len.*] = ids[cur];
            out_len.* += 1;
        }
    }
};

/// Qwen2 / Qwen3.5 byte-level BPE pre-tokenizer splitter (single digit \p{N}).
fn nextQwenPretokenEnd(s: []const u8, start: usize) usize {
    const rem = s[start..];
    const c0 = rem[0];

    if (c0 == '\'' and rem.len >= 2) {
        const c1 = rem[1] | 0x20;
        if (rem.len >= 3) {
            const c2 = rem[2] | 0x20;
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                return start + 3;
            }
        }
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
            return start + 2;
        }
    }

    const cp0 = decodeUtf8Char(s, start);
    if (cp0.cat == .number) return start + cp0.len;

    if (cp0.cat == .letter) {
        var p = start + cp0.len;
        while (p < s.len) {
            const cpn = decodeUtf8Char(s, p);
            if (cpn.cat != .letter) break;
            p += cpn.len;
        }
        return p;
    }

    if (c0 != '\r' and c0 != '\n' and start + cp0.len < s.len) {
        const cp1 = decodeUtf8Char(s, start + cp0.len);
        if (cp1.cat == .letter) {
            var p = start + cp0.len + cp1.len;
            while (p < s.len) {
                const cpn = decodeUtf8Char(s, p);
                if (cpn.cat != .letter) break;
                p += cpn.len;
            }
            return p;
        }
    }

    if (cp0.cat == .other or (c0 == ' ' and start + 1 < s.len and decodeUtf8Char(s, start + 1).cat == .other)) {
        var p = if (c0 == ' ') start + 1 else start;
        while (p < s.len) {
            const cpn = decodeUtf8Char(s, p);
            if (cpn.cat != .other) break;
            p += cpn.len;
        }
        while (p < s.len and (s[p] == '\r' or s[p] == '\n')) : (p += 1) {}
        return p;
    }

    if (cp0.cat == .space) {
        var p = start;
        var last_ws_start = start;
        while (p < s.len) {
            if (s[p] == '\r' or s[p] == '\n') {
                p += 1;
                while (p < s.len and (s[p] == '\r' or s[p] == '\n')) : (p += 1) {}
                return p;
            }
            const cpn = decodeUtf8Char(s, p);
            if (cpn.cat != .space) break;
            last_ws_start = p;
            p += cpn.len;
        }
        if (p < s.len and last_ws_start > start) return last_ws_start;
        return p;
    }

    return start + cp0.len;
}

const CharCat = enum { letter, number, space, other };

fn decodeUtf8Char(s: []const u8, pos: usize) struct { len: usize, cat: CharCat } {
    const b0 = s[pos];
    if (b0 < 0x80) {
        const cat: CharCat = switch (b0) {
            'a'...'z', 'A'...'Z' => .letter,
            '0'...'9' => .number,
            ' ', '\t', '\n', '\r', 0x0B, 0x0C => .space,
            else => .other,
        };
        return .{ .len = 1, .cat = cat };
    }
    const seq_len: usize = if ((b0 & 0xE0) == 0xC0) 2 else if ((b0 & 0xF0) == 0xE0) 3 else if ((b0 & 0xF8) == 0xF0) 4 else 1;
    if (pos + seq_len > s.len) return .{ .len = 1, .cat = .other };
    const cp: u21 = switch (seq_len) {
        2 => (@as(u21, b0 & 0x1F) << 6) | @as(u21, s[pos + 1] & 0x3F),
        3 => (@as(u21, b0 & 0x0F) << 12) | (@as(u21, s[pos + 1] & 0x3F) << 6) | @as(u21, s[pos + 2] & 0x3F),
        4 => (@as(u21, b0 & 0x07) << 18) | (@as(u21, s[pos + 1] & 0x3F) << 12) | (@as(u21, s[pos + 2] & 0x3F) << 6) | @as(u21, s[pos + 3] & 0x3F),
        else => b0,
    };
    if (cp == 0xA0 or cp == 0x2000 or cp == 0x3000) return .{ .len = seq_len, .cat = .space };
    if ((cp >= 0x00C0 and cp <= 0x02AF and cp != 0x00D7 and cp != 0x00F7) or
        (cp >= 0x0370 and cp <= 0x1FFF) or
        (cp >= 0x3040 and cp <= 0xD7AF) or
        (cp >= 0xF900 and cp <= 0xFDFF) or
        (cp >= 0xFE70 and cp <= 0xFEFF) or
        (cp >= 0x20000 and cp <= 0x2FA1F))
    {
        return .{ .len = seq_len, .cat = .letter };
    }
    return .{ .len = seq_len, .cat = .other };
}
