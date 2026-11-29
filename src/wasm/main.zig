const std = @import("std");
const arch = @import("bonsai");
const bonsai = arch.gguf;
const tok_mod = arch.tokenizer;
const proto = arch.protocol;
const prefix_mod = @import("prefix");

// Static zero-allocator Nanite WASM slab (lives in .bss -> compact ~154 KiB .wasm binary).
const HEADER_BUF_CAP: usize = 16 * 1024 * 1024;
const TEXT_IO_CAP: usize = 512 * 1024;
const TOK_IO_CAP: usize = 131072;
const FRAME_IO_CAP: usize = 4096;

var g_header_buf: [HEADER_BUF_CAP]u8 = undefined;
var g_header_len: usize = 0;
var g_parsed: bonsai.ParsedHeader = undefined;
var g_tokenizer: tok_mod.Tokenizer = undefined;
var g_parser: proto.StreamParser = undefined;
var g_prefix: prefix_mod.Prefix = undefined;

var g_text_io: [TEXT_IO_CAP]u8 = undefined;
var g_tok_io: [TOK_IO_CAP]u32 = undefined;
var g_frame_io: [FRAME_IO_CAP]u8 = undefined;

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

export fn nanite_init_header(len: u32) i32 {
    if (len == 0 or len > HEADER_BUF_CAP) return -1;
    g_header_len = len;
    g_parsed.parse(g_header_buf[0..g_header_len]) catch return -2;
    g_tokenizer.initInPlace(g_header_buf[0..g_header_len], &g_parsed);
    g_prefix = .{};
    return 0;
}

export fn nanite_model_info_ptr() usize {
    return @intFromPtr(&g_parsed.info);
}

export fn nanite_model_info_size() usize {
    return @sizeOf(bonsai.ModelInfo);
}

export fn nanite_layers_ptr() usize {
    return @intFromPtr(&g_parsed.layers);
}

export fn nanite_layer_desc_size() usize {
    return @sizeOf(bonsai.LayerDesc);
}

export fn nanite_signs_ptr() usize {
    return @intFromPtr(&g_parsed.signs_f32);
}

export fn nanite_encode(text_len: u32, parse_special: u32) i32 {
    if (text_len > TEXT_IO_CAP) return -1;
    var out_len: usize = 0;
    g_tokenizer.encode(g_text_io[0..text_len], parse_special != 0, &g_tok_io, &out_len) catch return -2;
    return @intCast(out_len);
}

export fn nanite_decode_token(tid: u32) u32 {
    var tmp: [256]u8 = undefined;
    const bytes = g_tokenizer.decodeTokenBytes(tid, &tmp);
    @memcpy(g_text_io[0..bytes.len], bytes);
    return @intCast(bytes.len);
}

export fn nanite_parser_reset(start_in_think: u32) void {
    g_parser = proto.StreamParser.init(start_in_think != 0);
}

export fn nanite_parser_feed(tid: u32) u32 {
    var flen: usize = 0;
    const stop = g_parser.feedToken(&g_tokenizer, tid, &g_frame_io, &flen);
    return (@as(u32, if (stop) 0x80000000 else 0)) | @as(u32, @intCast(flen));
}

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
