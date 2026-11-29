const std = @import("std");
const c = std.c;

/// Always-on control-plane assertion (remains active in ReleaseSmall/ReleaseFast).
pub inline fn assert(ok: bool) void {
    if (!ok) {
        @branchHint(.cold);
        @panic("nanite assertion failed");
    }
}

pub inline fn scalarSize(vtype: u32) usize {
    return switch (vtype) {
        0, 1, 7 => 1,
        2, 3 => 2,
        4, 5, 6 => 4,
        10, 11, 12 => 8,
        else => 0,
    };
}

pub inline fn readLe(comptime T: type, buf: []const u8, off: usize) T {
    assert(off + @sizeOf(T) <= buf.len);
    return std.mem.readInt(T, buf[off..][0..@sizeOf(T)], .little);
}

pub inline fn readGgufStr(buf: []const u8, pos: *usize) []const u8 {
    assert(pos.* + 8 <= buf.len);
    const len: usize = @intCast(readLe(u64, buf, pos.*));
    const start = pos.* + 8;
    assert(start + len <= buf.len);
    pos.* = start + len;
    return buf[start .. start + len];
}

pub fn skipGgufVal(buf: []const u8, pos: *usize, vtype: u32) void {
    assert(pos.* <= buf.len);
    const sz = scalarSize(vtype);
    if (sz != 0) {
        assert(pos.* + sz <= buf.len);
        pos.* += sz;
        return;
    }
    if (vtype == 8) {
        _ = readGgufStr(buf, pos);
    } else if (vtype == 9) {
        const atype = readLe(u32, buf, pos.*);
        const alen: usize = @intCast(readLe(u64, buf, pos.* + 4));
        pos.* += 12;
        const asz = scalarSize(atype);
        if (asz != 0) {
            assert(pos.* + alen * asz <= buf.len);
            pos.* += alen * asz;
        } else {
            for (0..alen) |_| skipGgufVal(buf, pos, atype);
        }
    }
}

/// Fast Wyhash-inspired 64-bit mixer shared by zero-copy BPE tokenizers.
pub inline fn hashBytes(bytes: []const u8) u64 {
    var h: u64 = 0x9E3779B97F4A7C15 ^ (@as(u64, bytes.len) *% 0xBF58476D1CE4E5B9);
    var i: usize = 0;
    while (i + 4 <= bytes.len) : (i += 4) {
        const w: u64 = std.mem.readInt(u32, bytes[i..][0..4], .little);
        h = (h ^ w) *% 0x94D049BB133111EB;
        h ^= h >> 29;
    }
    while (i < bytes.len) : (i += 1) {
        h = (h ^ bytes[i]) *% 0x9E3779B97F4A7C15;
        h ^= h >> 31;
    }
    return h ^ (h >> 32);
}

/// Fast 64-bit mixer for (left_tid, right_tid) BPE merge pairs.
pub inline fn hashPair(a: u32, b: u32) u64 {
    var h: u64 = (@as(u64, a) << 32) | @as(u64, b);
    h ^= h >> 30;
    h *%= 0xbf58476d1ce4e5b9;
    h ^= h >> 27;
    h *%= 0x94d049bb133111eb;
    return h ^ (h >> 31);
}

/// Compute exact byte length of a GGUF tensor given its ggml_type and shape (ne0 * ne_rows).
pub fn ggmlTensorBytes(ggml_type: u32, ne0: u64, ne_rows: u64) !u64 {
    const block: u64, const size: u64 = switch (ggml_type) {
        0 => .{ 1, 4 }, // F32
        1 => .{ 1, 2 }, // F16
        2 => .{ 32, 18 }, // Q4_0
        3 => .{ 32, 20 }, // Q4_1
        8 => .{ 32, 34 }, // Q8_0
        14 => .{ 256, 210 }, // Q6_K
        30 => .{ 1, 2 }, // BF16
        34 => .{ 256, 54 }, // TQ1_0
        35 => .{ 256, 66 }, // TQ2_0
        42 => .{ 64, 18 }, // Q2_0
        142 => .{ 128, 34 }, // PQ2_0 (Prism ternary 2-bit g128)
        143 => .{ 128, 28 }, // PTQ1_0 (Prism ternary base-3 g128)
        else => return error.UnsupportedTensorType,
    };
    if (ne0 == 0 or ne_rows == 0 or ne0 % block != 0) return error.InvalidTensorShape;
    const n_blocks = std.math.mul(u64, ne0 / block, ne_rows) catch return error.InvalidTensorShape;
    return std.math.mul(u64, n_blocks, size) catch return error.InvalidTensorShape;
}

/// Walk from a stride-aligned GGUF token table anchor to read token `tid`'s raw bytes.
pub inline fn readAnchoredToken(
    gguf_buf: []const u8,
    anchors: []const u32,
    comptime stride: usize,
    tid: u32,
) []const u8 {
    comptime if ((stride & (stride - 1)) != 0) @compileError("stride must be power of two");
    var pos: usize = anchors[tid / stride];
    const rem: usize = tid & (stride - 1);
    for (0..rem) |_| {
        _ = readGgufStr(gguf_buf, &pos);
    }
    return readGgufStr(gguf_buf, &pos);
}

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
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn str(self: *Cursor) ![]const u8 {
        return self.take(try self.read(u64));
    }

    fn skip(self: *Cursor, t: u32) !void {
        const sz = scalarSize(t);
        if (sz != 0) {
            _ = try self.take(sz);
        } else if (t == 8) {
            _ = try self.str();
        } else if (t == 9) {
            const elem = try self.read(u32);
            const count = try self.read(u64);
            const bytes = scalarSize(elem);
            if (bytes != 0) {
                if (count > (self.buf.len - self.pos) / bytes) return error.TruncatedGguf;
                _ = try self.take(count * bytes);
            } else if (elem == 8 and count <= 1_048_576) {
                for (0..count) |_| _ = try self.str();
            } else return error.UnsupportedGgufMetadata;
        } else return error.UnsupportedGgufMetadata;
    }
};

/// The Metal pipelines are compiled for a checkpoint layout, not generic GGUF.
/// Fingerprint the ordered name/shape/type directory (not the offsets or weights)
/// and check each tensor's byte extent before any CPU or GPU consumer can read it.
pub fn validateLayout(buf: []const u8, comptime arch: []const u8, comptime context: u32, comptime vocab: u32, comptime layout: []const u8) !void {
    var c0 = Cursor{ .buf = buf };
    if (!std.mem.eql(u8, try c0.take(4), "GGUF")) return error.InvalidGgufMagic;
    const version = try c0.read(u32);
    if (version < 2 or version > 3) return error.UnsupportedGgufVersion;
    const n_tensors = try c0.read(u64);
    const n_meta = try c0.read(u64);
    if (n_tensors == 0 or n_tensors > 1024 or n_meta > 4096) return error.UnsupportedModelLayout;
    var found_arch = false;
    var found_context = false;
    var found_vocab = false;
    var found_swa = false;
    var found_kv = false;
    var found_shared = !std.mem.eql(u8, arch, "gemma4");
    for (0..n_meta) |_| {
        const key = try c0.str();
        const ty = try c0.read(u32);
        if (std.mem.eql(u8, key, "general.architecture")) {
            if (found_arch or ty != 8 or !std.mem.eql(u8, try c0.str(), arch)) return error.UnsupportedModelArchitecture;
            found_arch = true;
        } else if (std.mem.eql(u8, key, arch ++ ".context_length")) {
            if (found_context or ty != 4 or try c0.read(u32) != context) return error.UnsupportedContextLength;
            found_context = true;
        } else if (std.mem.eql(u8, key, "general.alignment")) {
            if (ty != 4 or try c0.read(u32) != 32) return error.UnsupportedGgufAlignment;
        } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens")) {
            if (found_vocab or ty != 9 or try c0.read(u32) != 8 or try c0.read(u64) != vocab) return error.UnsupportedTokenizer;
            for (0..vocab) |_| _ = try c0.str();
            found_vocab = true;
        } else if (std.mem.eql(u8, key, arch ++ ".attention.shared_kv_layers")) {
            if (found_shared or (ty != 4 and ty != 5) or try c0.read(u32) != 18) return error.UnsupportedModelLayout;
            found_shared = true;
        } else if (std.mem.eql(u8, key, arch ++ ".attention.sliding_window_pattern")) {
            const gemma = comptime std.mem.eql(u8, arch, "gemma4");
            const n: usize = if (gemma) 42 else 24;
            if (found_swa or ty != 9 or try c0.read(u32) != 7 or try c0.read(u64) != n) return error.UnsupportedModelLayout;
            for (try c0.take(n), 0..) |v, i| {
                const swa = if (gemma) i % 6 != 5 else i >= 4 and i <= 20 and i % 4 == 0;
                if (v != @intFromBool(swa)) return error.UnsupportedModelLayout;
            }
            found_swa = true;
        } else if (std.mem.eql(u8, key, arch ++ ".attention.head_count_kv")) {
            if (found_kv) return error.UnsupportedModelLayout;
            if (comptime std.mem.eql(u8, arch, "gemma4")) {
                if (ty != 4 or try c0.read(u32) != 2) return error.UnsupportedModelLayout;
            } else {
                if (ty != 9) return error.UnsupportedModelLayout;
                const elem = try c0.read(u32);
                if ((elem != 4 and elem != 5) or try c0.read(u64) != 24) return error.UnsupportedModelLayout;
                for (0..24) |i| {
                    if (try c0.read(u32) != (if (i >= 2 and i % 2 == 0) @as(u32, 4) else 0)) return error.UnsupportedModelLayout;
                }
            }
            found_kv = true;
        } else if (std.mem.eql(u8, key, arch ++ ".attention.layer_norm_rms_epsilon") or
            std.mem.eql(u8, key, arch ++ ".rope.freq_base") or std.mem.eql(u8, key, arch ++ ".rope.freq_base_swa") or
            std.mem.eql(u8, key, arch ++ ".final_logit_softcapping"))
        {
            if (ty != 6) return error.UnsupportedGgufMetadata;
            const v: f32 = @bitCast(try c0.read(u32));
            if (!std.math.isFinite(v) or v <= 0) return error.UnsupportedGgufMetadata;
        } else try c0.skip(ty);
    }
    if (!(found_arch and found_context and found_vocab and found_swa and found_kv and found_shared)) return error.MissingModelMetadata;
    if (c0.pos > 64 * 1024 * 1024) return error.UnsupportedGgufMetadata;

    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var end: u64 = 0;
    for (0..n_tensors) |_| {
        const start = c0.pos;
        _ = try c0.str();
        const nd = try c0.read(u32);
        if (nd == 0 or nd > 4) return error.UnsupportedModelLayout;
        const row = try c0.read(u64);
        var rows: u64 = 1;
        for (1..nd) |_| rows = std.math.mul(u64, rows, try c0.read(u64)) catch return error.UnsupportedModelLayout;
        const ty = try c0.read(u32);
        hash.update(buf[start..c0.pos]);
        const block: u64, const size: u64 = switch (ty) {
            0 => .{ 1, 4 }, // F32
            1 => .{ 1, 2 }, // F16
            2 => .{ 32, 18 }, // Q4_0
            14 => .{ 256, 210 }, // Q6_K
            else => return error.UnsupportedTensorType,
        };
        if (row == 0 or rows == 0 or row % block != 0) return error.UnsupportedModelLayout;
        const n_blocks = std.math.mul(u64, row / block, rows) catch return error.UnsupportedModelLayout;
        const bytes = std.math.mul(u64, n_blocks, size) catch return error.UnsupportedModelLayout;
        const off = try c0.read(u64);
        if (off < end or off % 32 != 0) return error.InvalidTensorOffset;
        end = std.math.add(u64, off, bytes) catch return error.InvalidTensorOffset;
    }
    const data_start = std.mem.alignForward(usize, c0.pos, 32);
    if (data_start > buf.len or end > buf.len - data_start) return error.TruncatedGguf;
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(hash.finalResult(), .lower), layout)) return error.UnsupportedModelLayout;
}

/// Resolve a GGUF file inside the local Hugging Face Hub cache (`~/.cache/huggingface/hub/...`).
pub fn resolveHfSnapshot(
    out_buf: *[512]u8,
    repo_dir: []const u8,
    filename: []const u8,
) ?[*:0]const u8 {
    const home_ptr = c.getenv("HOME") orelse return null;
    const home = std.mem.span(home_ptr);
    var dir_buf: [384]u8 = undefined;
    const dir_slice = std.fmt.bufPrint(
        &dir_buf,
        "{s}/.cache/huggingface/hub/{s}/snapshots",
        .{ home, repo_dir },
    ) catch return null;
    if (dir_slice.len + 1 >= dir_buf.len) return null;
    dir_buf[dir_slice.len] = 0;

    const dirp = c.opendir(@ptrCast(&dir_buf)) orelse return null;
    defer _ = c.closedir(dirp);

    const max_entries: usize = 4096;
    for (0..max_entries) |_| {
        const ent = c.readdir(dirp) orelse break;
        const name_c: [*:0]const u8 = @ptrCast(&ent.name);
        const name = std.mem.span(name_c);
        if (name.len == 0 or name[0] == '.') continue;
        const full = std.fmt.bufPrint(
            out_buf[0 .. out_buf.len - 1],
            "{s}/{s}/{s}",
            .{ dir_slice, name, filename },
        ) catch continue;
        out_buf[full.len] = 0;
        const test_fd = c.open(@ptrCast(out_buf), .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
        if (test_fd >= 0) {
            _ = c.close(test_fd);
            return @ptrCast(out_buf);
        }
    }
    return null;
}
