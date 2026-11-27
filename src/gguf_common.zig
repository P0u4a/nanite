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
