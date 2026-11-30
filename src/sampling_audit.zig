const std = @import("std");

pub const Pair = extern struct { val: f32, id: u32 };
pub const Result = struct {
    matched: u32,
    shadowed_in_old: u32,
    sampled_in_topk: bool,
    max_logit_diff: f32,
};

/// Independent brute-force Q6_K CPU reference. This is a diagnostics path only.
pub fn compare(
    comptime dim: usize,
    emb: [*]const u8,
    vocab: usize,
    sx: *const [dim]f16,
    candidates: []const Pair,
    k: usize,
    selected: u32,
    softcap: f32,
    penalty: f32,
    recent: []const u32,
) Result {
    var gpu: [64]Pair = @splat(.{ .val = -1e30, .id = 0 });
    var cpu: [64]Pair = @splat(.{ .val = -1e30, .id = 0 });
    for (candidates) |p| insert(&gpu, k, p);
    var x: [dim]f32 = undefined;
    for (sx, &x) |a, *b| b.* = @floatCast(a);
    for (0..vocab) |vid| {
        var acc = dot(dim, emb + vid * (dim / 256 * 210), &x);
        if (softcap > 0) acc = softcap * std.math.tanh(acc / softcap);
        if (penalty != 1.0 and std.mem.indexOfScalar(u32, recent, @intCast(vid)) != null) {
            acc = if (acc > 0) acc / penalty else acc * penalty;
        }
        insert(&cpu, k, .{ .val = acc, .id = @intCast(vid) });
    }
    var result: Result = .{ .matched = 0, .shadowed_in_old = 0, .sampled_in_topk = false, .max_logit_diff = 0 };
    for (cpu[0..k], 0..) |p, i| {
        if (p.id == selected) result.sampled_in_topk = true;
        for (gpu[0..k]) |g| {
            if (p.id != g.id) continue;
            result.matched += 1;
            result.max_logit_diff = @max(result.max_logit_diff, @abs(p.val - g.val));
            break;
        }
        for (cpu[0..i]) |earlier| {
            if ((p.id >> 2) & 1023 != (earlier.id >> 2) & 1023) continue;
            result.shadowed_in_old += 1;
            break;
        }
    }
    return result;
}

fn insert(top: *[64]Pair, k: usize, pair: Pair) void {
    if (!(pair.val > top[k - 1].val)) return;
    var i = k - 1;
    while (i > 0 and pair.val > top[i - 1].val) : (i -= 1) top[i] = top[i - 1];
    top[i] = pair;
}

fn dot(comptime dim: usize, row: [*]const u8, x: *const [dim]f32) f32 {
    var acc: f32 = 0;
    for (0..dim / 256) |sb| {
        const blk = row + sb * 210;
        const scales: [*]const i8 = @ptrCast(blk + 192);
        const bits = std.mem.readInt(u16, blk[208..210], .little);
        const d: f32 = @floatCast(@as(f16, @bitCast(bits)));
        var sum: f32 = 0;
        for (0..2) |half| {
            const low = blk + 64 * half;
            const high = blk + 128 + 32 * half;
            for (0..4) |group| {
                const hi_shift: u3 = @intCast(2 * group);
                const lo_shift: u3 = if (group >= 2) 4 else 0;
                const lo_off = group % 2 * 32;
                for (0..32) |l| {
                    const q = ((low[lo_off + l] >> lo_shift) & 15) | (((high[l] >> hi_shift) & 3) << 4);
                    const scale = scales[8 * half + 2 * group + l / 16];
                    sum += @as(f32, @floatFromInt(@as(i32, q) - 32)) *
                        @as(f32, @floatFromInt(scale)) * x[256 * sb + 128 * half + 32 * group + l];
                }
            }
        }
        acc += d * sum;
    }
    return acc;
}

/// Independent brute-force PQ2_0 / PTQ1_0 / Q2_0 CPU reference for Ternary-Bonsai diagnostics.
pub fn compareTernary(
    comptime dim: usize,
    weights: [*]const u8,
    ggml_type: u32,
    vocab: usize,
    sx: *const [dim]f16,
    candidates: []const Pair,
    k: usize,
    selected: u32,
    penalty: f32,
    recent: []const u32,
) Result {
    var gpu: [64]Pair = @splat(.{ .val = -1e30, .id = 0 });
    var cpu: [64]Pair = @splat(.{ .val = -1e30, .id = 0 });
    for (candidates) |p| insert(&gpu, k, p);
    var x: [dim]f32 = undefined;
    for (sx, &x) |a, *b| b.* = @floatCast(a);

    const row_bytes: usize = switch (ggml_type) {
        142 => (dim / 128) * 34, // PQ2_0
        143 => (dim / 128) * 28, // PTQ1_0
        42 => (dim / 64) * 18, // Q2_0
        else => unreachable,
    };

    for (0..vocab) |vid| {
        const row = weights + vid * row_bytes;
        var acc: f32 = switch (ggml_type) {
            142 => dotQ2(dim, 128, row, &x),
            42 => dotQ2(dim, 64, row, &x),
            143 => dotPtq1(dim, row, &x),
            else => unreachable,
        };
        if (penalty != 1.0 and std.mem.indexOfScalar(u32, recent, @intCast(vid)) != null) {
            acc = if (acc > 0) acc / penalty else acc * penalty;
        }
        insert(&cpu, k, .{ .val = acc, .id = @intCast(vid) });
    }

    var result: Result = .{ .matched = 0, .shadowed_in_old = 0, .sampled_in_topk = false, .max_logit_diff = 0 };
    for (cpu[0..k], 0..) |p, i| {
        if (p.id == selected) result.sampled_in_topk = true;
        for (gpu[0..k]) |g| {
            if (p.id != g.id) continue;
            result.matched += 1;
            result.max_logit_diff = @max(result.max_logit_diff, @abs(p.val - g.val));
            break;
        }
        for (cpu[0..i]) |earlier| {
            if ((p.id >> 2) & 1023 != (earlier.id >> 2) & 1023) continue;
            result.shadowed_in_old += 1;
            break;
        }
    }
    return result;
}

fn dotQ2(comptime dim: usize, comptime blk_k: usize, row: [*]const u8, x: *const [dim]f32) f32 {
    const blk_bytes = 2 + blk_k / 4;
    var acc: f32 = 0;
    for (0..dim / blk_k) |b| {
        const blk = row + b * blk_bytes;
        const d_bits = std.mem.readInt(u16, blk[0..2], .little);
        const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
        var sum: f32 = 0;
        for (0..blk_k / 4) |bi| {
            const byte = blk[2 + bi];
            const base = b * blk_k + bi * 4;
            sum += @as(f32, @floatFromInt(@as(i32, byte & 3) - 1)) * x[base + 0];
            sum += @as(f32, @floatFromInt(@as(i32, (byte >> 2) & 3) - 1)) * x[base + 1];
            sum += @as(f32, @floatFromInt(@as(i32, (byte >> 4) & 3) - 1)) * x[base + 2];
            sum += @as(f32, @floatFromInt(@as(i32, (byte >> 6) & 3) - 1)) * x[base + 3];
        }
        acc += d * sum;
    }
    return acc;
}

fn dotPtq1(comptime dim: usize, row: [*]const u8, x: *const [dim]f32) f32 {
    var acc: f32 = 0;
    for (0..dim / 128) |b| {
        const blk = row + b * 28;
        const d_bits = std.mem.readInt(u16, blk[26..28], .little);
        const d: f32 = @floatCast(@as(f16, @bitCast(d_bits)));
        const base = b * 128;
        var sum: f32 = 0;
        for (0..16) |m| {
            var bv: u32 = blk[m];
            for (0..5) |n| {
                const q = bv * 3;
                sum += @as(f32, @floatFromInt(@as(i32, @intCast(q >> 8)) - 1)) * x[base + n * 16 + m];
                bv = q & 255;
            }
        }
        for (0..8) |m| {
            var bv: u32 = blk[16 + m];
            for (0..5) |n| {
                const q = bv * 3;
                sum += @as(f32, @floatFromInt(@as(i32, @intCast(q >> 8)) - 1)) * x[base + 80 + n * 8 + m];
                bv = q & 255;
            }
        }
        for (0..2) |h| {
            var bv: u32 = blk[24 + h];
            for (0..4) |n| {
                const q = bv * 3;
                sum += @as(f32, @floatFromInt(@as(i32, @intCast(q >> 8)) - 1)) * x[base + 120 + n * 2 + h];
                bv = q & 255;
            }
        }
        acc += d * sum;
    }
    return acc;
}
