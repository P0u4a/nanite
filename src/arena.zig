const std = @import("std");

pub const Region = struct {
    bytes: usize,
    alignment: usize = 16,
    /// Inclusive stages. Buffers used by the same dispatch (even one read / one write) must overlap in time.
    first: u8 = 0,
    last: u8 = 255,
    floor: usize = 0, // optional address constraint, e.g. a bank boundary
};

pub fn Plan(comptime n: usize) type {
    return struct { offsets: [n]usize, bytes: usize };
}

/// Stable first-fit in declaration order, with explicit lifetimes. The inputs
/// describe regions, not Metal operations: synchronization/aliasing must agree
/// with the dispatch schedule. Nothing from the planner runs at inference time.
pub fn plan(comptime regions: []const Region, comptime alignment: usize) Plan(regions.len) {
    return comptime result: {
        var result: Plan(regions.len) = .{ .offsets = undefined, .bytes = 0 };
        for (regions, 0..) |r, i| {
            if (r.bytes == 0 or r.first > r.last) @compileError("invalid arena region");
            var offset = std.mem.alignForward(usize, r.floor, r.alignment);
            while (true) {
                for (regions[0..i], 0..) |other, j| {
                    const start = result.offsets[j];
                    if (r.first <= other.last and other.first <= r.last and
                        offset < start + other.bytes and start < offset + r.bytes)
                    {
                        offset = std.mem.alignForward(usize, start + other.bytes, r.alignment);
                        break;
                    }
                } else break;
            }
            result.offsets[i] = offset;
            result.bytes = @max(result.bytes, offset + r.bytes);
        }
        result.bytes = std.mem.alignForward(usize, result.bytes, alignment);
        break :result result;
    };
}

pub fn control(comptime kernel_bytes: usize, comptime layers: usize, comptime chunks: usize, comptime chunk_bytes: usize, comptime layer_alignment: usize, comptime page: usize) Plan(3) {
    return plan(&.{
        .{ .bytes = kernel_bytes },
        .{ .bytes = layers * 16, .alignment = layer_alignment },
        .{ .bytes = 2 * chunks * chunk_bytes, .floor = std.mem.alignForward(usize, kernel_bytes, layer_alignment) + 16 * layers },
    }, page);
}

pub const candidate_bytes = 256 * 64 * 8;
pub const eph_token_slot = 256 * @sizeOf(u32);
pub const eph_header = plan(&.{.{ .bytes = 2 * eph_token_slot }}, 4096).bytes;

pub fn msl(comptime constants: anytype) []const u8 {
    return comptime generated: {
        var source: []const u8 = "";
        for (@typeInfo(@TypeOf(constants)).@"struct".field_names) |field| {
            source = source ++ std.fmt.comptimePrint("#define {s} {d}ul\n", .{ field, @field(constants, field) });
        }
        break :generated source;
    };
}

test "stable aligned offsets, reuse only across disjoint stages" {
    const regions = &[_]Region{
        .{ .bytes = 100, .alignment = 64 },
        .{ .bytes = 70, .alignment = 32, .first = 0, .last = 2 },
        .{ .bytes = 48, .alignment = 32, .first = 2, .last = 2 },
        .{ .bytes = 120, .alignment = 64, .first = 3, .last = 4 },
    };
    const p = comptime plan(regions, 64);
    try std.testing.expectEqualSlices(usize, &.{ 0, 128, 224, 128 }, &p.offsets);
    try std.testing.expectEqual(@as(usize, 320), p.bytes);
    try std.testing.expectEqualStrings("#define A 320ul\n#define B 128ul\n", msl(.{ .A = p.bytes, .B = p.offsets[3] }));
}
