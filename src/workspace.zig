const std = @import("std");
const c = std.c;

/// Anonymous, demand-paged scratch. No general-purpose allocator or retained pages.
pub const Workspace = struct {
    bytes: []align(16384) u8,

    pub fn open(len: usize) !Workspace {
        const ptr = c.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        if (ptr == c.MAP_FAILED) return error.WorkspaceUnavailable;
        const base: [*]align(16384) u8 = @ptrCast(@alignCast(ptr));
        return .{ .bytes = base[0..len] };
    }

    pub fn close(self: Workspace) void {
        _ = c.munmap(self.bytes.ptr, self.bytes.len);
    }

    pub fn take(comptime T: type, bytes: *[]u8, len: usize) []T {
        const padding = std.mem.alignForward(usize, @intFromPtr(bytes.ptr), @alignOf(T)) - @intFromPtr(bytes.ptr);
        const raw = bytes.*[padding..][0 .. len * @sizeOf(T)];
        bytes.* = bytes.*[padding + raw.len ..];
        const ptr: [*]T = @ptrCast(@alignCast(raw.ptr));
        return ptr[0..len];
    }
};
