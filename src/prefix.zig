const std = @import("std");

/// Compact content index for one live KV sequence. Fully verified blocks use a
/// 128-bit BLAKE3 digest; the last two blocks retain exact token IDs. The index
/// does not grow with the configured context or charge token IDs to KV memory.
pub const Prefix = struct {
    pub const block = 256;
    const ring_len = 2 * block;
    pub const max_context: u32 = 262144;
    const Digest = [16]u8;

    digests: [max_context / block]Digest = undefined,
    tail: [ring_len]u32 = undefined,
    len: u32 = 0,

    pub fn record(self: *Prefix, pos: u32, token: u32) void {
        std.debug.assert(pos == self.len and pos < max_context);
        self.tail[pos % ring_len] = token;
        self.len = pos + 1;
        if (self.len % block == 0) {
            const start = (self.len - block) % ring_len;
            self.digests[pos / block] = digest(self.tail[start..][0..block]);
        }
    }

    pub fn match(self: *const Prefix, prompt: []const u32) u32 {
        const limit = @min(self.len, prompt.len - 1); // recompute last prompt token for logits
        const earliest_exact = self.len -| ring_len;
        var n: u32 = 0;
        while (n + block <= limit and n < earliest_exact) : (n += block) {
            if (!std.mem.eql(u8, &self.digests[n / block], &digest(prompt[n..][0..block]))) return n;
        }
        while (n < limit and n >= earliest_exact and prompt[n] == self.tail[n % ring_len]) : (n += 1) {}
        return n;
    }

    pub fn checkpoint(self: *const Prefix) Digest {
        const start = (self.len / block * block) % ring_len;
        return digest(self.tail[start..][0 .. self.len % block]);
    }

    pub fn matchCheckpoint(prompt: []const u32, matched: u32, pos: u32, hash: Digest) bool {
        if (pos <= matched) return true;
        const start = pos / block * block;
        return start <= matched and pos < prompt.len and std.mem.eql(u8, &hash, &digest(prompt[start..pos]));
    }

    pub fn rewind(self: *Prefix, matched: u32, prompt: []const u32) void {
        self.len = matched;
        for (matched -| ring_len..matched) |i| self.tail[i % ring_len] = prompt[i];
    }

    pub fn recent(self: *const Prefix, out: []u32) u32 {
        const n = @min(self.len, out.len);
        for (0..n) |i| out[i] = self.tail[(self.len - n + i) % ring_len];
        return @intCast(n);
    }

    pub fn matchFull(prompt: []const u32, pos: u32, block_digests: []const Digest, tail_digest: Digest) bool {
        if (pos == 0 or pos >= prompt.len) return false;
        const full_blocks: usize = pos / block;
        if (full_blocks > block_digests.len) return false;
        for (0..full_blocks) |bi| {
            if (!std.mem.eql(u8, &block_digests[bi], &digest(prompt[bi * block ..][0..block]))) return false;
        }
        const rem = pos % block;
        if (rem > 0) {
            if (!std.mem.eql(u8, &tail_digest, &digest(prompt[full_blocks * block ..][0..rem]))) return false;
        }
        return true;
    }

    pub fn restoreFrom(self: *Prefix, prompt: []const u32, pos: u32, block_digests: []const Digest) void {
        const full_blocks: usize = pos / block;
        if (full_blocks > 0) @memcpy(self.digests[0..full_blocks], block_digests[0..full_blocks]);
        self.len = pos;
        for (pos -| ring_len..pos) |i| self.tail[i % ring_len] = prompt[i];
    }

    pub fn digest(tokens: []const u32) Digest {
        var out: Digest = undefined;
        std.crypto.hash.Blake3.hash(std.mem.sliceAsBytes(tokens), &out, .{});
        return out;
    }
};

test "long shared prefix, checkpoint, rewind and recent tokens" {
    var history: Prefix = .{};
    var prompt: [5000]u32 = undefined;
    var saved: [16]u8 = undefined;
    for (&prompt, 0..) |*t, i| {
        t.* = @intCast(i);
        history.record(@intCast(i), t.*);
        if (i == 3349) saved = history.checkpoint();
    }
    try std.testing.expectEqual(@as(u32, 4999), history.match(&prompt));
    prompt[3350] = 17;
    const matched = history.match(&prompt);
    try std.testing.expectEqual(@as(u32, 3328), matched);
    try std.testing.expect(Prefix.matchCheckpoint(&prompt, matched, 3350, saved));
    prompt[3349] = 17;
    try std.testing.expect(!Prefix.matchCheckpoint(&prompt, matched, 3350, saved));
    history.rewind(3350, &prompt);
    history.record(3350, 42);
    var recent: [3]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 3), history.recent(&recent));
    try std.testing.expectEqualSlices(u32, &.{ 3348, 17, 42 }, &recent);
}
