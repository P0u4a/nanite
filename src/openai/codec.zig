//! Pure OpenAI Chat Completions JSON <-> NNT1 wire payload codec and SSE/JSON formatters.

const std = @import("std");
const wire = @import("wire");
const Io = std.Io;
const json = std.json;
const Allocator = std.mem.Allocator;

pub const TypeMask = packed struct(u8) {
    string: bool = false,
    integer: bool = false,
    number: bool = false,
    boolean: bool = false,
    array: bool = false,
    object: bool = false,
    null_ty: bool = false,
    _pad: u1 = 0,

    pub fn isStrictString(self: TypeMask) bool {
        return self.string and !(self.integer or self.number or self.boolean or self.array or self.object);
    }

    pub fn hasNonString(self: TypeMask) bool {
        return self.integer or self.number or self.boolean or self.array or self.object;
    }
};

pub const ToolMeta = struct {
    orig_name: []const u8,
    sanitized_name: []const u8,
    param_types: std.StringHashMapUnmanaged(TypeMask) = .empty,
};

pub const BuiltRequest = struct {
    payload: []u8,
    tools: []ToolMeta,
};

pub const CompletedToolCall = struct {
    id: []const u8,
    name: []const u8,
    arguments_json: []const u8,
};

pub const ParamEntry = struct {
    key: []const u8,
    val: []const u8,
    quoted: bool,
};

pub const ChunkMeta = struct {
    id: []const u8,
    created: i64,
    model: []const u8,
};

// ============================================================================
// OpenAI JSON -> NNT1 Binary Payload Encoder
// ============================================================================

pub fn buildNnt1Payload(arena: Allocator, root: json.ObjectMap) !BuiltRequest {
    var tools_meta: std.ArrayList(ToolMeta) = .empty;
    var tools_wire: std.ArrayList([]const u8) = .empty;

    if (root.get("tools")) |tv| {
        if (tv == .array) {
            for (tv.array.items) |item| {
                if (item != .object) continue;
                const fn_obj = blk: {
                    if (item.object.get("function")) |fv| {
                        if (fv == .object) break :blk fv.object;
                    }
                    break :blk item.object;
                };
                const orig_name = getString(fn_obj, "name") orelse continue;
                if (orig_name.len == 0) continue;
                const sname = try sanitizeName(arena, orig_name, "tool");
                const desc = truncateUtf8(getString(fn_obj, "description") orelse "", 65535);

                var meta: ToolMeta = .{
                    .orig_name = orig_name,
                    .sanitized_name = sname,
                };

                const schema_bytes = blk: {
                    if (fn_obj.get("parameters")) |pv| {
                        if (pv == .object) {
                            try extractParamTypes(arena, pv.object, &meta.param_types);
                            var sout: Io.Writer.Allocating = .init(arena);
                            try json.Stringify.value(pv, .{}, &sout.writer);
                            break :blk sout.written();
                        } else if (pv == .string and std.mem.trim(u8, pv.string, " \t\r\n").len > 0) {
                            break :blk pv.string;
                        }
                    }
                    break :blk "{\"type\":\"object\",\"properties\":{}}";
                };

                try tools_meta.append(arena, meta);

                var tb: std.ArrayList(u8) = .empty;
                try appendInt(u16, arena, &tb, @intCast(sname.len));
                try appendInt(u16, arena, &tb, @intCast(desc.len));
                try appendInt(u32, arena, &tb, @intCast(schema_bytes.len));
                try tb.appendSlice(arena, sname);
                try tb.appendSlice(arena, desc);
                try tb.appendSlice(arena, schema_bytes);
                try tools_wire.append(arena, tb.items);
            }
        }
    }

    var msgs_wire: std.ArrayList([]const u8) = .empty;
    var global_tc_count: u16 = 0;
    var pending_id_to_ref: std.StringHashMapUnmanaged(u16) = .empty;
    var pending_refs_order: std.ArrayList(u16) = .empty;
    var seen_refs: std.AutoHashMapUnmanaged(u16, void) = .empty;

    const msgs_arr = blk: {
        if (root.get("messages")) |mv| {
            if (mv == .array) break :blk mv.array.items;
        }
        break :blk &[_]json.Value{};
    };

    for (msgs_arr) |mv| {
        if (mv != .object) continue;
        const m = mv.object;
        const role_str = getString(m, "role") orelse "user";
        const content_str = try extractContent(arena, m.get("content"));
        const thinking_str = getString(m, "reasoning_content") orelse getString(m, "reasoning") orelse "";

        if (std.mem.eql(u8, role_str, "tool")) {
            const tc_id = getString(m, "tool_call_id") orelse "";
            var ref_opt: ?u16 = pending_id_to_ref.get(tc_id);
            if (ref_opt == null) {
                for (pending_refs_order.items) |cand| {
                    if (!seen_refs.contains(cand)) {
                        ref_opt = cand;
                        break;
                    }
                }
            }
            if (ref_opt == null or seen_refs.contains(ref_opt.?)) {
                try flushMissingToolResults(arena, &msgs_wire, &pending_id_to_ref, &pending_refs_order, &seen_refs);
                const fallback = try std.fmt.allocPrint(arena, "[Tool result]: {s}", .{content_str});
                try appendSimpleMsg(arena, &msgs_wire, .user, 0, fallback, "");
            } else {
                try seen_refs.put(arena, ref_opt.?, {});
                try appendSimpleMsg(arena, &msgs_wire, .tool, ref_opt.?, content_str, "");
            }
            continue;
        }

        try flushMissingToolResults(arena, &msgs_wire, &pending_id_to_ref, &pending_refs_order, &seen_refs);

        if (std.mem.eql(u8, role_str, "system") or std.mem.eql(u8, role_str, "developer")) {
            try appendSimpleMsg(arena, &msgs_wire, .system, 0, content_str, "");
        } else if (std.mem.eql(u8, role_str, "user")) {
            try appendSimpleMsg(arena, &msgs_wire, .user, 0, content_str, "");
        } else if (std.mem.eql(u8, role_str, "assistant")) {
            var tc_blobs: std.ArrayList([]const u8) = .empty;
            if (m.get("tool_calls")) |tcv| {
                if (tcv == .array) {
                    const limit = @min(tcv.array.items.len, 255);
                    for (tcv.array.items[0..limit]) |tc_item| {
                        if (tc_item != .object) continue;
                        const fn_obj = blk: {
                            if (tc_item.object.get("function")) |fv| {
                                if (fv == .object) break :blk fv.object;
                            }
                            continue;
                        };
                        const fn_name = try sanitizeName(arena, getString(fn_obj, "name") orelse "tool", "tool");
                        var param_pairs: std.ArrayList(struct { k: []const u8, v: []const u8 }) = .empty;

                        if (fn_obj.get("arguments")) |av| {
                            const args_map: ?json.ObjectMap = switch (av) {
                                .object => |o| o,
                                .string => |s| blk: {
                                    const trimmed = std.mem.trim(u8, s, " \t\r\n");
                                    if (trimmed.len == 0) break :blk null;
                                    const parsed_args = json.parseFromSlice(json.Value, arena, trimmed, .{}) catch break :blk null;
                                    break :blk if (parsed_args.value == .object) parsed_args.value.object else null;
                                },
                                else => null,
                            };
                            if (args_map) |am| {
                                var ait = am.iterator();
                                while (ait.next()) |entry| {
                                    const sk = try sanitizeName(arena, entry.key_ptr.*, "arg");
                                    const sv = switch (entry.value_ptr.*) {
                                        .string => |str| str,
                                        else => |other| blk: {
                                            var vout: Io.Writer.Allocating = .init(arena);
                                            try json.Stringify.value(other, .{}, &vout.writer);
                                            break :blk vout.written();
                                        },
                                    };
                                    try param_pairs.append(arena, .{ .k = sk, .v = sv });
                                }
                            }
                        }

                        var tcb: std.ArrayList(u8) = .empty;
                        try appendInt(u16, arena, &tcb, @intCast(fn_name.len));
                        try appendInt(u16, arena, &tcb, @intCast(param_pairs.items.len));
                        try tcb.appendSlice(arena, fn_name);
                        for (param_pairs.items) |pp| {
                            try appendInt(u16, arena, &tcb, @intCast(pp.k.len));
                            try appendInt(u32, arena, &tcb, @intCast(pp.v.len));
                            try tcb.appendSlice(arena, pp.k);
                            try tcb.appendSlice(arena, pp.v);
                        }
                        try tc_blobs.append(arena, tcb.items);

                        global_tc_count += 1;
                        const tc_id = getString(tc_item.object, "id") orelse
                            try std.fmt.allocPrint(arena, "call_{d}", .{global_tc_count});
                        try pending_id_to_ref.put(arena, tc_id, global_tc_count);
                        try pending_refs_order.append(arena, global_tc_count);
                    }
                }
            }

            var mb: std.ArrayList(u8) = .empty;
            try mb.append(arena, @intFromEnum(wire.Role.assistant));
            try mb.append(arena, @intCast(tc_blobs.items.len));
            try appendInt(u16, arena, &mb, 0);
            try appendInt(u32, arena, &mb, @intCast(content_str.len));
            try appendInt(u32, arena, &mb, @intCast(thinking_str.len));
            try mb.appendSlice(arena, content_str);
            try mb.appendSlice(arena, thinking_str);
            for (tc_blobs.items) |blob| try mb.appendSlice(arena, blob);
            try msgs_wire.append(arena, mb.items);
        } else {
            try appendSimpleMsg(arena, &msgs_wire, .user, 0, content_str, "");
        }
    }

    try flushMissingToolResults(arena, &msgs_wire, &pending_id_to_ref, &pending_refs_order, &seen_refs);

    var payload: std.ArrayList(u8) = .empty;
    try appendInt(u16, arena, &payload, @intCast(tools_wire.items.len));
    try appendInt(u16, arena, &payload, @intCast(msgs_wire.items.len));
    for (tools_wire.items) |tb| try payload.appendSlice(arena, tb);
    for (msgs_wire.items) |mb| try payload.appendSlice(arena, mb);

    return .{
        .payload = payload.items,
        .tools = tools_meta.items,
    };
}

// ============================================================================
// OpenAI JSON & SSE Response Formatters
// ============================================================================

pub fn formatToolArgsJson(
    arena: Allocator,
    tools: []const ToolMeta,
    sanitized_name: []const u8,
    params: []const ParamEntry,
) !struct { orig_name: []const u8, args_json: []u8 } {
    const meta = findToolMeta(tools, sanitized_name);
    const orig_name = if (meta) |m| m.orig_name else sanitized_name;

    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    for (params) |kv| {
        try jw.objectField(kv.key);
        const expected: TypeMask = if (meta) |m| m.param_types.get(kv.key) orelse .{} else .{};
        try writeCoercedParam(&jw, arena, kv.val, kv.quoted, expected);
    }
    try jw.endObject();
    return .{ .orig_name = orig_name, .args_json = try arena.dupe(u8, out.written()) };
}

fn beginChunk(jw: *json.Stringify, meta: ChunkMeta) !void {
    try jw.beginObject();
    try jw.objectField("id");
    try jw.write(meta.id);
    try jw.objectField("object");
    try jw.write("chat.completion.chunk");
    try jw.objectField("created");
    try jw.write(meta.created);
    try jw.objectField("model");
    try jw.write(meta.model);
    try jw.objectField("choices");
    try jw.beginArray();
}

pub fn formatSseTextDelta(
    arena: Allocator,
    meta: ChunkMeta,
    sent_role: *bool,
    field: []const u8,
    text: []const u8,
) ![]const u8 {
    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try beginChunk(&jw, meta);
    try jw.beginObject();
    try jw.objectField("index");
    try jw.write(0);
    try jw.objectField("delta");
    try jw.beginObject();
    if (!sent_role.*) {
        try jw.objectField("role");
        try jw.write("assistant");
        sent_role.* = true;
    }
    try jw.objectField(field);
    try jw.write(text);
    try jw.endObject();
    try jw.objectField("finish_reason");
    try jw.write(null);
    try jw.endObject();
    try jw.endArray();
    try jw.endObject();
    return out.written();
}

pub fn formatSseToolCallDelta(
    arena: Allocator,
    meta: ChunkMeta,
    sent_role: *bool,
    tc_index: usize,
    tc: CompletedToolCall,
) ![]const u8 {
    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try beginChunk(&jw, meta);
    try jw.beginObject();
    try jw.objectField("index");
    try jw.write(0);
    try jw.objectField("delta");
    try jw.beginObject();
    if (!sent_role.*) {
        try jw.objectField("role");
        try jw.write("assistant");
        sent_role.* = true;
    }
    try jw.objectField("tool_calls");
    try jw.beginArray();
    try jw.beginObject();
    try jw.objectField("index");
    try jw.write(tc_index);
    try jw.objectField("id");
    try jw.write(tc.id);
    try jw.objectField("type");
    try jw.write("function");
    try jw.objectField("function");
    try jw.beginObject();
    try jw.objectField("name");
    try jw.write(tc.name);
    try jw.objectField("arguments");
    try jw.write(tc.arguments_json);
    try jw.endObject();
    try jw.endObject();
    try jw.endArray();
    try jw.endObject();
    try jw.objectField("finish_reason");
    try jw.write(null);
    try jw.endObject();
    try jw.endArray();
    try jw.endObject();
    return out.written();
}

pub fn formatSseFinish(arena: Allocator, meta: ChunkMeta, finish_reason: []const u8) ![]const u8 {
    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try beginChunk(&jw, meta);
    try jw.beginObject();
    try jw.objectField("index");
    try jw.write(0);
    try jw.objectField("delta");
    try jw.beginObject();
    try jw.endObject();
    try jw.objectField("finish_reason");
    try jw.write(finish_reason);
    try jw.endObject();
    try jw.endArray();
    try jw.endObject();
    return out.written();
}

pub fn formatSseUsage(arena: Allocator, meta: ChunkMeta, stats: wire.DoneStats) ![]const u8 {
    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try beginChunk(&jw, meta);
    try jw.endArray();
    try jw.objectField("usage");
    try writeUsageObject(&jw, stats);
    try jw.endObject();
    return out.written();
}

pub fn formatCompletionJson(
    arena: Allocator,
    meta: ChunkMeta,
    text: []const u8,
    thinking: []const u8,
    calls: []const CompletedToolCall,
    finish_reason: []const u8,
    stats: wire.DoneStats,
) ![]const u8 {
    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    try jw.objectField("id");
    try jw.write(meta.id);
    try jw.objectField("object");
    try jw.write("chat.completion");
    try jw.objectField("created");
    try jw.write(meta.created);
    try jw.objectField("model");
    try jw.write(meta.model);
    try jw.objectField("choices");
    try jw.beginArray();
    try jw.beginObject();
    try jw.objectField("index");
    try jw.write(0);
    try jw.objectField("message");
    try jw.beginObject();
    try jw.objectField("role");
    try jw.write("assistant");
    try jw.objectField("content");
    if (text.len > 0) {
        try jw.write(text);
    } else if (calls.len > 0) {
        try jw.write(null);
    } else {
        try jw.write("");
    }
    if (thinking.len > 0) {
        try jw.objectField("reasoning_content");
        try jw.write(thinking);
    }
    if (calls.len > 0) {
        try jw.objectField("tool_calls");
        try jw.beginArray();
        for (calls) |tc| {
            try jw.beginObject();
            try jw.objectField("id");
            try jw.write(tc.id);
            try jw.objectField("type");
            try jw.write("function");
            try jw.objectField("function");
            try jw.beginObject();
            try jw.objectField("name");
            try jw.write(tc.name);
            try jw.objectField("arguments");
            try jw.write(tc.arguments_json);
            try jw.endObject();
            try jw.endObject();
        }
        try jw.endArray();
    }
    try jw.endObject();
    try jw.objectField("finish_reason");
    try jw.write(finish_reason);
    try jw.endObject();
    try jw.endArray();
    try jw.objectField("usage");
    try writeUsageObject(&jw, stats);
    try jw.endObject();
    return out.written();
}

pub fn formatModelsJson(arena: Allocator, model_id: []const u8, created: i64, ctx_window: u32) ![]const u8 {
    var out: Io.Writer.Allocating = .init(arena);
    var jw: json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    try jw.objectField("object");
    try jw.write("list");
    try jw.objectField("data");
    try jw.beginArray();
    try jw.beginObject();
    try jw.objectField("id");
    try jw.write(model_id);
    try jw.objectField("object");
    try jw.write("model");
    try jw.objectField("created");
    try jw.write(created);
    try jw.objectField("owned_by");
    try jw.write("nanite");
    try jw.objectField("context_window");
    try jw.write(ctx_window);
    try jw.endObject();
    try jw.endArray();
    try jw.endObject();
    return out.written();
}

// ============================================================================
// JSON & Schema Helpers
// ============================================================================

pub fn getString(obj: json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub fn getBool(obj: json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

pub fn getFloat(obj: json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

pub fn getU32(obj: json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn writeUsageObject(jw: *json.Stringify, stats: wire.DoneStats) !void {
    try jw.beginObject();
    try jw.objectField("prompt_tokens");
    try jw.write(stats.prompt_tokens);
    try jw.objectField("completion_tokens");
    try jw.write(stats.generated_tokens);
    try jw.objectField("total_tokens");
    try jw.write(stats.prompt_tokens + stats.generated_tokens);
    try jw.objectField("prompt_tokens_details");
    try jw.beginObject();
    try jw.objectField("cached_tokens");
    try jw.write(stats.cached_tokens);
    try jw.endObject();
    try jw.endObject();
}

fn flushMissingToolResults(
    arena: Allocator,
    msgs_wire: *std.ArrayList([]const u8),
    pending_id_to_ref: *std.StringHashMapUnmanaged(u16),
    pending_refs_order: *std.ArrayList(u16),
    seen_refs: *std.AutoHashMapUnmanaged(u16, void),
) !void {
    if (pending_refs_order.items.len > 0 and seen_refs.count() > 0) {
        for (pending_refs_order.items) |ref| {
            if (!seen_refs.contains(ref)) {
                try appendSimpleMsg(arena, msgs_wire, .tool, ref, "(no tool output)", "");
            }
        }
    }
    pending_id_to_ref.clearRetainingCapacity();
    pending_refs_order.clearRetainingCapacity();
    seen_refs.clearRetainingCapacity();
}

fn appendSimpleMsg(
    arena: Allocator,
    msgs_wire: *std.ArrayList([]const u8),
    role: wire.Role,
    tool_ref: u16,
    content: []const u8,
    thinking: []const u8,
) !void {
    var mb: std.ArrayList(u8) = .empty;
    try mb.append(arena, @intFromEnum(role));
    try mb.append(arena, 0);
    try appendInt(u16, arena, &mb, tool_ref);
    try appendInt(u32, arena, &mb, @intCast(content.len));
    try appendInt(u32, arena, &mb, @intCast(thinking.len));
    try mb.appendSlice(arena, content);
    try mb.appendSlice(arena, thinking);
    try msgs_wire.append(arena, mb.items);
}

fn appendInt(comptime T: type, arena: Allocator, list: *std.ArrayList(u8), v: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, v, .little);
    try list.appendSlice(arena, &buf);
}

fn findToolMeta(tools: []const ToolMeta, sname: []const u8) ?*const ToolMeta {
    for (tools) |*t| {
        if (std.mem.eql(u8, t.sanitized_name, sname)) return t;
    }
    return null;
}

fn extractParamTypes(
    arena: Allocator,
    params_obj: json.ObjectMap,
    out: *std.StringHashMapUnmanaged(TypeMask),
) !void {
    const props_val = params_obj.get("properties") orelse return;
    if (props_val != .object) return;
    var it = props_val.object.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .object) continue;
        var mask: TypeMask = .{};
        collectSchemaTypes(entry.value_ptr.object, &mask);
        try out.put(arena, entry.key_ptr.*, mask);
    }
}

fn collectSchemaTypes(spec: json.ObjectMap, mask: *TypeMask) void {
    if (spec.get("type")) |tv| {
        switch (tv) {
            .string => |s| addTypeName(s, mask),
            .array => |arr| for (arr.items) |it| {
                if (it == .string) addTypeName(it.string, mask);
            },
            else => {},
        }
    }
    for ([_][]const u8{ "anyOf", "oneOf" }) |branch| {
        if (spec.get(branch)) |bv| {
            if (bv == .array) {
                for (bv.array.items) |it| {
                    if (it == .object) collectSchemaTypes(it.object, mask);
                }
            }
        }
    }
}

fn addTypeName(name: []const u8, mask: *TypeMask) void {
    if (std.mem.eql(u8, name, "string")) {
        mask.string = true;
    } else if (std.mem.eql(u8, name, "integer")) {
        mask.integer = true;
    } else if (std.mem.eql(u8, name, "number")) {
        mask.number = true;
    } else if (std.mem.eql(u8, name, "boolean")) {
        mask.boolean = true;
    } else if (std.mem.eql(u8, name, "array")) {
        mask.array = true;
    } else if (std.mem.eql(u8, name, "object")) {
        mask.object = true;
    } else if (std.mem.eql(u8, name, "null")) {
        mask.null_ty = true;
    }
}

fn writeCoercedParam(
    jw: *json.Stringify,
    arena: Allocator,
    raw_val: []const u8,
    explicitly_quoted: bool,
    expected: TypeMask,
) !void {
    if (explicitly_quoted or expected.isStrictString()) {
        try jw.write(raw_val);
        return;
    }

    const trimmed = std.mem.trim(u8, raw_val, " \t\r\n");
    const looks_structured = trimmed.len >= 2 and
        ((trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') or
        (trimmed[0] == '[' and trimmed[trimmed.len - 1] == ']'));
    const looks_literal = std.mem.eql(u8, trimmed, "true") or
        std.mem.eql(u8, trimmed, "false") or
        std.mem.eql(u8, trimmed, "null");

    const should_try_json = (expected.hasNonString() and (!expected.string or looks_structured or looks_literal)) or
        looks_structured or looks_literal;

    if (should_try_json and trimmed.len > 0) {
        if (json.parseFromSlice(json.Value, arena, trimmed, .{})) |parsed| {
            try jw.write(parsed.value);
            return;
        } else |_| {
            if (expected.boolean) {
                if (std.ascii.eqlIgnoreCase(trimmed, "true")) {
                    try jw.write(true);
                    return;
                }
                if (std.ascii.eqlIgnoreCase(trimmed, "false")) {
                    try jw.write(false);
                    return;
                }
            }
        }
    }
    try jw.write(raw_val);
}

fn sanitizeName(arena: Allocator, raw: []const u8, fallback: []const u8) ![]const u8 {
    if (raw.len == 0) return fallback;
    const n = @min(raw.len, 256);
    if (wire.validName(raw[0..n])) return raw[0..n];
    const out = try arena.alloc(u8, n);
    for (raw[0..n], 0..) |b, i| {
        out[i] = if (std.ascii.isAlphanumeric(b) or b == '_' or b == '-' or b == '.') b else '_';
    }
    return out;
}

fn truncateUtf8(text: []const u8, max_bytes: usize) []const u8 {
    if (text.len <= max_bytes) return text;
    var cut = max_bytes;
    while (cut > 0 and (text[cut] & 0xC0) == 0x80) cut -= 1;
    return text[0..cut];
}

fn extractContent(arena: Allocator, val_opt: ?json.Value) ![]const u8 {
    const val = val_opt orelse return "";
    switch (val) {
        .null => return "",
        .string => |s| return s,
        .array => |arr| {
            var out: std.ArrayList(u8) = .empty;
            for (arr.items) |item| {
                const piece: []const u8 = switch (item) {
                    .string => |s| s,
                    .object => |obj| blk: {
                        const ty = getString(obj, "type") orelse "";
                        if (std.mem.eql(u8, ty, "text") or std.mem.eql(u8, ty, "input_text") or std.mem.eql(u8, ty, "output_text")) {
                            break :blk getString(obj, "text") orelse "";
                        }
                        break :blk getString(obj, "content") orelse "";
                    },
                    else => "",
                };
                if (piece.len > 0) {
                    if (out.items.len > 0) try out.append(arena, '\n');
                    try out.appendSlice(arena, piece);
                }
            }
            return out.items;
        },
        else => {
            var out: Io.Writer.Allocating = .init(arena);
            try json.Stringify.value(val, .{}, &out.writer);
            return out.written();
        },
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

test "sanitizeName and truncateUtf8 preserve invariants" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    try std.testing.expectEqualStrings("read_file", try sanitizeName(arena, "read_file", "tool"));
    try std.testing.expectEqualStrings("my_tool_1", try sanitizeName(arena, "my/tool:1", "tool"));
    try std.testing.expectEqualStrings("fallback", try sanitizeName(arena, "", "fallback"));

    const s = "h\xC3\xA9llo";
    try std.testing.expectEqualStrings("h", truncateUtf8(s, 2));
    try std.testing.expectEqualStrings("h\xC3\xA9", truncateUtf8(s, 3));
}

test "writeCoercedParam respects explicit quotes and JSON schema types" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    {
        var out: Io.Writer.Allocating = .init(arena);
        var jw: json.Stringify = .{ .writer = &out.writer };
        try writeCoercedParam(&jw, arena, "42", true, .{ .integer = true });
        try std.testing.expectEqualStrings("\"42\"", out.written());
    }
    {
        var out: Io.Writer.Allocating = .init(arena);
        var jw: json.Stringify = .{ .writer = &out.writer };
        try writeCoercedParam(&jw, arena, "42", false, .{ .integer = true });
        try std.testing.expectEqualStrings("42", out.written());
    }
    {
        var out: Io.Writer.Allocating = .init(arena);
        var jw: json.Stringify = .{ .writer = &out.writer };
        try writeCoercedParam(&jw, arena, "42", false, .{ .string = true });
        try std.testing.expectEqualStrings("\"42\"", out.written());
    }
    {
        var out: Io.Writer.Allocating = .init(arena);
        var jw: json.Stringify = .{ .writer = &out.writer };
        try writeCoercedParam(&jw, arena, "[1, 2, 3]", false, .{ .array = true });
        try std.testing.expectEqualStrings("[1,2,3]", out.written());
    }
}

test "buildNnt1Payload round-trips cleanly through wire.ParsedRequest.parseZeroCopy" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const sample =
        \\{
        \\  "tools": [
        \\    {
        \\      "type": "function",
        \\      "function": {
        \\        "name": "read_file",
        \\        "description": "Read a file",
        \\        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}
        \\      }
        \\    }
        \\  ],
        \\  "messages": [
        \\    {"role": "system", "content": "Be concise."},
        \\    {"role": "user", "content": [{"type": "text", "text": "Read build.zig"}]},
        \\    {"role": "assistant", "content": "", "reasoning_content": "Let me read it.", "tool_calls": [
        \\      {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"build.zig\",\"limit\":20}"}},
        \\      {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"README.md\"}"}}
        \\    ]},
        \\    {"role": "tool", "tool_call_id": "call_b", "content": "# Nanite"},
        \\    {"role": "user", "content": "Thanks!"}
        \\  ]
        \\}
    ;

    const parsed_in = try json.parseFromSlice(json.Value, arena, sample, .{});
    const built = try buildNnt1Payload(arena, parsed_in.value.object);

    const hdr: wire.RequestHeader = .{
        .magic = wire.MAGIC,
        .payload_bytes = @intCast(built.payload.len),
        .max_tokens = 256,
        .temp = 0.1,
        .repeat_penalty = 1.1,
        .top_k = 50,
        .flags = wire.FLAG_EXTENDED_MESSAGES | wire.FLAG_ENABLE_THINKING | wire.FLAG_NATIVE_ARGS,
        .n_msgs = 0,
    };

    var tools_buf: [8]wire.ToolSpec = undefined;
    var msgs_buf: [16]wire.MessageView = undefined;
    var calls_buf: [8]wire.ToolCallView = undefined;
    var params_buf: [16]wire.ToolParamView = undefined;
    var req: wire.ParsedRequest = .{
        .hdr = hdr,
        .tools = &tools_buf,
        .msgs = &msgs_buf,
        .tool_calls = &calls_buf,
        .tool_params = &params_buf,
    };

    try wire.ParsedRequest.parseZeroCopy(hdr, built.payload, &req);
    try std.testing.expectEqual(@as(usize, 1), req.n_tools);
    try std.testing.expectEqualStrings("read_file", req.tools[0].name);
    try std.testing.expectEqual(@as(usize, 6), req.n_msgs);
    try std.testing.expectEqual(wire.Role.tool, req.msgs[3].role);
    try std.testing.expectEqual(@as(u16, 2), req.msgs[3].tool_ref);
    try std.testing.expectEqual(wire.Role.tool, req.msgs[4].role);
    try std.testing.expectEqual(@as(u16, 1), req.msgs[4].tool_ref);
    try std.testing.expectEqual(wire.Role.user, req.msgs[5].role);
    try std.testing.expectEqual(@as(usize, 2), req.n_tool_calls);
    try std.testing.expectEqual(@as(usize, 3), req.n_tool_params);
}
