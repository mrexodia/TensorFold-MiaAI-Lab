//! Minimal pure-Zig `.safetensors` binary encoder for Tier 2 `/v1/diagnostics/capture`.
//!
//! Encodes contiguous float32 tensors with JSON `__metadata__` matching `safetensors.numpy.load`.

const std = @import("std");

pub const MetaEntry = struct {
    key: []const u8,
    value: []const u8,
};

pub const TensorF32 = struct {
    name: []const u8,
    shape: []const usize,
    data: []const f32,
};

fn writeJsonString(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => {
                var buf: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch}) catch unreachable;
                try out.appendSlice(a, esc);
            },
            else => try out.append(a, ch),
        }
    }
    try out.append(a, '"');
}

/// Encode `metadata` + `tensors` into a single owned `.safetensors` byte buffer.
pub fn encodeF32(
    a: std.mem.Allocator,
    metadata: []const MetaEntry,
    tensors: []const TensorF32,
) std.mem.Allocator.Error![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);

    try header.append(a, '{');
    var first = true;
    if (metadata.len > 0) {
        first = false;
        try header.appendSlice(a, "\"__metadata__\":{");
        for (metadata, 0..) |m, idx| {
            if (idx > 0) try header.append(a, ',');
            try writeJsonString(a, &header, m.key);
            try header.append(a, ':');
            try writeJsonString(a, &header, m.value);
        }
        try header.append(a, '}');
    }

    var byte_offset: u64 = 0;
    for (tensors) |t| {
        if (!first) try header.append(a, ',');
        first = false;
        try writeJsonString(a, &header, t.name);
        try header.appendSlice(a, ":{\"dtype\":\"F32\",\"shape\":[");
        for (t.shape, 0..) |dim, di| {
            if (di > 0) try header.append(a, ',');
            try header.print(a, "{d}", .{dim});
        }
        const nbytes: u64 = @as(u64, t.data.len) * 4;
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ byte_offset, byte_offset + nbytes });
        byte_offset += nbytes;
    }
    try header.append(a, '}');

    // Pad header with spaces to 8-byte alignment (standard safetensors convention).
    while (header.items.len % 8 != 0) try header.append(a, ' ');

    const total_len: usize = 8 + header.items.len + @as(usize, @intCast(byte_offset));
    const buf = try a.alloc(u8, total_len);
    std.mem.writeInt(u64, buf[0..8], header.items.len, .little);
    @memcpy(buf[8..][0..header.items.len], header.items);

    var dst_off: usize = 8 + header.items.len;
    for (tensors) |t| {
        for (t.data) |v| {
            std.mem.writeInt(u32, buf[dst_off..][0..4], @bitCast(v), .little);
            dst_off += 4;
        }
    }
    return buf;
}

test "safetensors encodeF32 produces valid aligned header and little-endian F32 payload" {
    const a = std.testing.allocator;
    const vals = [_]f32{ 1.5, -2.25, 0.0, 3.75 };
    const shape = [_]usize{4};
    const bytes = try encodeF32(a, &.{.{ .key = "stream_mode", .value = "single" }}, &.{
        .{ .name = "p0.layer.1.residual_stream_post_layer", .shape = &shape, .data = &vals },
    });
    defer a.free(bytes);

    const hlen = std.mem.readInt(u64, bytes[0..8], .little);
    try std.testing.expectEqual(@as(u64, 0), hlen % 8);
    try std.testing.expectEqual(@as(usize, 8 + hlen + 16), bytes.len);
    const hdr = bytes[8..][0..@intCast(hlen)];
    try std.testing.expect(std.mem.indexOf(u8, hdr, "\"__metadata__\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "\"p0.layer.1.residual_stream_post_layer\"") != null);
    for (vals, 0..) |want, i| {
        const got: f32 = @bitCast(std.mem.readInt(u32, bytes[@intCast(8 + hlen + i * 4) ..][0..4], .little));
        try std.testing.expectEqual(want, got);
    }
}
