//! Backend-neutral diagnostics and activation-capture contract (Tier 2).
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const glp_v4 = @import("glp_v4.zig");

/// Live model geometry and capabilities reported by GET /v1/diagnostics/info.
pub const ModelMeta = struct {
    engine: []const u8 = "tensorfold-cuda",
    num_layers: u32,
    hidden_size: u32,
    num_streams: u32 = 1,
    vocab_size: u32,
    kv_cache_quant: []const u8 = "bf16",
    quant_spec: []const u8 = "unknown",
    context_length: u32 = 8192,
    supported_sites: []const []const u8 = &.{"residual_stream_post_layer"},
    supported_stream_modes: []const []const u8 = &.{ "single", "mean" },
};

/// Single-batch or multi-prompt activation capture request executed on the engine thread.
pub const CaptureSpec = struct {
    /// Tokenized prompts (each non-empty).
    prompts: []const []const u32,
    /// Sorted unique layer indices in [0, num_layers).
    layers: []const u32,
    /// Per-prompt sorted token positions in [0, prompt.len) to capture.
    positions: []const []const u32,
    /// Reduction / layout over residual streams.
    stream_mode: glp_v4.StreamConvention = .mean,
    /// Optional control vector applied BEFORE capture at matching layers.
    control_vector: ?*const glp_v4.ControlVector = null,
    /// Positions >= steer_from_pos are steered when control_vector is set (0 = all).
    steer_from_pos: i32 = 0,
};

/// Captured FP32 hidden states returned by the backend.
/// Layout: flat contiguous f32 array laid out per prompt `p`:
///   for each requested layer `li` in `spec.layers`:
///     for each requested position `pi` in `spec.positions[p]`:
///       `row_width` f32 values (`hidden_size` for single/mean, `num_streams * hidden_size` for per_stream/concat).
pub const CaptureOut = struct {
    data: []f32,
    row_width: usize,
    gpa: Allocator,

    pub fn deinit(self: *CaptureOut) void {
        if (self.data.len > 0) self.gpa.free(self.data);
        self.data = &.{};
    }
};

/// Teacher-forced logprobs evaluation request executed on the engine thread.
pub const LogprobsSpec = struct {
    /// Full token sequence to evaluate (prompt + optional continuation).
    tokens: []const u32,
    /// Sorted logit row indices in [0, tokens.len) whose distributions are read.
    score_positions: []const u32,
    /// Target token id per scored position; null selects argmax next-token.
    scored_tokens: []const ?u32,
    /// Top-k entries to return when target_token_ids is absent or filters empty.
    top_k: u32 = 64,
    /// Optional fixed-support token IDs per scored position.
    target_token_ids: ?[]const []const u32 = null,
    /// Optional control vector applied during the forward pass.
    control_vector: ?*const glp_v4.ControlVector = null,
    /// Positions >= steer_from_pos are steered (0 = prefill+decode, prompt_len = decode_only).
    steer_from_pos: i32 = 0,
};

/// Single scored token position result.
pub const LogprobPos = struct {
    token_id: u32,
    token_logprob: f64,
    top_k_ids: []u32,
    top_k_logprobs: []f64,
};

/// Teacher-forced logprobs response returned by the backend.
pub const LogprobsOut = struct {
    positions: []LogprobPos,
    mean_nll: f64,
    gpa: Allocator,

    pub fn deinit(self: *LogprobsOut) void {
        for (self.positions) |p| {
            if (p.top_k_ids.len > 0) self.gpa.free(p.top_k_ids);
            if (p.top_k_logprobs.len > 0) self.gpa.free(p.top_k_logprobs);
        }
        if (self.positions.len > 0) self.gpa.free(self.positions);
        self.positions = &.{};
    }
};

pub const DiagOp = union(enum) {
    capture: CaptureSpec,
    logprobs: LogprobsSpec,
};

pub const DiagResult = union(enum) {
    capture: CaptureOut,
    logprobs: LogprobsOut,
    err: []const u8,
};

/// Backend vtable attached to LaneHost by families supporting Tier 2 diagnostics.
pub const DiagnosticsBackend = struct {
    ctx: *anyopaque,
    meta: *const fn (ctx: *anyopaque) ModelMeta,
    exec: *const fn (ctx: *anyopaque, gpa: Allocator, op: *const DiagOp) DiagResult,
};

/// Convert IEEE-754 BF16 bits stored as u16 to f32.
pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Compute exact FP64 log_softmax statistics for one BF16 logit row.
pub fn computeLogprobRowBf16(
    gpa: Allocator,
    row_bf16: []const u16,
    scored_token: ?u32,
    top_k: u32,
    target_ids: ?[]const u32,
) Allocator.Error!LogprobPos {
    const vocab = row_bf16.len;
    if (vocab == 0) {
        return .{
            .token_id = scored_token orelse 0,
            .token_logprob = 0.0,
            .top_k_ids = &.{},
            .top_k_logprobs = &.{},
        };
    }

    var max_v: f64 = -std.math.inf(f64);
    var argmax_id: u32 = 0;
    for (row_bf16, 0..) |b, v| {
        const x: f64 = @floatCast(bf16ToF32(b));
        if (x > max_v) {
            max_v = x;
            argmax_id = @intCast(v);
        }
    }

    var sum_exp: f64 = 0.0;
    for (row_bf16) |b| {
        const x: f64 = @floatCast(bf16ToF32(b));
        sum_exp += @exp(x - max_v);
    }
    const lse = max_v + @log(sum_exp);

    const tok_id: u32 = if (scored_token) |t| (if (t < vocab) t else argmax_id) else argmax_id;
    const tok_lp: f64 = @as(f64, @floatCast(bf16ToF32(row_bf16[tok_id]))) - lse;

    // Check fixed-support target_ids first (deduplicated preserving caller order).
    if (target_ids) |tids| {
        if (tids.len > 0) {
            var filtered_ids: std.ArrayList(u32) = .empty;
            defer filtered_ids.deinit(gpa);
            for (tids) |tid| {
                if (tid >= vocab) continue;
                if (std.mem.indexOfScalar(u32, filtered_ids.items, tid) != null) continue;
                try filtered_ids.append(gpa, tid);
            }
            if (filtered_ids.items.len > 0) {
                const out_ids = try filtered_ids.toOwnedSlice(gpa);
                errdefer gpa.free(out_ids);
                const out_lps = try gpa.alloc(f64, out_ids.len);
                for (out_ids, out_lps) |tid, *lp| {
                    lp.* = @as(f64, @floatCast(bf16ToF32(row_bf16[tid]))) - lse;
                }
                return .{
                    .token_id = tok_id,
                    .token_logprob = tok_lp,
                    .top_k_ids = out_ids,
                    .top_k_logprobs = out_lps,
                };
            }
        }
    }

    const k: usize = @min(@as(usize, top_k), vocab);
    if (k == 0) {
        return .{
            .token_id = tok_id,
            .token_logprob = tok_lp,
            .top_k_ids = &.{},
            .top_k_logprobs = &.{},
        };
    }

    // Track top-k highest logits in descending order.
    const out_ids = try gpa.alloc(u32, k);
    errdefer gpa.free(out_ids);
    const out_lps = try gpa.alloc(f64, k);
    errdefer gpa.free(out_lps);

    var count: usize = 0;
    for (row_bf16, 0..) |b, v| {
        const val: f64 = @floatCast(bf16ToF32(b));
        if (count == k and val <= out_lps[k - 1]) continue;
        var pos: usize = if (count < k) count else k - 1;
        if (count < k) count += 1;
        while (pos > 0 and val > out_lps[pos - 1]) : (pos -= 1) {
            out_lps[pos] = out_lps[pos - 1];
            out_ids[pos] = out_ids[pos - 1];
        }
        out_lps[pos] = val;
        out_ids[pos] = @intCast(v);
    }
    for (out_lps) |*lp| lp.* -= lse;

    return .{
        .token_id = tok_id,
        .token_logprob = tok_lp,
        .top_k_ids = out_ids,
        .top_k_logprobs = out_lps,
    };
}

/// Compute exact FP64 log_softmax statistics for one F32 logit row.
pub fn computeLogprobRowF32(
    gpa: Allocator,
    row_f32: []const f32,
    scored_token: ?u32,
    top_k: u32,
    target_ids: ?[]const u32,
) Allocator.Error!LogprobPos {
    const vocab = row_f32.len;
    if (vocab == 0) {
        return .{
            .token_id = scored_token orelse 0,
            .token_logprob = 0.0,
            .top_k_ids = &.{},
            .top_k_logprobs = &.{},
        };
    }

    var max_v: f64 = -std.math.inf(f64);
    var argmax_id: u32 = 0;
    for (row_f32, 0..) |x_f32, v| {
        const x: f64 = @floatCast(x_f32);
        if (x > max_v) {
            max_v = x;
            argmax_id = @intCast(v);
        }
    }

    var sum_exp: f64 = 0.0;
    for (row_f32) |x_f32| {
        const x: f64 = @floatCast(x_f32);
        sum_exp += @exp(x - max_v);
    }
    const lse = max_v + @log(sum_exp);

    const tok_id: u32 = if (scored_token) |t| (if (t < vocab) t else argmax_id) else argmax_id;
    const tok_lp: f64 = @as(f64, @floatCast(row_f32[tok_id])) - lse;

    if (target_ids) |tids| {
        if (tids.len > 0) {
            var filtered_ids: std.ArrayList(u32) = .empty;
            defer filtered_ids.deinit(gpa);
            for (tids) |tid| {
                if (tid >= vocab) continue;
                if (std.mem.indexOfScalar(u32, filtered_ids.items, tid) != null) continue;
                try filtered_ids.append(gpa, tid);
            }
            if (filtered_ids.items.len > 0) {
                const out_ids = try filtered_ids.toOwnedSlice(gpa);
                errdefer gpa.free(out_ids);
                const out_lps = try gpa.alloc(f64, out_ids.len);
                for (out_ids, out_lps) |tid, *lp| {
                    lp.* = @as(f64, @floatCast(row_f32[tid])) - lse;
                }
                return .{
                    .token_id = tok_id,
                    .token_logprob = tok_lp,
                    .top_k_ids = out_ids,
                    .top_k_logprobs = out_lps,
                };
            }
        }
    }

    const k: usize = @min(@as(usize, top_k), vocab);
    if (k == 0) {
        return .{
            .token_id = tok_id,
            .token_logprob = tok_lp,
            .top_k_ids = &.{},
            .top_k_logprobs = &.{},
        };
    }

    const out_ids = try gpa.alloc(u32, k);
    errdefer gpa.free(out_ids);
    const out_lps = try gpa.alloc(f64, k);
    errdefer gpa.free(out_lps);

    var count: usize = 0;
    for (row_f32, 0..) |x_f32, v| {
        const val: f64 = @floatCast(x_f32);
        if (count == k and val <= out_lps[k - 1]) continue;
        var pos: usize = if (count < k) count else k - 1;
        if (count < k) count += 1;
        while (pos > 0 and val > out_lps[pos - 1]) : (pos -= 1) {
            out_lps[pos] = out_lps[pos - 1];
            out_ids[pos] = out_ids[pos - 1];
        }
        out_lps[pos] = val;
        out_ids[pos] = @intCast(v);
    }
    for (out_lps) |*lp| lp.* -= lse;

    return .{
        .token_id = tok_id,
        .token_logprob = tok_lp,
        .top_k_ids = out_ids,
        .top_k_logprobs = out_lps,
    };
}

/// Resolve the target_token_ids slice for position index `pos_idx` per docs/protocol.md §2.4.
pub fn targetIdsForPos(target_token_ids: ?[]const []const u32, pos_idx: usize) ?[]const u32 {
    const list = target_token_ids orelse return null;
    if (list.len == 0) return null;
    return if (pos_idx < list.len) list[pos_idx] else list[list.len - 1];
}

test "computeLogprobRowF32 top_k and target_token_ids" {
    const gpa = std.testing.allocator;
    const row = [_]f32{ 0.0, 2.0, 1.0, -1.0 };
    const p1 = try computeLogprobRowF32(gpa, &row, 2, 2, null);
    defer gpa.free(p1.top_k_ids);
    defer gpa.free(p1.top_k_logprobs);
    try std.testing.expectEqual(@as(u32, 2), p1.token_id);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, p1.top_k_ids);
    try std.testing.expect(p1.top_k_logprobs[0] > p1.top_k_logprobs[1]);

    // Fixed support with deduplication + OOB filtering
    const targets = [_]u32{ 3, 1, 3, 99 };
    const p2 = try computeLogprobRowF32(gpa, &row, null, 2, &targets);
    defer gpa.free(p2.top_k_ids);
    defer gpa.free(p2.top_k_logprobs);
    try std.testing.expectEqual(@as(u32, 1), p2.token_id); // argmax
    try std.testing.expectEqualSlices(u32, &.{ 3, 1 }, p2.top_k_ids);
    try std.testing.expect(p2.top_k_logprobs[1] > p2.top_k_logprobs[0]);
}
