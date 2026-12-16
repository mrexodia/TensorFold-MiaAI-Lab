//! Engine.diagnosticsOp for LaneHost: HTTP threads post capture/logprobs ops; the engine thread runs them while idle.
const std = @import("std");
const Allocator = std.mem.Allocator;
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

pub const Ask = struct {
    gpa: Allocator,
    op: *const api.DiagOp,
    result: api.DiagResult = .{ .err = "diagnostics op not executed" },
    done: bool = false,
};

pub const Queue = struct {
    asks: std.ArrayList(*Ask) = .empty,
    answered: std.Io.Condition = .init,
};

pub fn metaFn(ctx: *anyopaque) ?api.DiagnosticsMeta {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    const d = h.diagnostics orelse return null;
    return d.meta(d.ctx);
}

pub fn call(ctx: *anyopaque, gpa: Allocator, op: *const api.DiagOp) api.DiagResult {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    var ask: Ask = .{ .gpa = gpa, .op = op };
    h.lock();
    defer h.unlock();
    if (h.closing or h.isBroken()) return .{ .err = "the engine closed" };
    if (h.diagnostics == null) return .{ .err = "diagnostics endpoints are not supported by this engine" };
    h.diag_ops.asks.append(h.gpa, &ask) catch return .{ .err = "out of memory" };
    h.wake.broadcast(h.io);
    while (!ask.done) h.diag_ops.answered.waitUncancelable(h.io, &h.mutex);
    return ask.result;
}

pub fn hasPending(h: *const LaneHost) bool {
    return h.diagnostics != null and h.diag_ops.asks.items.len > 0;
}

pub fn ready(h: *const LaneHost) bool {
    return hasPending(h) and h.admitted.items.len == 0 and h.filling == null;
}

/// Runs all queued diagnostics ops on the engine thread while idle (zero active streams).
pub fn answer(h: *LaneHost) void {
    h.lock();
    if (h.diag_ops.asks.items.len == 0) {
        h.unlock();
        return;
    }
    const list = h.diag_ops.asks.toOwnedSlice(h.gpa) catch {
        h.unlock();
        return;
    };
    h.unlock();
    defer h.gpa.free(list);

    const backend = h.diagnostics;
    for (list) |ask| {
        if (h.closing or h.isBroken()) {
            ask.result = .{ .err = "the engine closed" };
        } else if (backend) |d| {
            ask.result = d.exec(d.ctx, ask.gpa, ask.op);
        } else {
            ask.result = .{ .err = "diagnostics endpoints are not supported by this engine" };
        }
    }
    h.lock();
    for (list) |ask| ask.done = true;
    h.diag_ops.answered.broadcast(h.io);
    h.unlock();
}

pub fn close(h: *LaneHost) void {
    h.lock();
    const list = h.diag_ops.asks.toOwnedSlice(h.gpa) catch &.{};
    for (list) |ask| {
        ask.result = .{ .err = "the engine closed" };
        ask.done = true;
    }
    h.diag_ops.answered.broadcast(h.io);
    h.unlock();
    if (list.len > 0) h.gpa.free(list);
    h.diag_ops.asks.deinit(h.gpa);
}
