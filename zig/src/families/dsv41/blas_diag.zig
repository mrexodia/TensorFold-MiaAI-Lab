//! Failure-only BLAS metadata; optional TF_DS_BLAS_TRACE=1 traces vision GEMMs.
//! No tensor contents, GPU allocation, synchronization, error-state clearing,
//! handle mutation, or automatic recovery. Capture/context queries are read-only.
const std = @import("std");
const cuda = @import("cuda");

pub const revision = "blas-diag-v2";
pub var trace_vision: bool = false;
var images_left: usize = 0; // 0: unlimited when tracing was explicitly enabled
pub threadlocal var stage: []const u8 = "text";
pub threadlocal var layer: i32 = -1;

pub const Call = struct {
    rows: usize = 0,
    k: usize = 0,
    n: usize = 0,
    x: u64 = 0,
    w: u64 = 0,
    out: u64 = 0,
    bias: u64 = 0,
    workspace: u64 = 0,
    workspace_bytes: usize = 0,
    x_transposed: bool = false,
    heuristic_state: c_int = -1,
    heuristic_workspace: usize = 0,
    algo: [8]u64 = @splat(0),
};

pub fn init() void {
    trace_vision = if (std.c.getenv("TF_DS_BLAS_TRACE")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    images_left = if (std.c.getenv("TF_DS_BLAS_TRACE_IMAGES")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0 else 0;
}

pub fn imageDone() void {
    if (trace_vision and images_left > 0) {
        images_left -= 1;
        if (images_left == 0) trace_vision = false;
    }
}

pub fn controlMode(bytes: []const u8) !usize {
    const t = std.mem.trim(u8, bytes, " \t\r\n");
    if (t.len == 0) return error.BadBlasControl;
    return std.fmt.parseInt(usize, t, 10) catch error.BadBlasControl;
}

test "private BLAS control accepts only bounded numeric generation selections" {
    try std.testing.expectEqual(@as(usize, 0), try controlMode("0\n"));
    try std.testing.expectEqual(@as(usize, 12), try controlMode(" 12 \r\n"));
    try std.testing.expectError(error.BadBlasControl, controlMode(""));
    try std.testing.expectError(error.BadBlasControl, controlMode("private"));
    try std.testing.expectError(error.BadBlasControl, controlMode("-1"));
}

pub fn set(name: []const u8, index: i32) void {
    stage = name;
    layer = index;
}

pub fn reset() void {
    set("text", -1);
}

pub fn alignment(p: u64) u32 {
    if (p == 0) return 0;
    var a: u32 = 256;
    while (p % a != 0) a /= 2;
    return a;
}

pub fn tracing() bool {
    return trace_vision and !std.mem.eql(u8, stage, "text");
}

/// Never synchronizes. Memory is queried only when the stream is NOT capturing.
pub fn record(s: cuda.Stream, handle: usize, api: []const u8, status: c_int, c: Call) void {
    var captured: cuda.abi.CaptureStatus = .none;
    const capture_rc = s.d.api.cuStreamIsCapturing(s.handle, &captured);
    const GetContext = *const fn (*?*anyopaque) callconv(.c) c_int;
    var lib = s.d.lib; // borrowed; never close this copy
    var ctx: ?*anyopaque = null;
    const ctx_rc: c_int = if (lib.lookup(GetContext, "cuCtxGetCurrent")) |get| get(&ctx) else -1;
    var gpu_free: usize = 0;
    var gpu_total: usize = 0;
    const mem_rc: c_int = if (capture_rc == 0 and captured == .none) s.d.api.cuMemGetInfo_v2(&gpu_free, &gpu_total) else -1;
    // Pointer values describe allocation identity/alignment, never their contents.
    std.log.info("blas-diag rev={s} api={s} status={d} stage={s} layer={d} rows={d} k={d} n={d} xt={} handle=0x{x} stream=0x{x} ctx=0x{x} ctx_rc={d} capture={d} capture_rc={d} x=0x{x} w=0x{x} out=0x{x} bias=0x{x} align={d}/{d}/{d} ws=0x{x} ws_bytes={d} heuristic_state={d} heuristic_ws={d} algo={any} gpu_free={d} gpu_total={d} mem_rc={d}", .{
        revision, api,                                     status,                             stage,            layer,                 c.rows,            c.k,               c.n,                   c.x_transposed,
        handle,   if (s.handle) |v| @intFromPtr(v) else 0, if (ctx) |v| @intFromPtr(v) else 0, ctx_rc,           @backingInt(captured), capture_rc,        c.x,               c.w,                   c.out,
        c.bias,   alignment(c.x),                          alignment(c.w),                     alignment(c.out), c.workspace,           c.workspace_bytes, c.heuristic_state, c.heuristic_workspace, c.algo,
        gpu_free, gpu_total,                               mem_rc,
    });
}

test "metadata alignment handles null and all supported alignments" {
    try std.testing.expectEqual(@as(u32, 0), alignment(0));
    try std.testing.expectEqual(@as(u32, 1), alignment(3));
    try std.testing.expectEqual(@as(u32, 2), alignment(6));
    try std.testing.expectEqual(@as(u32, 16), alignment(0x110));
    try std.testing.expectEqual(@as(u32, 256), alignment(0x1000));
}

test "bounded successful-image tracing disables itself without disabling failures" {
    const old_trace = trace_vision;
    const old_left = images_left;
    defer trace_vision = old_trace;
    defer images_left = old_left;
    trace_vision = true;
    images_left = 1;
    imageDone();
    try std.testing.expect(!trace_vision);
}

var test_queries: usize = 0;
fn testCapture(_: cuda.abi.Stream, captured: *cuda.abi.CaptureStatus) callconv(.c) c_int {
    test_queries += 1;
    captured.* = .active;
    return 0;
}

test "failure recording only queries capture and optional context without initializing CUDA" {
    var lib = try std.DynLib.open("libc.so.6");
    defer lib.close();
    var driver: cuda.Driver = .{ .lib = lib, .api = undefined };
    driver.api.cuStreamIsCapturing = testCapture;
    test_queries = 0;
    record(.{ .d = &driver, .handle = null }, 0, "mock.status14", 14, .{ .rows = 3, .k = 4, .n = 5 });
    try std.testing.expectEqual(@as(usize, 1), test_queries);
}

var test_memory_queries: usize = 0;
fn testCaptureIdle(_: cuda.abi.Stream, captured: *cuda.abi.CaptureStatus) callconv(.c) c_int {
    test_queries += 1;
    captured.* = .none;
    return 0;
}
fn testMemory(free: *usize, total: *usize) callconv(.c) c_int {
    test_memory_queries += 1;
    free.* = 16 << 20;
    total.* = 128 << 30;
    return 0;
}

test "idle-stream failure metadata also samples CUDA free memory without synchronizing" {
    var lib = try std.DynLib.open("libc.so.6");
    defer lib.close();
    var driver: cuda.Driver = .{ .lib = lib, .api = undefined };
    driver.api.cuStreamIsCapturing = testCaptureIdle;
    driver.api.cuMemGetInfo_v2 = testMemory;
    test_queries = 0;
    test_memory_queries = 0;
    record(.{ .d = &driver, .handle = null }, 0, "mock.idle.status14", 14, .{});
    try std.testing.expectEqual(@as(usize, 1), test_queries);
    try std.testing.expectEqual(@as(usize, 1), test_memory_queries);
}

test "vision breadcrumbs reset and tracing never records normal text successes" {
    const old = trace_vision;
    defer trace_vision = old;
    defer reset();
    trace_vision = true;
    set("vision.qkv", 3);
    try std.testing.expect(tracing());
    try std.testing.expectEqual(@as(i32, 3), layer);
    reset();
    try std.testing.expect(!tracing());
    try std.testing.expectEqual(@as(i32, -1), layer);
}
