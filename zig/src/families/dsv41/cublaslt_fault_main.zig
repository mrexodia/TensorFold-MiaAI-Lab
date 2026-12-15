//! Isolated CUDA-13 regression probe for cublaslt.zig's bounded fallback.
//! Run only in fault-lab with libcuda_fault.so preloaded; no model/checkpoint data.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");

const Arm = *const fn ([*:0]const u8, u64, u64) callconv(.c) c_int;
const Off = *const fn () callconv(.c) void;
const Count = *const fn () callconv(.c) u64;

fn zero(b: cuda.DeviceBuffer, s: cuda.Stream) !void {
    try b.fill8(0, s.handle);
}

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const healthy = args.len == 2 and std.mem.eql(u8, args[1], "--healthy");
    const ordinary_plain = args.len == 2 and std.mem.eql(u8, args[1], "--ordinary");
    const ordinary_bias = args.len == 2 and std.mem.eql(u8, args[1], "--ordinary-bias");
    const ordinary = ordinary_plain or ordinary_bias;
    const inject_fault = !healthy;
    if (args.len > 2 or (args.len == 2 and !healthy and !ordinary)) return error.BadArgument;
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var ws = try cuda.DeviceBuffer.alloc(&driver, dsv41.cublas.Blas.workspace_bytes);
    defer ws.free();
    var blas = try dsv41.cublas.Blas.open(stream, ws.ptr);
    defer blas.close();
    var lt = try dsv41.cublaslt.Lt.open(&blas, stream, ws.ptr);
    defer lt.close();

    // A warmed, unrelated patch shape remains healthy after the injected failure.
    var sw = try cuda.DeviceBuffer.alloc(&driver, 588 * 1024 * 2);
    defer sw.free();
    var sx = try cuda.DeviceBuffer.alloc(&driver, 1521 * 588 * 2);
    defer sx.free();
    var sy = try cuda.DeviceBuffer.alloc(&driver, 1521 * 1024 * 2);
    defer sy.free();
    var sb = try cuda.DeviceBuffer.alloc(&driver, 1024 * 2);
    defer sb.free();
    try zero(sw, stream);
    try zero(sx, stream);
    try zero(sy, stream);
    try zero(sb, stream);
    if (!ordinary) {
        try lt.linearBias(sx.ptr, false, sw.ptr, sb.ptr, sy.ptr, 1521, 588, 1024);
        try stream.synchronize();
    }

    const rows = 3478;
    const n: usize = if (ordinary) 5632 else 3072;
    var w = try cuda.DeviceBuffer.alloc(&driver, 1024 * n * 2);
    defer w.free();
    var x = try cuda.DeviceBuffer.alloc(&driver, rows * 1024 * 2);
    defer x.free();
    var y = try cuda.DeviceBuffer.alloc(&driver, rows * n * 2);
    defer y.free();
    var bias = try cuda.DeviceBuffer.alloc(&driver, n * 2);
    defer bias.free();
    try zero(w, stream);
    try zero(x, stream);
    try zero(y, stream);
    try zero(bias, stream);
    try stream.synchronize();

    var injector = std.DynLib.open("/work/fault-lab/libcuda_fault.so") catch return error.InjectorUnavailable;
    defer injector.close();
    const arm = injector.lookup(Arm, "fi_arm") orelse return error.InjectorUnavailable;
    const off = injector.lookup(Off, "fi_off") orelse return error.InjectorUnavailable;
    const injected = injector.lookup(Count, "fi_injected") orelse return error.InjectorUnavailable;
    const fault_count: u64 = if (ordinary) 4 else 1;
    if (inject_fault and arm("cuLibraryLoadData", 0, fault_count) != 0) return error.InjectorUnavailable;
    defer off();

    if (ordinary) {
        // Four consecutive loader failures reproduce persistent ordinary-cuBLAS status 14. The caller's guarded
        // recovery synchronizes first, then this no-bias Lt path uses independently selectable algorithms.
        var saw_cublas_failure = false;
        blas.linearBf16(x.ptr, w.ptr, y.ptr, rows, 1024, n) catch |e| switch (e) {
            error.CublasFailed => saw_cublas_failure = true,
            else => return e,
        };
        if (!saw_cublas_failure) return error.FaultDidNotReachCublas;
        off();
        if (injected() != fault_count) return error.FaultNotInjected;
        try stream.synchronize();
        if (ordinary_bias) {
            try lt.linearBias(sx.ptr, false, sw.ptr, sb.ptr, sy.ptr, 1521, 588, 1024);
            try stream.synchronize();
            // The first call remembers every poisoned candidate it encounters; the second must skip them.
            try lt.linearBias(sx.ptr, false, sw.ptr, sb.ptr, sy.ptr, 1521, 588, 1024);
        } else {
            try lt.linearBf16(x.ptr, w.ptr, y.ptr, rows, 1024, n);
        }
        try stream.synchronize();
    } else {
        // Both calls must return success: in fault mode the first injects the real driver failure,
        // and the second proves the remembered fallback skips persistently poisoned algorithm 0.
        try lt.linearBias(x.ptr, false, w.ptr, bias.ptr, y.ptr, rows, 1024, n);
        off();
        if (injected() != @intFromBool(inject_fault)) return error.FaultNotInjected;
        try stream.synchronize();
        try lt.linearBias(x.ptr, false, w.ptr, bias.ptr, y.ptr, rows, 1024, n);
        try stream.synchronize();
    }
    var sample: [8]u8 = undefined;
    if (ordinary_bias) try sy.download(0, &sample) else try y.download(0, &sample);
    if (!std.mem.allEqual(u8, &sample, 0)) return error.BadOutput;
    std.debug.print("CUBLASLT_FAULT_FALLBACK_PASS injected={d} rows={d} healthy={} ordinary={} ordinary_bias={}\n", .{ injected(), rows, healthy, ordinary, ordinary_bias });
    return 0;
}
