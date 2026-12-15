//! cuBLASLt by dlopen, for the bf16 linears with a bias the served build runs through torch (nn.Linear's addmm: torch's
//! gemm_and_bias): the vision tower's patch embed, wqkv and wo, the aligner's two linears. torch hands cuBLASLt its
//! cuBLAS handle as the Lt handle, a 1 MiB workspace, COMPUTE_32F with fp32 scale, TRANSA T (TRANSB T for an input that
//! is a transposed view), EPILOGUE_BIAS with the bias pointer, alignment preferences of each pointer, and takes the
//! first heuristic result (the recording's cuBLASLt log, level 5). CUDA 13.0.2 can permanently cache a failed
//! cuLibraryLoadData for that first algorithm: subsequent calls return status 14 across new handles/streams/workspaces
//! while other algorithms remain healthy. Preserve torch's first choice, but after a synchronous, non-capture failure
//! allow a bounded fallback to another returned heuristic; beta=0 means the full output is overwritten.
const std = @import("std");
const cuda = @import("cuda");
const cublas = @import("cublas.zig");
const diag = @import("blas_diag.zig");

pub const Status = c_int;
const Ptr = ?*anyopaque;
const S = Status;

pub const Error = error{ LibraryUnavailable, MissingSymbol, CublasLtFailed, NoAlgorithm };

const r_16bf: c_int = 14; // CUDA_R_16BF
const r_32f: c_int = 0; // CUDA_R_32F
const compute_32f: c_int = 68; // CUBLAS_COMPUTE_32F

const desc_transa: c_int = 3;
const desc_transb: c_int = 4;
const desc_epilogue: c_int = 7;
const desc_bias_pointer: c_int = 8;
const epilogue_bias: u32 = 4;

const pref_max_workspace: c_int = 1;
const pref_align_a: c_int = 5;
const pref_align_b: c_int = 6;
const pref_align_c: c_int = 7;
const pref_align_d: c_int = 8;

/// cublasLtMatmulHeuristicResult_t: the algorithm (64 bytes), its workspace, status, waves.
const Heuristic = extern struct { algo: [8]u64, workspace: usize, state: c_int, waves: f32, reserved: [4]c_int };

pub const Api = struct {
    cublasLtMatmulDescCreate: *const fn (*Ptr, c_int, c_int) callconv(.c) S,
    cublasLtMatmulDescDestroy: *const fn (Ptr) callconv(.c) S,
    cublasLtMatmulDescSetAttribute: *const fn (Ptr, c_int, *const anyopaque, usize) callconv(.c) S,
    cublasLtMatrixLayoutCreate: *const fn (*Ptr, c_int, u64, u64, i64) callconv(.c) S,
    cublasLtMatrixLayoutDestroy: *const fn (Ptr) callconv(.c) S,
    cublasLtMatmulPreferenceCreate: *const fn (*Ptr) callconv(.c) S,
    cublasLtMatmulPreferenceDestroy: *const fn (Ptr) callconv(.c) S,
    cublasLtMatmulPreferenceSetAttribute: *const fn (Ptr, c_int, *const anyopaque, usize) callconv(.c) S,
    cublasLtMatmulAlgoGetHeuristic: *const fn (Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, c_int, *Heuristic, *c_int) callconv(.c) S,
    cublasLtMatmul: *const fn (Ptr, Ptr, *const f32, u64, Ptr, u64, Ptr, *const f32, u64, Ptr, u64, Ptr, *const [8]u64, u64, usize, cuda.abi.Stream) callconv(.c) S,
};

/// torch's cuBLASLt workspace for these calls (the log's workSpaceSizeInBytes).
pub const workspace_bytes: usize = 1 << 20;

pub const Lt = struct {
    lib: std.DynLib,
    api: Api,
    handle: Ptr, // the cuBLAS handle, as torch passes it
    stream: cuda.Stream,
    workspace: u64,
    // Context-internal CUDA library poison outlives handles/streams/workspaces. Remember only failures for which the
    // stream synchronized cleanly, so later calls skip the known-bad shape/algorithm instead of repeating status 14.
    failed_lock: std.atomic.Mutex = .unlocked,
    failed: [16]u64 = @splat(0),
    failed_next: usize = 0,

    pub fn open(b: *const cublas.Blas, stream: cuda.Stream, workspace: u64) Error!Lt {
        var lib = std.DynLib.open("libcublasLt.so.13") catch std.DynLib.open("libcublasLt.so") catch return error.LibraryUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse return error.MissingSymbol;
        }
        return .{ .lib = lib, .api = api, .handle = @ptrCast(b.handle), .stream = stream, .workspace = workspace };
    }

    pub fn close(l: *Lt) void {
        l.lib.close();
        l.* = undefined;
    }

    fn check(l: *const Lt, s: Status, comptime api: []const u8, info: diag.Call) Error!void {
        if (s != 0 or (std.mem.eql(u8, api, "cublasLtMatmul") and diag.tracing()))
            diag.record(l.stream, if (l.handle) |h| @intFromPtr(h) else 0, api, s, info);
        if (s != 0) {
            std.log.err("cuBLASLt status {d}", .{s});
            return error.CublasLtFailed;
        }
    }

    /// torch's _getAlignment: the largest power of two up to 256 dividing the address.
    fn alignment(p: u64) u32 {
        var a: u32 = 256;
        while (p % a != 0) a /= 2;
        return a;
    }

    fn failureKey(h: Heuristic, rows: usize, k: usize, n: usize, x_t: bool, biased: bool, aa: u32, ab: u32, ac: u32) u64 {
        var hash = std.hash.Wyhash.init(0x6375626c61734c74);
        inline for (.{ rows, k, n }) |v| hash.update(std.mem.asBytes(&v));
        hash.update(std.mem.asBytes(&x_t));
        hash.update(std.mem.asBytes(&biased));
        inline for (.{ aa, ab, ac }) |v| hash.update(std.mem.asBytes(&v));
        hash.update(std.mem.asBytes(&h.algo));
        return hash.final() | 1; // zero is the empty slot
    }

    fn knownFailed(l: *Lt, key: u64) bool {
        while (!l.failed_lock.tryLock()) std.atomic.spinLoopHint();
        defer l.failed_lock.unlock();
        for (l.failed) |v| if (v == key) return true;
        return false;
    }

    fn rememberFailed(l: *Lt, key: u64) void {
        while (!l.failed_lock.tryLock()) std.atomic.spinLoopHint();
        defer l.failed_lock.unlock();
        for (l.failed) |v| if (v == key) return;
        for (&l.failed) |*v| if (v.* == 0) {
            v.* = key;
            return;
        };
        l.failed[l.failed_next] = key;
        l.failed_next = (l.failed_next + 1) % l.failed.len;
    }

    /// nn.Linear of x bf16 and w bf16 [n, k] with bias b bf16 [n]: out bf16 [rows, n].
    pub fn linearBias(l: *Lt, x: u64, x_t: bool, w: u64, b: u64, out: u64, rows: usize, k: usize, n: usize) Error!void {
        return l.linear(x, x_t, w, b, out, rows, k, n);
    }

    /// Emergency equivalent of vision's ordinary cuBLAS bf16 GEMM, used only after that API failed and the stream
    /// synchronized cleanly. Healthy requests retain the recorded ordinary-cuBLAS path and exact bytes.
    pub fn linearBf16(l: *Lt, x: u64, w: u64, out: u64, rows: usize, k: usize, n: usize) Error!void {
        return l.linear(x, false, w, null, out, rows, k, n);
    }

    /// x is [rows, k] row-major (x_t false: B rows k, cols rows, ld k, TRANSB N) or a transposed view of a [k, rows]
    /// buffer (x_t true: B rows rows, cols k, ld rows, TRANSB T). A null bias selects the plain matmul epilogue.
    fn linear(l: *Lt, x: u64, x_t: bool, w: u64, bias: ?u64, out: u64, rows: usize, k: usize, n: usize) Error!void {
        const a = &l.api;
        var info: diag.Call = .{ .rows = rows, .k = k, .n = n, .x = x, .w = w, .out = out, .bias = bias orelse 0, .x_transposed = x_t, .workspace = l.workspace, .workspace_bytes = workspace_bytes };
        var pref: Ptr = null;
        try l.check(a.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate", info);
        defer _ = a.cublasLtMatmulPreferenceDestroy(pref);
        var desc: Ptr = null;
        try l.check(a.cublasLtMatmulDescCreate(&desc, compute_32f, r_32f), "cublasLtMatmulDescCreate", info);
        defer _ = a.cublasLtMatmulDescDestroy(desc);
        const ta: c_int = 1;
        const tb: c_int = if (x_t) 1 else 0;
        try l.check(a.cublasLtMatmulDescSetAttribute(desc, desc_transa, &ta, 4), "cublasLtMatmulDescSetAttribute.transa", info);
        try l.check(a.cublasLtMatmulDescSetAttribute(desc, desc_transb, &tb, 4), "cublasLtMatmulDescSetAttribute.transb", info);
        if (bias) |b| {
            try l.check(a.cublasLtMatmulDescSetAttribute(desc, desc_epilogue, &epilogue_bias, 4), "cublasLtMatmulDescSetAttribute.epilogue", info);
            try l.check(a.cublasLtMatmulDescSetAttribute(desc, desc_bias_pointer, &b, 8), "cublasLtMatmulDescSetAttribute.bias", info);
        }
        var la: Ptr = null;
        try l.check(a.cublasLtMatrixLayoutCreate(&la, r_16bf, k, n, @intCast(k)), "cublasLtMatrixLayoutCreate.A", info);
        defer _ = a.cublasLtMatrixLayoutDestroy(la);
        var lb: Ptr = null;
        if (x_t) try l.check(a.cublasLtMatrixLayoutCreate(&lb, r_16bf, rows, k, @intCast(rows)), "cublasLtMatrixLayoutCreate.BT", info) else try l.check(a.cublasLtMatrixLayoutCreate(&lb, r_16bf, k, rows, @intCast(k)), "cublasLtMatrixLayoutCreate.B", info);
        defer _ = a.cublasLtMatrixLayoutDestroy(lb);
        var lc: Ptr = null;
        try l.check(a.cublasLtMatrixLayoutCreate(&lc, r_16bf, n, rows, @intCast(n)), "cublasLtMatrixLayoutCreate.C", info);
        defer _ = a.cublasLtMatrixLayoutDestroy(lc);
        const ws: u64 = workspace_bytes;
        try l.check(a.cublasLtMatmulPreferenceSetAttribute(pref, pref_max_workspace, &ws, 8), "cublasLtMatmulPreferenceSetAttribute.workspace", info);
        const aa = alignment(w);
        const ab = alignment(x);
        const ac = alignment(out);
        try l.check(a.cublasLtMatmulPreferenceSetAttribute(pref, pref_align_a, &aa, 4), "cublasLtMatmulPreferenceSetAttribute.alignA", info);
        try l.check(a.cublasLtMatmulPreferenceSetAttribute(pref, pref_align_b, &ab, 4), "cublasLtMatmulPreferenceSetAttribute.alignB", info);
        try l.check(a.cublasLtMatmulPreferenceSetAttribute(pref, pref_align_c, &ac, 4), "cublasLtMatmulPreferenceSetAttribute.alignC", info);
        try l.check(a.cublasLtMatmulPreferenceSetAttribute(pref, pref_align_d, &ac, 4), "cublasLtMatmulPreferenceSetAttribute.alignD", info);
        // Keep the normal first choice byte-for-byte, but retain alternatives for the CUDA 13 failed-module-cache
        // case. Eight was sufficient for every production vision shape and bounds stack/log/runtime overhead.
        var hs: [8]Heuristic = undefined;
        var got: c_int = 0;
        try l.check(a.cublasLtMatmulAlgoGetHeuristic(l.handle, desc, la, lb, lc, lc, pref, hs.len, &hs[0], &got), "cublasLtMatmulAlgoGetHeuristic", info);
        if (got <= 0) return error.NoAlgorithm;
        const count: usize = @intCast(got);
        const one: f32 = 1;
        const zero: f32 = 0;
        var attempted: usize = 0;
        var skipped_failed = false;
        for (hs[0..count], 0..) |h, index| {
            if (h.state != 0 or h.workspace > workspace_bytes) continue;
            const key = failureKey(h, rows, k, n, x_t, bias != null, aa, ab, ac);
            if (l.knownFailed(key)) {
                skipped_failed = true;
                continue;
            }
            attempted += 1;
            info.heuristic_state = h.state;
            info.heuristic_workspace = h.workspace;
            info.algo = h.algo;
            const status = a.cublasLtMatmul(l.handle, desc, &one, w, la, x, lb, &zero, out, lc, out, lc, &h.algo, l.workspace, workspace_bytes, l.stream.handle);
            if (status == 0) {
                try l.check(status, "cublasLtMatmul", info);
                if (index > 0 and attempted > 1) std.log.warn("cuBLASLt recovered with heuristic {d}/{d} rows={d} k={d} n={d}", .{ index + 1, count, rows, k, n });
                return;
            }
            // Record the exact failed algorithm before considering recovery. Do not retry while capturing, and
            // synchronize first: a sticky/asynchronous CUDA failure must escape rather than be hidden. With beta=0,
            // a healthy fallback overwrites the complete output even if the failed call wrote anything.
            l.check(status, "cublasLtMatmul", info) catch {};
            var has_fallback = false;
            for (hs[index + 1 .. count]) |next| {
                if (next.state == 0 and next.workspace <= workspace_bytes) {
                    has_fallback = true;
                    break;
                }
            }
            if (!has_fallback) return error.CublasLtFailed;
            var captured: cuda.abi.CaptureStatus = .none;
            if (l.stream.d.api.cuStreamIsCapturing(l.stream.handle, &captured) != 0 or captured != .none) return error.CublasLtFailed;
            l.stream.synchronize() catch return error.CublasLtFailed;
            l.rememberFailed(key);
        }
        return if (attempted == 0 and !skipped_failed) error.NoAlgorithm else error.CublasLtFailed;
    }
};
