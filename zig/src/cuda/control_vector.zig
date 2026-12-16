//! Shared CUDA runtime wrapper for `control_vector.cu`: GPU upload, FP32 post-layer steering, and activation capture.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const memory = @import("memory.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const DeviceBuffer = memory.DeviceBuffer;

const threads: u32 = 256;

/// Packed operator flags matching `control_vector.cu`.
pub fn packFlags(is_project: bool, stream_conv: u8, clamp_relu: bool, preserve_norm: bool) c_int {
    var f: u32 = 0;
    if (is_project) f |= 1;
    f |= (@as(u32, stream_conv & 3) << 1);
    if (clamp_relu) f |= 8;
    if (preserve_norm) f |= 16;
    return @intCast(f);
}

/// Device-resident layer buffers for one layer of a control vector.
pub const GpuLayer = struct {
    layer_id: u32,
    dirs: u64, // [rank, width] f32
    probes: u64, // 0 if orthogonal, else [rank, width] f32
    alphas: u64, // [rank] f32
    biases: u64, // 0 if none, else [rank] f32
    tau: f32,
};

/// Device-resident control vector backed by a single flat DeviceBuffer allocation (< 2 MB typical).
pub const GpuVector = struct {
    gpa: std.mem.Allocator,
    buf: DeviceBuffer,
    layers: []GpuLayer,
    rank: u32,
    width: usize,
    flags: c_int,
    is_noop: bool,
    decode_only: bool,
    runtime_digest: [64]u8,

    pub fn deinit(self: *GpuVector) void {
        self.buf.free();
        self.gpa.free(self.layers);
    }

    pub fn findLayer(self: *const GpuVector, layer_id: u32) ?*const GpuLayer {
        var lo: usize = 0;
        var hi: usize = self.layers.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const id = self.layers[mid].layer_id;
            if (id == layer_id) return &self.layers[mid];
            if (id < layer_id) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    /// Upload any `glp_v4.ControlVector`-shaped struct into one contiguous GPU buffer.
    pub fn upload(gpa: std.mem.Allocator, d: *const Driver, s: Stream, cv: anytype) !GpuVector {
        const alignUp = struct {
            fn f(x: usize) usize {
                return (x + 255) & ~@as(usize, 255);
            }
        }.f;

        var total: usize = 0;
        for (cv.layers) |l| {
            total = alignUp(total) + l.dirs.len * 4;
            if (l.probes) |p| total = alignUp(total) + p.len * 4;
            total = alignUp(total) + l.alphas.len * 4;
            if (l.biases) |b| total = alignUp(total) + b.len * 4;
        }
        const alloc_bytes = @max(total, 256);
        var buf = try DeviceBuffer.alloc(d, alloc_bytes);
        errdefer buf.free();

        const host = try gpa.alloc(u8, alloc_bytes);
        defer gpa.free(host);
        @memset(host, 0);

        const layers = try gpa.alloc(GpuLayer, cv.layers.len);
        errdefer gpa.free(layers);

        var off: usize = 0;
        for (cv.layers, layers) |l, *dst| {
            off = alignUp(off);
            const dirs_ptr = buf.ptr + off;
            @memcpy(host[off..][0 .. l.dirs.len * 4], std.mem.sliceAsBytes(l.dirs));
            off += l.dirs.len * 4;

            var probes_ptr: u64 = 0;
            if (l.probes) |p| {
                off = alignUp(off);
                probes_ptr = buf.ptr + off;
                @memcpy(host[off..][0 .. p.len * 4], std.mem.sliceAsBytes(p));
                off += p.len * 4;
            }

            off = alignUp(off);
            const alphas_ptr = buf.ptr + off;
            @memcpy(host[off..][0 .. l.alphas.len * 4], std.mem.sliceAsBytes(l.alphas));
            off += l.alphas.len * 4;

            var biases_ptr: u64 = 0;
            if (l.biases) |b| {
                off = alignUp(off);
                biases_ptr = buf.ptr + off;
                @memcpy(host[off..][0 .. b.len * 4], std.mem.sliceAsBytes(b));
                off += b.len * 4;
            }

            dst.* = .{
                .layer_id = l.layer_id,
                .dirs = dirs_ptr,
                .probes = probes_ptr,
                .alphas = alphas_ptr,
                .biases = biases_ptr,
                .tau = l.tau,
            };
        }

        try d.check(d.api.cuMemcpyHtoDAsync_v2(buf.ptr, host.ptr, host.len, s.handle), "cuMemcpyHtoDAsync(cvec)");
        try s.synchronize();

        return .{
            .gpa = gpa,
            .buf = buf,
            .layers = layers,
            .rank = cv.rank,
            .width = cv.width,
            .flags = packFlags(cv.mode == .project, @intFromEnum(cv.stream_convention), cv.clamp == .relu, cv.preserve_norm),
            .is_noop = cv.is_noop,
            .decode_only = cv.apply_scope == .decode_only,
            .runtime_digest = cv.runtime_digest,
        };
    }
};

/// Active per-forward capture request passed into a family's layer loop.
pub const CapturePlan = struct {
    /// Device pointer to chunk-local `i32` row indices to capture in this forward pass.
    row_indices_dev: u64,
    num_pos: usize,
    /// Flat device staging buffer `[num_selected_layers, total_positions, out_dim]` f32.
    out_dev: u64,
    /// Offset in positions (`pos0`) for this chunk inside the total prompt capture buffer.
    pos_offset: usize,
    total_positions: usize,
    /// Sorted layer indices to capture.
    layers: []const u32,
    /// 0=mean, 1=per_stream, 2=concat, 3=single
    stream_mode: u8,
    out_dim: usize,

    pub fn layerSlot(self: *const CapturePlan, layer_id: u32) ?usize {
        var lo: usize = 0;
        var hi: usize = self.layers.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const id = self.layers[mid];
            if (id == layer_id) return mid;
            if (id < layer_id) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    /// Device pointer to write `[num_pos, out_dim]` f32 for `layer_slot` at `pos_offset`.
    pub fn slicePtr(self: *const CapturePlan, layer_slot: usize) u64 {
        const elem_off = (layer_slot * self.total_positions + self.pos_offset) * self.out_dim;
        return self.out_dev + @as(u64, elem_off) * 4;
    }
};

/// Active per-forward control-vector + capture hook passed into a CUDA family forward pass.
pub const Hook = struct {
    ops: *const Ops,
    /// Optional single vector applied to all rows (or slice of per-segment vectors when mixed).
    vec: ?*const GpuVector = null,
    /// Optional per-segment steering for concurrent multi-stream batches (overrides `vec` when non-empty).
    seg_vecs: []const SegVec = &.{},
    /// For decode_only vectors: minimum global position to steer (-1 = steer all positions).
    steer_from_pos: i32 = -1,
    /// Device pointer to `i32` per-row global positions (optional, used when steer_from_pos >= 0).
    row_pos_dev: u64 = 0,
    /// Optional capture plan active on this forward pass.
    capture: ?*const CapturePlan = null,

    pub const SegVec = struct {
        row0: usize,
        rows: usize,
        vec: ?*const GpuVector,
        steer_from_pos: i32 = -1,
    };

    pub fn anyActive(self: *const Hook) bool {
        if (self.capture != null) return true;
        if (self.vec) |v| if (!v.is_noop) return true;
        for (self.seg_vecs) |sv| if (sv.vec) |v| if (!v.is_noop) return true;
        return false;
    }

    pub fn activeAtLayer(self: *const Hook, layer_id: u32) bool {
        if (self.capture) |cap| if (cap.layerSlot(layer_id) != null) return true;
        if (self.vec) |v| if (!v.is_noop and v.findLayer(layer_id) != null) return true;
        for (self.seg_vecs) |sv| if (sv.vec) |v| if (!v.is_noop and v.findLayer(layer_id) != null) return true;
        return false;
    }

    /// Execute post-layer hook on BF16 residual `h` with optional pending BF16 delta `r`.
    /// Returns true if `r` was materialized into `h` (so the caller should pass `null` as delta to the next norm).
    pub fn runBf16(
        self: *const Hook,
        s: Stream,
        layer_id: u32,
        h: u64,
        r: ?u64,
        rows: usize,
        num_streams: usize,
        hidden: usize,
    ) !bool {
        if (!self.activeAtLayer(layer_id)) return false;
        const row_bytes: u64 = @as(u64, num_streams) * @as(u64, hidden) * 2;
        var materialized = false;

        // 1. Apply control vector FIRST (mandatory capture-after-apply ordering!).
        if (self.seg_vecs.len > 0) {
            for (self.seg_vecs) |sv| {
                const h_seg = h + @as(u64, sv.row0) * row_bytes;
                const r_seg: u64 = if (r) |rp| rp + @as(u64, sv.row0) * row_bytes else 0;
                const pos_seg: u64 = if (self.row_pos_dev != 0) self.row_pos_dev + @as(u64, sv.row0) * 4 else 0;
                if (sv.vec) |v| {
                    if (!v.is_noop) {
                        if (v.findLayer(layer_id)) |gl| {
                            try self.ops.applyBf16(s, h_seg, r_seg, gl, v.rank, v.flags, pos_seg, sv.rows, num_streams, hidden, sv.steer_from_pos);
                            materialized = true;
                            continue;
                        }
                    }
                }
                if (r != null) {
                    // Still materialize h += r for unsteered segments so caller can drop r uniformly.
                    try self.ops.materializeBf16(s, h_seg, r_seg, sv.rows, num_streams, hidden);
                    materialized = true;
                }
            }
        } else if (self.vec) |v| {
            if (!v.is_noop) {
                if (v.findLayer(layer_id)) |gl| {
                    try self.ops.applyBf16(s, h, r orelse 0, gl, v.rank, v.flags, self.row_pos_dev, rows, num_streams, hidden, self.steer_from_pos);
                    materialized = true;
                }
            }
        }

        // 2. Capture AFTER apply.
        if (self.capture) |cap| {
            if (cap.layerSlot(layer_id)) |slot| {
                if (cap.num_pos > 0) {
                    const cap_r: u64 = if (materialized) 0 else (r orelse 0);
                    try self.ops.captureBf16(s, h, cap_r, cap.row_indices_dev, cap.slicePtr(slot), cap.num_pos, num_streams, hidden, cap.stream_mode);
                }
            }
        }
        return materialized;
    }

    /// Execute post-layer hook on FP32 residual `h` with optional pending FP32 delta `r`.
    pub fn runF32(
        self: *const Hook,
        s: Stream,
        layer_id: u32,
        h: u64,
        r: ?u64,
        rows: usize,
        num_streams: usize,
        hidden: usize,
    ) !bool {
        if (!self.activeAtLayer(layer_id)) return false;
        const row_bytes: u64 = @as(u64, num_streams) * @as(u64, hidden) * 4;
        var materialized = false;

        if (self.seg_vecs.len > 0) {
            for (self.seg_vecs) |sv| {
                const h_seg = h + @as(u64, sv.row0) * row_bytes;
                const r_seg: u64 = if (r) |rp| rp + @as(u64, sv.row0) * row_bytes else 0;
                const pos_seg: u64 = if (self.row_pos_dev != 0) self.row_pos_dev + @as(u64, sv.row0) * 4 else 0;
                if (sv.vec) |v| {
                    if (!v.is_noop) {
                        if (v.findLayer(layer_id)) |gl| {
                            try self.ops.applyF32(s, h_seg, r_seg, gl, v.rank, v.flags, pos_seg, sv.rows, num_streams, hidden, sv.steer_from_pos);
                            materialized = true;
                            continue;
                        }
                    }
                }
                if (r != null) {
                    try self.ops.materializeF32(s, h_seg, r_seg, sv.rows, num_streams, hidden);
                    materialized = true;
                }
            }
        } else if (self.vec) |v| {
            if (!v.is_noop) {
                if (v.findLayer(layer_id)) |gl| {
                    try self.ops.applyF32(s, h, r orelse 0, gl, v.rank, v.flags, self.row_pos_dev, rows, num_streams, hidden, self.steer_from_pos);
                    materialized = true;
                }
            }
        }

        if (self.capture) |cap| {
            if (cap.layerSlot(layer_id)) |slot| {
                if (cap.num_pos > 0) {
                    const cap_r: u64 = if (materialized) 0 else (r orelse 0);
                    try self.ops.captureF32(s, h, cap_r, cap.row_indices_dev, cap.slicePtr(slot), cap.num_pos, num_streams, hidden, cap.stream_mode);
                }
            }
        }
        return materialized;
    }
};

fn launchArgs(f: Function, cfg: launch_.Config, s: Stream, tuple: anytype) !void {
    var a: launch_.Args = .{};
    inline for (tuple) |v| a.add(v);
    return launch_.launch(f, cfg, s, &a);
}

pub const Ops = struct {
    mod: Module,
    apply_bf16_fn: Function,
    apply_f32_fn: Function,
    capture_bf16_fn: Function,
    capture_f32_fn: Function,

    pub fn load(d: *const Driver) !Ops {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.control_vector);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .apply_bf16_fn = try mod.function("tf_cvec_apply_bf16"),
            .apply_f32_fn = try mod.function("tf_cvec_apply_f32"),
            .capture_bf16_fn = try mod.function("tf_cvec_capture_bf16"),
            .capture_f32_fn = try mod.function("tf_cvec_capture_f32"),
        };
    }

    pub fn unload(self: *Ops) void {
        self.mod.unload();
    }

    pub fn applyBf16(
        self: *const Ops,
        s: Stream,
        h: u64,
        r: u64,
        gl: *const GpuLayer,
        rank: u32,
        flags: c_int,
        row_pos: u64,
        rows: usize,
        num_streams: usize,
        hidden: usize,
        steer_from_pos: i32,
    ) !void {
        if (rows == 0) return;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } };
        try launchArgs(self.apply_bf16_fn, cfg, s, .{
            h,
            r,
            gl.dirs,
            gl.probes,
            gl.alphas,
            gl.biases,
            row_pos,
            @as(c_int, @intCast(rows)),
            @as(c_int, @intCast(num_streams)),
            @as(c_int, @intCast(hidden)),
            @as(c_int, @intCast(rank)),
            flags,
            gl.tau,
            @as(c_int, steer_from_pos),
        });
    }

    pub fn materializeBf16(self: *const Ops, s: Stream, h: u64, r: u64, rows: usize, num_streams: usize, hidden: usize) !void {
        if (rows == 0 or r == 0) return;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } };
        try launchArgs(self.apply_bf16_fn, cfg, s, .{
            h,
            r,
            @as(u64, 0),
            @as(u64, 0),
            @as(u64, 0),
            @as(u64, 0),
            @as(u64, 0),
            @as(c_int, @intCast(rows)),
            @as(c_int, @intCast(num_streams)),
            @as(c_int, @intCast(hidden)),
            @as(c_int, 0),
            @as(c_int, 0),
            @as(f32, 0.0),
            @as(c_int, -1),
        });
    }

    pub fn applyF32(
        self: *const Ops,
        s: Stream,
        h: u64,
        r: u64,
        gl: *const GpuLayer,
        rank: u32,
        flags: c_int,
        row_pos: u64,
        rows: usize,
        num_streams: usize,
        hidden: usize,
        steer_from_pos: i32,
    ) !void {
        if (rows == 0) return;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } };
        try launchArgs(self.apply_f32_fn, cfg, s, .{
            h,
            r,
            gl.dirs,
            gl.probes,
            gl.alphas,
            gl.biases,
            row_pos,
            @as(c_int, @intCast(rows)),
            @as(c_int, @intCast(num_streams)),
            @as(c_int, @intCast(hidden)),
            @as(c_int, @intCast(rank)),
            flags,
            gl.tau,
            @as(c_int, steer_from_pos),
        });
    }

    pub fn materializeF32(self: *const Ops, s: Stream, h: u64, r: u64, rows: usize, num_streams: usize, hidden: usize) !void {
        if (rows == 0 or r == 0) return;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } };
        try launchArgs(self.apply_f32_fn, cfg, s, .{
            h,
            r,
            @as(u64, 0),
            @as(u64, 0),
            @as(u64, 0),
            @as(u64, 0),
            @as(u64, 0),
            @as(c_int, @intCast(rows)),
            @as(c_int, @intCast(num_streams)),
            @as(c_int, @intCast(hidden)),
            @as(c_int, 0),
            @as(c_int, 0),
            @as(f32, 0.0),
            @as(c_int, -1),
        });
    }

    pub fn captureBf16(
        self: *const Ops,
        s: Stream,
        h: u64,
        r: u64,
        row_indices: u64,
        out: u64,
        num_pos: usize,
        num_streams: usize,
        hidden: usize,
        stream_mode: u8,
    ) !void {
        if (num_pos == 0) return;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(num_pos) }, .block = .{ .x = threads } };
        try launchArgs(self.capture_bf16_fn, cfg, s, .{
            h,
            r,
            row_indices,
            out,
            @as(c_int, @intCast(num_pos)),
            @as(c_int, @intCast(num_streams)),
            @as(c_int, @intCast(hidden)),
            @as(c_int, stream_mode),
        });
    }

    pub fn captureF32(
        self: *const Ops,
        s: Stream,
        h: u64,
        r: u64,
        row_indices: u64,
        out: u64,
        num_pos: usize,
        num_streams: usize,
        hidden: usize,
        stream_mode: u8,
    ) !void {
        if (num_pos == 0) return;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(num_pos) }, .block = .{ .x = threads } };
        try launchArgs(self.capture_f32_fn, cfg, s, .{
            h,
            r,
            row_indices,
            out,
            @as(c_int, @intCast(num_pos)),
            @as(c_int, @intCast(num_streams)),
            @as(c_int, @intCast(hidden)),
            @as(c_int, stream_mode),
        });
    }
};

/// Lazy-loaded `Ops` + pointer-stable GPU upload cache keyed by `runtime_digest`.
pub const GpuCache = struct {
    ops: ?Ops = null,
    items: std.ArrayList(*GpuVector) = .empty,
    max_entries: usize = 32,

    pub fn deinit(self: *GpuCache, gpa: std.mem.Allocator) void {
        for (self.items.items) |v| {
            v.deinit();
            gpa.destroy(v);
        }
        self.items.deinit(gpa);
        if (self.ops) |*o| o.unload();
        self.ops = null;
    }

    pub fn getOps(self: *GpuCache, d: *const Driver) !*const Ops {
        if (self.ops == null) {
            self.ops = try Ops.load(d);
        }
        return &self.ops.?;
    }

    pub fn find(self: *const GpuCache, digest: [64]u8) ?*const GpuVector {
        for (self.items.items) |v| {
            if (std.mem.eql(u8, &v.runtime_digest, &digest)) return v;
        }
        return null;
    }

    pub fn putVector(self: *GpuCache, gpa: std.mem.Allocator, vec: GpuVector) !*const GpuVector {
        for (self.items.items) |v| {
            if (std.mem.eql(u8, &v.runtime_digest, &vec.runtime_digest)) {
                var drop_v = vec;
                drop_v.deinit();
                return v;
            }
        }
        if (self.items.items.len >= self.max_entries) {
            const evicted = self.items.orderedRemove(0);
            evicted.deinit();
            gpa.destroy(evicted);
        }
        const ptr = try gpa.create(GpuVector);
        errdefer gpa.destroy(ptr);
        ptr.* = vec;
        try self.items.append(gpa, ptr);
        return ptr;
    }

    /// Retrieve cached GPU vector by `runtime_digest`, or upload and cache a new heap-pinned copy.
    pub fn getOrUpload(
        self: *GpuCache,
        gpa: std.mem.Allocator,
        d: *const Driver,
        s: Stream,
        cv: anytype,
    ) !*const GpuVector {
        if (self.find(cv.runtime_digest)) |v| return v;
        var vec = try GpuVector.upload(gpa, d, s, cv);
        errdefer vec.deinit();
        return self.putVector(gpa, vec);
    }
};
