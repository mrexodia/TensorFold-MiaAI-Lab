//! Full GLP v1-v5 + llama.cpp additive control-vector loader, fail-closed validator, and runtime digest.
//!
//! Implements the GLP specification (`docs/spec/GLP.md`, spec_version 1..5) and Hademarus Protocol v1
//! fail-closed conformance rules using `glp_container.zig` (GGUF v3).

const std = @import("std");
const gguf = @import("glp_container.zig");

pub const Error = error{BadControlVector} || std.mem.Allocator.Error;

pub const Mode = enum(u8) {
    add = 0,
    project = 1,

    pub fn name(self: Mode) []const u8 {
        return switch (self) {
            .add => "add",
            .project => "project",
        };
    }
};

pub const Layout = enum(u8) {
    glp = 0,
    llama_cpp = 1,

    pub fn name(self: Layout) []const u8 {
        return switch (self) {
            .glp => "glp",
            .llama_cpp => "llama_cpp",
        };
    }
};

pub const Clamp = enum(u8) {
    none = 0,
    relu = 1,

    pub fn name(self: Clamp) []const u8 {
        return switch (self) {
            .none => "none",
            .relu => "relu",
        };
    }
};

pub const StreamConvention = enum(u8) {
    mean = 0,
    per_stream = 1,
    concat = 2,
    single = 3,

    pub fn name(self: StreamConvention) []const u8 {
        return switch (self) {
            .mean => "mean",
            .per_stream => "per_stream",
            .concat => "concat",
            .single => "single",
        };
    }

    pub fn parse(s: []const u8) ?StreamConvention {
        if (std.ascii.eqlIgnoreCase(s, "mean")) return .mean;
        if (std.ascii.eqlIgnoreCase(s, "per_stream")) return .per_stream;
        if (std.ascii.eqlIgnoreCase(s, "concat")) return .concat;
        if (std.ascii.eqlIgnoreCase(s, "single")) return .single;
        return null;
    }
};

pub const ApplyScope = enum(u8) {
    all = 0,
    decode_only = 1,

    pub fn name(self: ApplyScope) []const u8 {
        return switch (self) {
            .all => "all",
            .decode_only => "decode_only",
        };
    }
};

pub const residual_site = "residual_stream_post_layer";

pub const Why = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn set(self: *Why, comptime fmt: []const u8, args: anytype) void {
        var w: std.Io.Writer = .fixed(&self.buf);
        w.print(fmt, args) catch {};
        self.len = w.end;
    }

    pub fn text(self: *const Why) []const u8 {
        return self.buf[0..self.len];
    }
};

pub const ModelExpectation = struct {
    hidden_size: ?usize = null,
    num_streams: usize = 1,
    num_layers: ?usize = null,
    quant_sha256: []const u8 = "",
    kv_cache_quant: []const u8 = "",
};

/// One layer's steering operator: write directions [rank * width], optional oblique probes [rank * width],
/// per-direction effective alphas [rank], optional affine biases [rank], and per-layer ReLU threshold tau.
pub const LayerOp = struct {
    layer_id: u32,
    /// Unit-normalized (for `project`) or raw (for `add`) write directions, contiguous [rank, width].
    dirs: []const f32,
    /// Optional unnormalized oblique read probes, contiguous [rank, width]. Null when orthogonal (read == write).
    probes: ?[]const f32,
    /// Effective alphas: alpha_default * dir_scales[j] * layer_scales[L], length `rank`.
    alphas: []const f32,
    /// Optional affine reference biases subtracted before clamping, length `rank`. Null means all 0.
    biases: ?[]const f32,
    /// Effective ReLU clamp threshold tau for this layer (>= 0.0).
    tau: f32,
};

/// Validated GLP v1-v4 / llama.cpp control vector owning its arena-allocated arrays.
pub const ControlVector = struct {
    arena: std.heap.ArenaAllocator,
    layout: Layout,
    mode: Mode,
    spec_version: u32,
    rank: u32,
    width: usize,
    hook_point: []const u8,
    alpha_default: f32,
    clamp: Clamp,
    clamp_tau: f32,
    stream_convention: StreamConvention,
    apply_scope: ApplyScope,
    preserve_norm: bool,
    oblique: bool,
    /// True when every effective alpha is 0.0 (Conformance Item 10 bit-identical no-op).
    is_noop: bool,
    layers: []const LayerOp,
    /// Hex SHA-256 of direction tensors (64 lowercase hex chars).
    content_sha256: [64]u8,
    /// Hex SHA-256 of full runtime operator parameters (64 lowercase hex chars).
    runtime_digest: [64]u8,
    /// Non-fatal provenance warnings (high probe norm, missing orientation_margin under relu, env mismatch, etc.).
    warnings: []const []const u8,

    pub fn deinit(self: *ControlVector) void {
        self.arena.deinit();
    }

    pub fn findLayer(self: *const ControlVector, layer_id: u32) ?*const LayerOp {
        // Binary search on ascending layer_id.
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

    /// Return a cloned vector with scalar `alpha_override` replacing `alpha_default` (for `name:alpha` syntax).
    pub fn withAlphaOverride(self: *const ControlVector, gpa: std.mem.Allocator, alpha_override: f32) Error!ControlVector {
        if (!std.math.isFinite(alpha_override)) return error.BadControlVector;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const new_layers = try a.alloc(LayerOp, self.layers.len);
        const ratio: f64 = if (self.alpha_default != 0.0)
            @as(f64, alpha_override) / @as(f64, self.alpha_default)
        else
            0.0;
        var all_zero = true;
        for (self.layers, new_layers) |src, *dst| {
            const dirs = try a.dupe(f32, src.dirs);
            const probes = if (src.probes) |p| try a.dupe(f32, p) else null;
            const biases = if (src.biases) |b| try a.dupe(f32, b) else null;
            const alphas = try a.alloc(f32, src.alphas.len);
            for (src.alphas, alphas) |old_a, *new_a| {
                const v: f32 = if (self.alpha_default != 0.0)
                    @floatCast(@as(f64, old_a) * ratio)
                else
                    alpha_override;
                new_a.* = v;
                if (v != 0.0) all_zero = false;
            }
            dst.* = .{
                .layer_id = src.layer_id,
                .dirs = dirs,
                .probes = probes,
                .alphas = alphas,
                .biases = biases,
                .tau = src.tau,
            };
        }
        const warns = try a.alloc([]const u8, self.warnings.len);
        for (self.warnings, warns) |w, *dst| dst.* = try a.dupe(u8, w);

        const hp = try a.dupe(u8, self.hook_point);
        var out: ControlVector = .{
            .arena = arena,
            .layout = self.layout,
            .mode = self.mode,
            .spec_version = self.spec_version,
            .rank = self.rank,
            .width = self.width,
            .hook_point = hp,
            .alpha_default = alpha_override,
            .clamp = self.clamp,
            .clamp_tau = self.clamp_tau,
            .stream_convention = self.stream_convention,
            .apply_scope = self.apply_scope,
            .preserve_norm = self.preserve_norm,
            .oblique = self.oblique,
            .is_noop = all_zero,
            .layers = new_layers,
            .content_sha256 = self.content_sha256,
            .runtime_digest = undefined,
            .warnings = warns,
        };
        out.runtime_digest = computeRuntimeDigest(&out);
        return out;
    }

    /// Reference FP32 apply on CPU (matches `hademarus.formats.fixtures.reference_apply_fp32`).
    /// `h` has shape `[tokens, S, H]` (or `[tokens, 1, H]` when `num_streams == 1`), contiguous f32.
    pub fn applyCpu(self: *const ControlVector, h: []f32, tokens: usize, num_streams: usize, hidden: usize, layer_id: u32) void {
        if (self.is_noop) return;
        const op = self.findLayer(layer_id) orelse return;
        const rank: usize = self.rank;
        const w: usize = self.width;
        const row_stride = num_streams * hidden;
        std.debug.assert(h.len == tokens * row_stride);

        if (self.mode == .add) {
            if (self.stream_convention == .concat and num_streams > 1 and w == row_stride) {
                for (0..tokens) |t| {
                    const row = h[t * row_stride ..][0..row_stride];
                    for (0..rank) |j| {
                        const alpha = op.alphas[j];
                        if (alpha == 0.0) continue;
                        const d = op.dirs[j * w ..][0..w];
                        for (row, d) |*hv, dv| hv.* += alpha * dv;
                    }
                }
            } else {
                const s_end: usize = if (self.stream_convention == .single and num_streams > 1) 1 else num_streams;
                for (0..tokens) |t| {
                    for (0..s_end) |s| {
                        const row = h[(t * num_streams + s) * hidden ..][0..hidden];
                        for (0..rank) |j| {
                            const alpha = op.alphas[j];
                            if (alpha == 0.0) continue;
                            const d = op.dirs[j * w ..][0..w];
                            for (row, d) |*hv, dv| hv.* += alpha * dv;
                        }
                    }
                }
            }
            return;
        }

        // Project mode
        const read_dirs = op.probes orelse op.dirs;
        if (self.stream_convention == .concat and num_streams > 1 and w == row_stride) {
            for (0..tokens) |t| {
                applyProjectFlat(h[t * row_stride ..][0..row_stride], op.dirs, read_dirs, op.alphas, op.biases, op.tau, rank, w, self.clamp, self.preserve_norm);
            }
        } else if (self.stream_convention == .single and num_streams > 1) {
            for (0..tokens) |t| {
                applyProjectFlat(h[t * row_stride ..][0..hidden], op.dirs, read_dirs, op.alphas, op.biases, op.tau, rank, hidden, self.clamp, self.preserve_norm);
            }
        } else if (self.stream_convention == .per_stream and num_streams > 1) {
            for (0..tokens) |t| {
                for (0..num_streams) |s| {
                    applyProjectFlat(h[(t * num_streams + s) * hidden ..][0..hidden], op.dirs, read_dirs, op.alphas, op.biases, op.tau, rank, hidden, self.clamp, self.preserve_norm);
                }
            }
        } else if (num_streams > 1) {
            // mean: compute h_mean across streams, dot once, clamp once, subtract from every stream
            const inv_s: f32 = 1.0 / @as(f32, @floatFromInt(num_streams));
            for (0..tokens) |t| {
                const base = t * row_stride;
                // Compute coeffs against stream mean
                var coeffs_buf: [64]f32 = undefined;
                std.debug.assert(rank <= coeffs_buf.len);
                var any_active = false;
                for (0..rank) |j| {
                    const rd = read_dirs[j * hidden ..][0..hidden];
                    var dot: f32 = 0.0;
                    for (0..hidden) |c| {
                        var m: f32 = 0.0;
                        for (0..num_streams) |s| m += h[base + s * hidden + c];
                        m *= inv_s;
                        dot += m * rd[c];
                    }
                    if (op.biases) |bs| dot -= bs[j];
                    if (self.clamp == .relu) dot = @max(dot - op.tau, 0.0);
                    const eff = dot * op.alphas[j];
                    coeffs_buf[j] = eff;
                    if (eff != 0.0) any_active = true;
                }
                if (!any_active) continue;
                for (0..num_streams) |s| {
                    const row = h[base + s * hidden ..][0..hidden];
                    var old_sq: f64 = 0.0;
                    var new_sq: f64 = 0.0;
                    for (0..hidden) |c| {
                        const orig = row[c];
                        var delta: f32 = 0.0;
                        for (0..rank) |j| delta += coeffs_buf[j] * op.dirs[j * hidden + c];
                        const updated = orig - delta;
                        row[c] = updated;
                        if (self.preserve_norm) {
                            old_sq += @as(f64, orig) * @as(f64, orig);
                            new_sq += @as(f64, updated) * @as(f64, updated);
                        }
                    }
                    if (self.preserve_norm) {
                        const on = @sqrt(old_sq);
                        const nn = @max(@sqrt(new_sq), 1e-8);
                        const scale: f32 = @floatCast(on / nn);
                        if (std.math.isFinite(scale)) {
                            for (row) |*v| v.* *= scale;
                        }
                    }
                }
            }
        } else {
            // Single-stream (S == 1)
            for (0..tokens) |t| {
                applyProjectFlat(h[t * hidden ..][0..hidden], op.dirs, read_dirs, op.alphas, op.biases, op.tau, rank, hidden, self.clamp, self.preserve_norm);
            }
        }
    }
};

fn applyProjectFlat(
    row: []f32,
    dirs: []const f32,
    read_dirs: []const f32,
    alphas: []const f32,
    biases: ?[]const f32,
    tau: f32,
    rank: usize,
    width: usize,
    clamp: Clamp,
    preserve_norm: bool,
) void {
    var coeffs_buf: [64]f32 = undefined;
    std.debug.assert(rank <= coeffs_buf.len);
    var any_active = false;
    for (0..rank) |j| {
        const rd = read_dirs[j * width ..][0..width];
        var dot: f32 = 0.0;
        for (row, rd) |hv, rv| dot += hv * rv;
        if (biases) |bs| dot -= bs[j];
        if (clamp == .relu) dot = @max(dot - tau, 0.0);
        const eff = dot * alphas[j];
        coeffs_buf[j] = eff;
        if (eff != 0.0) any_active = true;
    }
    if (!any_active) return;

    var old_sq: f64 = 0.0;
    var new_sq: f64 = 0.0;
    for (0..width) |c| {
        const orig = row[c];
        var delta: f32 = 0.0;
        for (0..rank) |j| delta += coeffs_buf[j] * dirs[j * width + c];
        const updated = orig - delta;
        row[c] = updated;
        if (preserve_norm) {
            old_sq += @as(f64, orig) * @as(f64, orig);
            new_sq += @as(f64, updated) * @as(f64, updated);
        }
    }
    if (preserve_norm) {
        const on = @sqrt(old_sq);
        const nn = @sqrt(new_sq);
        if (on > 1e-6 and nn > 1e-6) {
            const scale: f32 = @floatCast(on / nn);
            if (std.math.isFinite(scale)) {
                for (row) |*v| v.* *= scale;
            }
        }
    }
}

fn refuse(why: *Why, comptime fmt: []const u8, args: anytype) Error {
    why.set(fmt, args);
    return error.BadControlVector;
}

const TensorId = struct { layer: u32, dir: u32 };

/// Parse `<prefix><L>` (dir=0) or `<prefix><L>.<j>` (dir=j). Returns null if prefix does not match.
fn parseIndexedTensorName(name: []const u8, prefix: []const u8) error{Malformed}!?TensorId {
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const tail = name[prefix.len..];
    if (tail.len == 0) return error.Malformed;
    if (std.mem.indexOfScalar(u8, tail, '.')) |dot| {
        const l_str = tail[0..dot];
        const j_str = tail[dot + 1 ..];
        if (l_str.len == 0 or j_str.len == 0) return error.Malformed;
        for (l_str) |ch| if (ch < '0' or ch > '9') return error.Malformed;
        for (j_str) |ch| if (ch < '0' or ch > '9') return error.Malformed;
        const layer = std.fmt.parseInt(u32, l_str, 10) catch return error.Malformed;
        const dir = std.fmt.parseInt(u32, j_str, 10) catch return error.Malformed;
        return .{ .layer = layer, .dir = dir };
    } else {
        for (tail) |ch| if (ch < '0' or ch > '9') return error.Malformed;
        const layer = std.fmt.parseInt(u32, tail, 10) catch return error.Malformed;
        return .{ .layer = layer, .dir = 0 };
    }
}

fn isValidHookPoint(hp: []const u8) bool {
    return std.mem.eql(u8, hp, residual_site) or
        std.mem.eql(u8, hp, "ffn_out_pre_residual") or
        std.mem.eql(u8, hp, "attn_out_pre_residual") or
        std.mem.eql(u8, hp, "hc_fold_pre_engram");
}

fn isFoldHookPoint(hp: []const u8) bool {
    return std.mem.eql(u8, hp, "hc_fold_pre_engram");
}

fn floatValue(v: gguf.Value) ?f64 {
    return switch (v) {
        .f32v => |x| @as(f64, x),
        .f64v => |x| x,
        .u8v => |x| @floatFromInt(x),
        .i8v => |x| @floatFromInt(x),
        .u16v => |x| @floatFromInt(x),
        .i16v => |x| @floatFromInt(x),
        .u32v => |x| @floatFromInt(x),
        .i32v => |x| @floatFromInt(x),
        .u64v => |x| @floatFromInt(x),
        .i64v => |x| @floatFromInt(x),
        else => null,
    };
}

fn boolValue(v: gguf.Value) ?bool {
    return switch (v) {
        .boolv => |b| b,
        .u8v => |x| x != 0,
        .u32v => |x| x != 0,
        else => null,
    };
}

fn strictBoolValue(v: gguf.Value) ?bool {
    return switch (v) {
        .boolv => |b| b,
        else => null,
    };
}

fn strictText(file: gguf.File, key: []const u8, why: *Why) Error!?[]const u8 {
    const v = file.find(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => return refuse(why, "{s} must be a string", .{key}),
    };
}

const RawTensorEntry = struct {
    layer: u32,
    dir: u32,
    raw: []const u8,
    values: []f32,
};

fn rawTensorLessThan(_: void, a: RawTensorEntry, b: RawTensorEntry) bool {
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.dir < b.dir;
}

const FloatPair = struct { layer: u32, val: f64 };
const IndexedFloat = struct { layer: u32, dir: u32, val: f64 };

fn parseLayerFloatMap(a: std.mem.Allocator, raw: []const u8, key_name: []const u8, why: *Why) Error![]FloatPair {
    var out: std.ArrayList(FloatPair) = .empty;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |item| {
        const tok = std.mem.trim(u8, item, " \t\r\n");
        if (tok.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, tok, ':') orelse
            return refuse(why, "{s}: malformed entry '{s}' (expected L:v)", .{ key_name, tok });
        const k_s = std.mem.trim(u8, tok[0..colon], " \t");
        const v_s = std.mem.trim(u8, tok[colon + 1 ..], " \t");
        const layer = std.fmt.parseInt(u32, k_s, 10) catch
            return refuse(why, "{s}: invalid layer index '{s}'", .{ key_name, k_s });
        const val = std.fmt.parseFloat(f64, v_s) catch
            return refuse(why, "{s}: invalid float '{s}'", .{ key_name, v_s });
        if (!std.math.isFinite(val))
            return refuse(why, "{s}: non-finite value at layer {d}", .{ key_name, layer });
        try out.append(a, .{ .layer = layer, .val = val });
    }
    return out.items;
}

fn parseIndexedFloatMap(
    a: std.mem.Allocator,
    raw: []const u8,
    rank: u32,
    key_name: []const u8,
    require_positive: bool,
    why: *Why,
) Error![]IndexedFloat {
    var out: std.ArrayList(IndexedFloat) = .empty;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |item| {
        const tok = std.mem.trim(u8, item, " \t\r\n");
        if (tok.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, tok, ':') orelse
            return refuse(why, "{s}: malformed entry '{s}' (expected L:v or L.j:v)", .{ key_name, tok });
        const k_s = std.mem.trim(u8, tok[0..colon], " \t");
        const v_s = std.mem.trim(u8, tok[colon + 1 ..], " \t");
        var layer: u32 = 0;
        var dir: u32 = 0;
        if (std.mem.indexOfScalar(u8, k_s, '.')) |dot| {
            layer = std.fmt.parseInt(u32, std.mem.trim(u8, k_s[0..dot], " \t"), 10) catch
                return refuse(why, "{s}: invalid layer index in '{s}'", .{ key_name, k_s });
            dir = std.fmt.parseInt(u32, std.mem.trim(u8, k_s[dot + 1 ..], " \t"), 10) catch
                return refuse(why, "{s}: invalid dir index in '{s}'", .{ key_name, k_s });
        } else {
            layer = std.fmt.parseInt(u32, k_s, 10) catch
                return refuse(why, "{s}: invalid layer index '{s}'", .{ key_name, k_s });
            dir = 0;
        }
        if (dir >= rank)
            return refuse(why, "{s}: direction index {d} out of range for rank={d}", .{ key_name, dir, rank });
        const val = std.fmt.parseFloat(f64, v_s) catch
            return refuse(why, "{s}: invalid float '{s}'", .{ key_name, v_s });
        if (!std.math.isFinite(val))
            return refuse(why, "{s}: non-finite value at '{s}'", .{ key_name, k_s });
        if (require_positive and val <= 0.0)
            return refuse(why, "{s}: value at '{s}' must be > 0 (got {d})", .{ key_name, k_s, val });
        try out.append(a, .{ .layer = layer, .dir = dir, .val = val });
    }
    return out.items;
}

/// Parse and validate a GGUF v3 control-vector buffer fail-closed per GLP v1-v4 + llama.cpp additive specs.
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8, expect: ModelExpectation, why: *Why) Error!ControlVector {
    if (bytes.len < 24) return refuse(why, "file is too short to be a GGUF v3 control vector", .{});

    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    // Scratch arena for intermediate parsing structures.
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const tmp = scratch_arena.allocator();

    var prob: gguf.Problem = .{};
    const file = gguf.parse(tmp, bytes, &prob) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (prob.text().len == 0) prob.set("truncated or invalid GGUF v3 container", .{});
        return refuse(why, "{s}", .{prob.text()});
    };

    // Detect GLP vs llama.cpp additive layout; reject pre-GLP dspark.* namespace.
    var has_glp_keys = false;
    for (file.entries) |e| {
        if (std.mem.startsWith(u8, e.key, "dspark.")) {
            return refuse(why, "pre-GLP dspark.* key '{s}' is not supported; re-export as glp.*", .{e.key});
        }
        if (std.mem.startsWith(u8, e.key, "glp.")) has_glp_keys = true;
    }

    const layout: Layout = if (has_glp_keys) .glp else .llama_cpp;
    var warnings: std.ArrayList([]const u8) = .empty;

    // 1. glp.mode (Conformance Items 1 & 2)
    var mode: Mode = .add;
    if (file.find("glp.mode")) |mv| {
        const ms = switch (mv) {
            .string => |s| s,
            else => return refuse(why, "glp.mode must be a string", .{}),
        };
        if (std.mem.eql(u8, ms, "project")) {
            mode = .project;
        } else if (std.mem.eql(u8, ms, "add")) {
            mode = .add;
        } else {
            return refuse(why, "unrecognised glp.mode='{s}' (expected 'project' or 'add')", .{ms});
        }
    } else if (has_glp_keys) {
        return refuse(why, "glp.* keys present without required glp.mode", .{});
    }

    // 2. glp.spec_version (Conformance Item 7)
    var spec_ver: u32 = if (has_glp_keys) 1 else 0;
    if (file.find("glp.spec_version") != null) {
        const v = file.num("glp.spec_version") orelse
            return refuse(why, "glp.spec_version must be an unsigned integer", .{});
        if (v < 1 or v > 5)
            return refuse(why, "Unsupported glp.spec_version={d} (supported: 1..5)", .{v});
        spec_ver = @intCast(v);
    }

    // 3. glp.hook_point & glp.derived_at (Conformance Items 3 & 8)
    const hook_point = (try strictText(file, "glp.hook_point", why)) orelse blk: {
        if (mode == .project) return refuse(why, "missing required glp.hook_point for project mode", .{});
        break :blk residual_site;
    };
    if (!isValidHookPoint(hook_point)) {
        return refuse(why, "unrecognised glp.hook_point='{s}'", .{hook_point});
    }
    if (isFoldHookPoint(hook_point) and spec_ver < 3) {
        return refuse(why, "glp.hook_point='{s}' requires glp.spec_version >= 3 (got {d})", .{ hook_point, spec_ver });
    }
    if (!std.mem.eql(u8, hook_point, residual_site)) {
        return refuse(why, "unsupported glp.hook_point='{s}'; this engine applies at '{s}'", .{ hook_point, residual_site });
    }
    if (try strictText(file, "glp.derived_at", why)) |derived_at| {
        if (!std.mem.eql(u8, derived_at, hook_point)) {
            try warnings.append(a, try std.fmt.allocPrint(a, "Transferred vector: glp.derived_at='{s}' != glp.hook_point='{s}'", .{ derived_at, hook_point }));
        }
    }

    // 4. glp.rank, glp.dir_scales, glp.layer_scales (Conformance Item 9)
    var rank: u32 = 1;
    if (file.find("glp.rank") != null) {
        const r = file.num("glp.rank") orelse return refuse(why, "glp.rank must be an unsigned integer", .{});
        if (r < 1 or r > 64) return refuse(why, "invalid glp.rank={d} (supported: 1..64)", .{r});
        rank = @intCast(r);
    }
    if (has_glp_keys and spec_ver == 1) {
        if (rank > 1 or file.find("glp.dir_scales") != null or file.find("glp.layer_scales") != null) {
            return refuse(why, "glp.rank > 1, glp.dir_scales, and glp.layer_scales require glp.spec_version >= 2", .{});
        }
    }

    const dir_scales = try tmp.alloc(f64, rank);
    @memset(dir_scales, 1.0);
    if (try strictText(file, "glp.dir_scales", why)) |ds_str| {
        var idx: usize = 0;
        var it = std.mem.splitScalar(u8, ds_str, ',');
        while (it.next()) |item| {
            const tok = std.mem.trim(u8, item, " \t\r\n");
            if (tok.len == 0) continue;
            if (idx >= rank) return refuse(why, "glp.dir_scales has more entries than glp.rank={d}", .{rank});
            const v = std.fmt.parseFloat(f64, tok) catch return refuse(why, "glp.dir_scales: invalid float '{s}'", .{tok});
            if (!std.math.isFinite(v)) return refuse(why, "glp.dir_scales contains non-finite value", .{});
            dir_scales[idx] = v;
            idx += 1;
        }
        if (idx != rank) return refuse(why, "glp.dir_scales has {d} entries, expected rank={d}", .{ idx, rank });
    }

    const layer_scale_pairs: []FloatPair = if (try strictText(file, "glp.layer_scales", why)) |ls_str|
        try parseLayerFloatMap(tmp, ls_str, "glp.layer_scales", why)
    else
        &.{};

    // 5. glp.alpha_default (0.0 is valid -> no-op!)
    var alpha_default: f32 = 1.0;
    if (file.find("glp.alpha_default")) |av| {
        const af = floatValue(av) orelse return refuse(why, "glp.alpha_default must be numeric", .{});
        if (!std.math.isFinite(af)) return refuse(why, "glp.alpha_default must be finite", .{});
        alpha_default = @floatCast(af);
    }

    // 6. glp.clamp (Conformance Item 11)
    const has_native_clamp = file.find("glp.clamp") != null;
    if (has_native_clamp and spec_ver < 4) {
        return refuse(why, "glp.clamp requires glp.spec_version >= 4 (got {d})", .{spec_ver});
    }
    const raw_clamp = (try strictText(file, "glp.clamp", why)) orelse
        (try strictText(file, "controlvector.projection_clamp", why));
    var clamp: Clamp = .none;
    if (raw_clamp) |cs_raw| {
        const cs = std.mem.trim(u8, cs_raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(cs, "none")) {
            clamp = .none;
        } else if (std.ascii.eqlIgnoreCase(cs, "relu")) {
            clamp = .relu;
        } else {
            return refuse(why, "unsupported glp.clamp='{s}' (expected 'none' or 'relu')", .{cs_raw});
        }
        if (clamp != .none and mode != .project) {
            return refuse(why, "glp.clamp='{s}' requires glp.mode='project'", .{cs_raw});
        }
    }

    // 7. glp.clamp_tau & glp.layer_taus (negative fails closed)
    var clamp_tau: f32 = 0.0;
    if (file.find("glp.clamp_tau") orelse file.find("controlvector.projection_tau")) |tv| {
        const tf = floatValue(tv) orelse return refuse(why, "glp.clamp_tau must be numeric", .{});
        if (!std.math.isFinite(tf) or tf < 0.0) {
            return refuse(why, "glp.clamp_tau must be finite and >= 0.0 (got {d})", .{tf});
        }
        clamp_tau = @floatCast(tf);
    }
    const raw_ltaus = (try strictText(file, "glp.layer_taus", why)) orelse
        (try strictText(file, "controlvector.layer_taus", why));
    const layer_tau_pairs: []FloatPair = if (raw_ltaus) |lt_str| blk: {
        const pairs = try parseLayerFloatMap(tmp, lt_str, "glp.layer_taus", why);
        for (pairs) |pair| {
            if (pair.val < 0.0) return refuse(why, "glp.layer_taus[{d}] must be >= 0.0 (got {d})", .{ pair.layer, pair.val });
        }
        break :blk pairs;
    } else &.{};

    // 8. glp.orientation_margin (Conformance Item 13)
    const orientation_entries: []IndexedFloat = if (try strictText(file, "glp.orientation_margin", why)) |om_str|
        try parseIndexedFloatMap(tmp, om_str, rank, "glp.orientation_margin", true, why)
    else blk: {
        if (clamp == .relu) {
            try warnings.append(a, try a.dupe(u8, "glp.clamp='relu' without glp.orientation_margin: row orientation is unattested"));
        }
        break :blk &.{};
    };

    // 9. glp.layer_biases (Conformance Item 15)
    const has_layer_biases = file.find("glp.layer_biases") != null;
    if (has_layer_biases) {
        if (spec_ver < 4) return refuse(why, "glp.layer_biases requires glp.spec_version >= 4 (got {d})", .{spec_ver});
        if (mode != .project) return refuse(why, "glp.layer_biases requires glp.mode='project'", .{});
    }
    const bias_entries: []IndexedFloat = if (try strictText(file, "glp.layer_biases", why)) |lb_str|
        try parseIndexedFloatMap(tmp, lb_str, rank, "glp.layer_biases", false, why)
    else
        &.{};

    // 10. preserve_norm & apply_scope (GLP v5 Conformance Items 17 & 18)
    var native_pn: ?bool = null;
    if (file.find("glp.preserve_norm")) |pv| {
        if (spec_ver < 5) {
            return refuse(why, "glp.preserve_norm requires glp.spec_version >= 5 (got {d})", .{spec_ver});
        }
        native_pn = strictBoolValue(pv) orelse return refuse(why, "glp.preserve_norm must be bool", .{});
    }
    var legacy_pn: ?bool = null;
    if (file.find("controlvector.preserve_norm")) |pv| {
        legacy_pn = boolValue(pv) orelse return refuse(why, "controlvector.preserve_norm must be bool", .{});
    }
    if (native_pn != null and legacy_pn != null and native_pn.? != legacy_pn.?) {
        return refuse(why, "Conflicting preserve_norm: glp.preserve_norm={} != controlvector.preserve_norm={}", .{ native_pn.?, legacy_pn.? });
    }
    const preserve_norm = native_pn orelse legacy_pn orelse false;
    if (preserve_norm and mode != .project) {
        return refuse(why, "preserve_norm=true requires glp.mode='project'", .{});
    }

    const parseScope = struct {
        fn run(raw: []const u8, key_name: []const u8, w: *Why) Error!ApplyScope {
            const sc = std.mem.trim(u8, raw, " \t\r\n");
            if (std.ascii.eqlIgnoreCase(sc, "all")) return .all;
            if (std.ascii.eqlIgnoreCase(sc, "decode_only")) return .decode_only;
            return refuse(w, "Unsupported {s}='{s}' (expected 'all' or 'decode_only')", .{ key_name, raw });
        }
    }.run;

    var native_scope: ?ApplyScope = null;
    if (try strictText(file, "glp.apply_scope", why)) |sc_raw| {
        if (spec_ver < 5) {
            return refuse(why, "glp.apply_scope requires glp.spec_version >= 5 (got {d})", .{spec_ver});
        }
        native_scope = try parseScope(sc_raw, "glp.apply_scope", why);
    }
    var legacy_scope: ?ApplyScope = null;
    if (try strictText(file, "controlvector.apply_scope", why)) |sc_raw| {
        legacy_scope = try parseScope(sc_raw, "controlvector.apply_scope", why);
    }
    if (native_scope != null and legacy_scope != null and native_scope.? != legacy_scope.?) {
        return refuse(why, "Conflicting apply_scope: glp.apply_scope='{s}' != controlvector.apply_scope='{s}'", .{ native_scope.?.name(), legacy_scope.?.name() });
    }
    const apply_scope = native_scope orelse legacy_scope orelse .all;

    // 11. Scan tensors: direction.* and probe.*
    var dir_entries: std.ArrayList(RawTensorEntry) = .empty;
    var probe_entries: std.ArrayList(RawTensorEntry) = .empty;
    var width: usize = 0;

    for (file.tensors) |t| {
        const dir_id = parseIndexedTensorName(t.name, "direction.") catch
            return refuse(why, "malformed direction tensor name '{s}'", .{t.name});
        const probe_id = if (dir_id == null)
            parseIndexedTensorName(t.name, "probe.") catch
                return refuse(why, "malformed probe tensor name '{s}'", .{t.name})
        else
            null;
        if (dir_id == null and probe_id == null) continue;

        if (probe_id != null) {
            if (spec_ver < 4) return refuse(why, "{s}: probe.* tensors require glp.spec_version >= 4", .{t.name});
            if (mode != .project) return refuse(why, "{s}: probe.* tensors require glp.mode='project'", .{t.name});
        }
        if (t.kind != gguf.f32_type) return refuse(why, "{s}: expected F32 dtype (got ggml type {d})", .{ t.name, t.kind });
        if (t.dims.len != 1 or t.dims[0] == 0) return refuse(why, "{s}: must be 1-D with non-zero width", .{t.name});
        const w_t: usize = @intCast(t.dims[0]);
        if (width == 0) width = w_t else if (width != w_t) {
            return refuse(why, "{s}: non-uniform tensor width {d} != {d}", .{ t.name, w_t, width });
        }
        const raw = file.bytesOf(t) orelse return refuse(why, "{s}: tensor bytes extend past end of file", .{t.name});
        const vals = try tmp.alloc(f32, w_t);
        var any_nonzero = false;
        for (vals, 0..) |*dst, idx| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little));
            if (!std.math.isFinite(v)) return refuse(why, "{s}: contains non-finite value", .{t.name});
            if (v != 0.0) any_nonzero = true;
            dst.* = v;
        }
        if (!any_nonzero) return refuse(why, "{s}: all-zero tensor is forbidden", .{t.name});

        if (dir_id) |id| {
            if (expect.num_layers) |nl| {
                if (id.layer >= nl) return refuse(why, "{s}: layer {d} >= model num_layers {d}", .{ t.name, id.layer, nl });
            }
            try dir_entries.append(tmp, .{ .layer = id.layer, .dir = id.dir, .raw = raw, .values = vals });
        } else if (probe_id) |id| {
            if (expect.num_layers) |nl| {
                if (id.layer >= nl) return refuse(why, "{s}: layer {d} >= model num_layers {d}", .{ t.name, id.layer, nl });
            }
            try probe_entries.append(tmp, .{ .layer = id.layer, .dir = id.dir, .raw = raw, .values = vals });
        }
    }

    if (dir_entries.items.len == 0) return refuse(why, "file contains no direction.<N> tensors", .{});
    std.mem.sort(RawTensorEntry, dir_entries.items, {}, rawTensorLessThan);
    for (dir_entries.items[1..], 1..) |cur, idx| {
        const prev = dir_entries.items[idx - 1];
        if (cur.layer == prev.layer and cur.dir == prev.dir) {
            return refuse(why, "duplicate direction tensor for layer {d}, dir {d}", .{ cur.layer, cur.dir });
        }
    }

    // Validate uniform rank and contiguous 0..rank-1 per layer.
    if (dir_entries.items.len % rank != 0) {
        return refuse(why, "direction tensor count ({d}) is not a multiple of glp.rank ({d})", .{ dir_entries.items.len, rank });
    }
    const num_steered_layers = dir_entries.items.len / rank;
    for (0..num_steered_layers) |li| {
        const base_layer = dir_entries.items[li * rank].layer;
        for (0..rank) |j| {
            const e = dir_entries.items[li * rank + j];
            if (e.layer != base_layer or e.dir != j) {
                return refuse(why, "layer {d}: direction indices are not contiguous 0..{d}", .{ base_layer, rank - 1 });
            }
        }
    }

    // Cross-check glp.layer_ids_zero_based if present.
    if (try strictText(file, "glp.layer_ids_zero_based", why)) |ids_str| {
        var idx: usize = 0;
        var it = std.mem.splitScalar(u8, ids_str, ',');
        while (it.next()) |item| {
            const tok = std.mem.trim(u8, item, " \t\r\n");
            if (tok.len == 0) continue;
            if (idx >= num_steered_layers) return refuse(why, "glp.layer_ids_zero_based lists more layers than tensors", .{});
            const id = std.fmt.parseInt(u32, tok, 10) catch return refuse(why, "glp.layer_ids_zero_based: invalid integer '{s}'", .{tok});
            if (id != dir_entries.items[idx * rank].layer) {
                return refuse(why, "glp.layer_ids_zero_based mismatch at index {d}: declared {d} != tensor {d}", .{ idx, id, dir_entries.items[idx * rank].layer });
            }
            idx += 1;
        }
        if (idx != num_steered_layers) {
            return refuse(why, "glp.layer_ids_zero_based lists {d} layers, file holds {d}", .{ idx, num_steered_layers });
        }
    }

    // 12. Validate glp.stream_convention and width against expected model geometry (Conformance Item 12)
    const has_native_stream = file.find("glp.stream_convention") != null;
    if (has_native_stream and spec_ver < 4) {
        return refuse(why, "glp.stream_convention requires glp.spec_version >= 4 (got {d})", .{spec_ver});
    }
    var stream_conv: StreamConvention = if (expect.num_streams == 1) .single else .mean;
    if (try strictText(file, "glp.stream_convention", why)) |sc_raw| {
        stream_conv = StreamConvention.parse(std.mem.trim(u8, sc_raw, " \t\r\n")) orelse
            return refuse(why, "unrecognised glp.stream_convention='{s}'", .{sc_raw});
    } else if ((try strictText(file, "controlvector.env.stream_convention", why)) orelse (try strictText(file, "cvec.env.stream_convention", why))) |sc_raw| {
        if (StreamConvention.parse(std.mem.trim(u8, sc_raw, " \t\r\n"))) |parsed| stream_conv = parsed;
    } else if (expect.hidden_size) |eh| {
        if (expect.num_streams > 1 and width == eh * expect.num_streams) {
            return refuse(why, "direction width {d} == S*H requires explicit glp.stream_convention='concat'", .{width});
        }
    }
    if (expect.hidden_size) |eh| {
        const expected_concat = eh * expect.num_streams;
        if (expect.num_streams > 1) {
            if (width != eh and width != expected_concat) {
                return refuse(why, "direction width {d} does not match model hidden={d} or S*H={d}", .{ width, eh, expected_concat });
            }
            if (width == expected_concat and stream_conv != .concat) {
                return refuse(why, "direction width {d} equals S*H but glp.stream_convention='{s}' (expected 'concat')", .{ width, stream_conv.name() });
            }
            if (width == eh and stream_conv == .concat) {
                return refuse(why, "glp.stream_convention='concat' requires width S*H={d}, got {d}", .{ expected_concat, width });
            }
        } else {
            if (width != eh) {
                return refuse(why, "direction width {d} does not match model hidden_size={d}", .{ width, eh });
            }
        }
    }

    // 13. Validate probe.* parity and orphan glp.probe_sha256 (Conformance Item 14)
    const has_probes = probe_entries.items.len > 0;
    const declared_probe_sha = try strictText(file, "glp.probe_sha256", why);
    if (!has_probes and declared_probe_sha != null) {
        return refuse(why, "orphan glp.probe_sha256 declared without any probe.* tensors", .{});
    }
    if (has_probes) {
        std.mem.sort(RawTensorEntry, probe_entries.items, {}, rawTensorLessThan);
        if (probe_entries.items.len != dir_entries.items.len) {
            return refuse(why, "probe.* tensor count ({d}) != direction.* tensor count ({d})", .{ probe_entries.items.len, dir_entries.items.len });
        }
        for (dir_entries.items, probe_entries.items) |de, pe| {
            if (de.layer != pe.layer or de.dir != pe.dir) {
                return refuse(why, "probe.* (layer {d}, dir {d}) does not match direction.* (layer {d}, dir {d})", .{ pe.layer, pe.dir, de.layer, de.dir });
            }
        }
    }

    // 14. Verify glp.content_sha256 & glp.probe_sha256 over raw <f4 bytes before normalization
    var h_dirs: std.crypto.hash.sha2.Sha256 = .init(.{});
    for (dir_entries.items) |de| h_dirs.update(de.raw);
    var sha_dirs_bytes: [32]u8 = undefined;
    var h_unified = h_dirs;
    h_dirs.final(&sha_dirs_bytes);
    const sha_dirs_hex = std.fmt.bytesToHex(sha_dirs_bytes, .lower);

    var sha_probes_hex: [64]u8 = undefined;
    if (has_probes) {
        var h_probes: std.crypto.hash.sha2.Sha256 = .init(.{});
        for (probe_entries.items) |pe| {
            h_probes.update(pe.raw);
            h_unified.update(pe.raw);
        }
        var sha_probes_bytes: [32]u8 = undefined;
        h_probes.final(&sha_probes_bytes);
        sha_probes_hex = std.fmt.bytesToHex(sha_probes_bytes, .lower);

        if (declared_probe_sha) |decl_p| {
            if (!std.ascii.eqlIgnoreCase(decl_p, &sha_probes_hex)) {
                return refuse(why, "glp.probe_sha256 mismatch (declared {s} != computed {s})", .{ decl_p[0..@min(decl_p.len, 16)], sha_probes_hex[0..16] });
            }
        }
    }

    var sha_unified_bytes: [32]u8 = undefined;
    h_unified.final(&sha_unified_bytes);
    const sha_unified_hex = std.fmt.bytesToHex(sha_unified_bytes, .lower);

    if (try strictText(file, "glp.content_sha256", why)) |decl_c| {
        const matches_unified = std.ascii.eqlIgnoreCase(decl_c, &sha_unified_hex);
        const matches_legacy_dirs = has_probes and declared_probe_sha != null and std.ascii.eqlIgnoreCase(decl_c, &sha_dirs_hex);
        if (!matches_unified and !matches_legacy_dirs) {
            return refuse(why, "glp.content_sha256 mismatch (declared {s} != computed {s})", .{ decl_c[0..@min(decl_c.len, 16)], sha_unified_hex[0..16] });
        }
    }

    // 15. Validate referenced layers in layer_scales, layer_taus, orientation_margin, layer_biases
    const layerExists = struct {
        fn check(entries: []const RawTensorEntry, rk: u32, lid: u32) bool {
            const n = entries.len / rk;
            for (0..n) |li| if (entries[li * rk].layer == lid) return true;
            return false;
        }
    }.check;

    for (layer_scale_pairs) |p| {
        if (!layerExists(dir_entries.items, rank, p.layer))
            return refuse(why, "glp.layer_scales references missing layer {d}", .{p.layer});
    }
    for (layer_tau_pairs) |p| {
        if (!layerExists(dir_entries.items, rank, p.layer))
            return refuse(why, "glp.layer_taus references missing layer {d}", .{p.layer});
    }
    for (orientation_entries) |e| {
        if (!layerExists(dir_entries.items, rank, e.layer))
            return refuse(why, "glp.orientation_margin references missing layer {d}", .{e.layer});
    }
    for (bias_entries) |e| {
        if (!layerExists(dir_entries.items, rank, e.layer))
            return refuse(why, "glp.layer_biases references missing layer {d}", .{e.layer});
    }
    // Check full 0..rank-1 coverage for any listed layer in layer_biases and orientation_margin.
    if (rank > 1) {
        try verifyFullRankCoverage(bias_entries, rank, "glp.layer_biases", why);
        try verifyFullRankCoverage(orientation_entries, rank, "glp.orientation_margin", why);
    }

    // 16. Build per-layer operators, verify orthonormality (rank > 1) and biorthogonality (oblique probes)
    if (mode == .project and rank > 1) {
        const ortho_val = file.find("glp.orthonormal") orelse
            return refuse(why, "glp.rank={d} requires glp.orthonormal=true", .{rank});
        if (!(boolValue(ortho_val) orelse false)) {
            return refuse(why, "glp.rank={d} requires glp.orthonormal=true", .{rank});
        }
    }

    const out_layers = try a.alloc(LayerOp, num_steered_layers);
    var max_probe_norm: f64 = 0.0;
    var all_zero_alpha = true;

    for (0..num_steered_layers) |li| {
        const layer_id = dir_entries.items[li * rank].layer;
        const dirs_f32 = try a.alloc(f32, rank * width);
        const dirs_f64 = try tmp.alloc(f64, rank * width);

        for (0..rank) |j| {
            const src = dir_entries.items[li * rank + j].values;
            var norm_sq: f64 = 0.0;
            for (src) |v| norm_sq += @as(f64, v) * @as(f64, v);
            const norm = @sqrt(norm_sq);
            if (!(norm > 1e-12) or !std.math.isFinite(norm)) {
                return refuse(why, "layer {d} dir {d} has degenerate norm", .{ layer_id, j });
            }
            for (0..width) |c| {
                const v64: f64 = if (mode == .project) @as(f64, src[c]) / norm else @as(f64, src[c]);
                dirs_f64[j * width + c] = v64;
                dirs_f32[j * width + c] = @floatCast(v64);
            }
        }

        // Rank > 1 orthonormality check in float64
        if (mode == .project and rank > 1) {
            for (0..rank) |ja| {
                for (ja + 1 .. rank) |jb| {
                    var dot: f64 = 0.0;
                    for (0..width) |c| dot += dirs_f64[ja * width + c] * dirs_f64[jb * width + c];
                    if (@abs(dot) > 1e-3 or !std.math.isFinite(dot)) {
                        return refuse(why, "layer {d} basis not orthonormal (|cos(d{d},d{d})|={d:.4} > 1e-3)", .{ layer_id, ja, jb, @abs(dot) });
                    }
                }
            }
        }

        // Optional oblique probes: do NOT normalize; check biorthogonality max |W V^T - I| <= 1e-3 in float64
        var probes_f32: ?[]f32 = null;
        if (has_probes) {
            const pf = try a.alloc(f32, rank * width);
            for (0..rank) |j| {
                const src = probe_entries.items[li * rank + j].values;
                var p_norm_sq: f64 = 0.0;
                for (0..width) |c| {
                    pf[j * width + c] = src[c];
                    p_norm_sq += @as(f64, src[c]) * @as(f64, src[c]);
                }
                const pn = @sqrt(p_norm_sq);
                if (pn > max_probe_norm) max_probe_norm = pn;

                for (0..rank) |jb| {
                    var dot: f64 = 0.0;
                    for (0..width) |c| dot += @as(f64, src[c]) * dirs_f64[jb * width + c];
                    const target: f64 = if (j == jb) 1.0 else 0.0;
                    const err = @abs(dot - target);
                    if (!std.math.isFinite(err) or err > 1e-3) {
                        return refuse(why, "layer {d} oblique probe fails biorthogonality (|W[{d}]·V[{d}] - {d}|={d:.4} > 1e-3)", .{ layer_id, j, jb, target, err });
                    }
                }
            }
            probes_f32 = pf;
        }

        // Layer scale & effective alphas
        var l_scale: f64 = 1.0;
        for (layer_scale_pairs) |p| if (p.layer == layer_id) {
            l_scale = p.val;
        };
        const alphas = try a.alloc(f32, rank);
        for (0..rank) |j| {
            const eff: f32 = @floatCast(@as(f64, alpha_default) * dir_scales[j] * l_scale);
            alphas[j] = eff;
            if (eff != 0.0) all_zero_alpha = false;
        }

        // Layer tau
        var l_tau: f32 = clamp_tau;
        for (layer_tau_pairs) |p| if (p.layer == layer_id) {
            l_tau = @floatCast(p.val);
        };

        // Layer biases (null if layer not listed)
        var biases_f32: ?[]f32 = null;
        var has_this_bias = false;
        for (bias_entries) |be| if (be.layer == layer_id) {
            has_this_bias = true;
            break;
        };
        if (has_this_bias) {
            const bf = try a.alloc(f32, rank);
            @memset(bf, 0.0);
            for (bias_entries) |be| if (be.layer == layer_id) {
                bf[be.dir] = @floatCast(be.val);
            };
            biases_f32 = bf;
        }

        out_layers[li] = .{
            .layer_id = layer_id,
            .dirs = dirs_f32,
            .probes = probes_f32,
            .alphas = alphas,
            .biases = biases_f32,
            .tau = l_tau,
        };
    }

    if (has_probes and max_probe_norm > 4.0) {
        try warnings.append(a, try std.fmt.allocPrint(a, "Large oblique probe gain (max ||w||={d:.2} > 4.0); check shrinkage gamma", .{max_probe_norm}));
    }

    // 17. Provenance env mismatch warnings (non-fatal)
    if (expect.quant_sha256.len > 0) {
        if (file.str("controlvector.env.quant_sha256")) |v_qsha| {
            if (v_qsha.len > 0 and !std.ascii.eqlIgnoreCase(v_qsha, expect.quant_sha256)) {
                try warnings.append(a, try std.fmt.allocPrint(a, "quant_sha256 mismatch: vector '{s}' != loaded '{s}'", .{ v_qsha[0..@min(v_qsha.len, 12)], expect.quant_sha256[0..@min(expect.quant_sha256.len, 12)] }));
            }
        }
    }
    if (expect.kv_cache_quant.len > 0) {
        if (file.str("controlvector.env.kv_cache_quant")) |v_kvq| {
            if (v_kvq.len > 0 and !std.ascii.eqlIgnoreCase(v_kvq, expect.kv_cache_quant)) {
                try warnings.append(a, try std.fmt.allocPrint(a, "kv_cache_quant mismatch: vector '{s}' != loaded '{s}'", .{ v_kvq, expect.kv_cache_quant }));
            }
        }
    }

    const hp = try a.dupe(u8, hook_point);
    var cv: ControlVector = .{
        .arena = arena,
        .layout = layout,
        .mode = mode,
        .spec_version = spec_ver,
        .rank = rank,
        .width = width,
        .hook_point = hp,
        .alpha_default = alpha_default,
        .clamp = clamp,
        .clamp_tau = clamp_tau,
        .stream_convention = stream_conv,
        .apply_scope = apply_scope,
        .preserve_norm = preserve_norm,
        .oblique = has_probes or bias_entries.len > 0,
        .is_noop = all_zero_alpha,
        .layers = out_layers,
        .content_sha256 = sha_unified_hex,
        .runtime_digest = undefined,
        .warnings = warnings.items,
    };
    cv.runtime_digest = computeRuntimeDigest(&cv);
    return cv;
}

fn verifyFullRankCoverage(entries: []const IndexedFloat, rank: u32, key_name: []const u8, why: *Why) Error!void {
    for (entries) |e| {
        var mask: u64 = 0;
        for (entries) |other| {
            if (other.layer == e.layer) mask |= (@as(u64, 1) << @intCast(other.dir));
        }
        const want: u64 = if (rank == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rank)) - 1;
        if (mask != want) {
            return refuse(why, "{s}: layer {d} must cover all direction indices 0..{d}", .{ key_name, e.layer, rank - 1 });
        }
    }
}

/// Canonical SHA-256 of the complete runtime operator (Conformance Item 16).
pub fn computeRuntimeDigest(cv: *const ControlVector) [64]u8 {
    var h: std.crypto.hash.sha2.Sha256 = .init(.{});
    h.update("cvec-runtime-v1\x00");
    h.update(&cv.content_sha256);
    h.update("\x00");
    h.update(cv.layout.name());
    h.update("|");
    h.update(cv.mode.name());
    h.update("|");
    h.update(cv.hook_point);
    h.update("|");
    h.update(cv.stream_convention.name());
    h.update("|");
    h.update(cv.clamp.name());
    h.update("|");
    h.update(cv.apply_scope.name());
    h.update("|");
    var hdr_buf: [24]u8 = undefined;
    std.mem.writeInt(u32, hdr_buf[0..4], cv.rank, .little);
    std.mem.writeInt(u64, hdr_buf[4..12], cv.width, .little);
    std.mem.writeInt(u32, hdr_buf[12..16], @bitCast(cv.alpha_default), .little);
    std.mem.writeInt(u32, hdr_buf[16..20], @bitCast(cv.clamp_tau), .little);
    hdr_buf[20] = @intFromBool(cv.preserve_norm);
    hdr_buf[21] = @intFromBool(cv.oblique);
    hdr_buf[22] = @intFromBool(cv.is_noop);
    hdr_buf[23] = 0;
    h.update(&hdr_buf);

    for (cv.layers) |l| {
        var lbuf: [12]u8 = undefined;
        std.mem.writeInt(u32, lbuf[0..4], l.layer_id, .little);
        std.mem.writeInt(u32, lbuf[4..8], @bitCast(l.tau), .little);
        lbuf[8] = @intFromBool(l.probes != null);
        lbuf[9] = @intFromBool(l.biases != null);
        lbuf[10] = 0;
        lbuf[11] = 0;
        h.update(&lbuf);
        for (l.alphas) |al| {
            var fb: [4]u8 = undefined;
            std.mem.writeInt(u32, &fb, @bitCast(al), .little);
            h.update(&fb);
        }
        if (l.biases) |bs| {
            for (bs) |bv| {
                var fb: [4]u8 = undefined;
                std.mem.writeInt(u32, &fb, @bitCast(bv), .little);
                h.update(&fb);
            }
        }
        if (l.probes) |ps| {
            for (ps) |pv| {
                var fb: [4]u8 = undefined;
                std.mem.writeInt(u32, &fb, @bitCast(pv), .little);
                h.update(&fb);
            }
        }
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return std.fmt.bytesToHex(out, .lower);
}

test "glp_v4: parse rank-2 oblique relu + biases + preserve_norm and verify runtime_digest distinction" {
    const a = std.testing.allocator;
    const width = 4;
    // Orthonormal V = [e0, e1], biorthogonal W = [e0 + 0.5*e2, e1 - 0.3*e3]
    const v0 = [_]f32{ 1, 0, 0, 0 };
    const v1 = [_]f32{ 0, 1, 0, 0 };
    const w0 = [_]f32{ 1, 0, 0.5, 0 };
    const w1 = [_]f32{ 0, 1, 0, -0.3 };

    var sha_h: std.crypto.hash.sha2.Sha256 = .init(.{});
    inline for (.{ v0, v1, w0, w1 }) |arr| sha_h.update(std.mem.sliceAsBytes(&arr));
    var digest: [32]u8 = undefined;
    sha_h.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);

    const dims = [_]u64{width};
    const entries = [_]gguf.Entry{
        .{ .key = "general.architecture", .value = .{ .string = "controlvector" } },
        .{ .key = "glp.spec_version", .value = .{ .u32v = 4 } },
        .{ .key = "glp.mode", .value = .{ .string = "project" } },
        .{ .key = "glp.rank", .value = .{ .u32v = 2 } },
        .{ .key = "glp.orthonormal", .value = .{ .boolv = true } },
        .{ .key = "glp.alpha_default", .value = .{ .f32v = 1.35 } },
        .{ .key = "glp.dir_scales", .value = .{ .string = "1.0,0.5" } },
        .{ .key = "glp.hook_point", .value = .{ .string = residual_site } },
        .{ .key = "glp.clamp", .value = .{ .string = "relu" } },
        .{ .key = "glp.layer_biases", .value = .{ .string = "2.0:0.25,2.1:-0.1" } },
        .{ .key = "glp.orientation_margin", .value = .{ .string = "2.0:1.5,2.1:1.1" } },
        .{ .key = "glp.stream_convention", .value = .{ .string = "single" } },
        .{ .key = "glp.content_sha256", .value = .{ .string = &hex } },
        .{ .key = "controlvector.preserve_norm", .value = .{ .boolv = true } },
    };
    const tensors = [_]gguf.OutTensor{
        .{ .name = "direction.2", .dims = &dims, .kind = gguf.f32_type, .data = std.mem.sliceAsBytes(&v0) },
        .{ .name = "direction.2.1", .dims = &dims, .kind = gguf.f32_type, .data = std.mem.sliceAsBytes(&v1) },
        .{ .name = "probe.2", .dims = &dims, .kind = gguf.f32_type, .data = std.mem.sliceAsBytes(&w0) },
        .{ .name = "probe.2.1", .dims = &dims, .kind = gguf.f32_type, .data = std.mem.sliceAsBytes(&w1) },
    };
    const bytes = try gguf.write(a, &entries, &tensors);
    defer a.free(bytes);

    var why: Why = .{};
    var cv = try parse(a, bytes, .{ .hidden_size = 4, .num_streams = 1, .num_layers = 8 }, &why);
    defer cv.deinit();

    try std.testing.expectEqual(Mode.project, cv.mode);
    try std.testing.expectEqual(Clamp.relu, cv.clamp);
    try std.testing.expectEqual(@as(u32, 2), cv.rank);
    try std.testing.expect(cv.oblique);
    try std.testing.expect(cv.preserve_norm);
    try std.testing.expectEqual(@as(usize, 0), cv.warnings.len);

    // Override alpha -> distinct runtime_digest, alpha=0 -> is_noop
    var cv_zero = try cv.withAlphaOverride(a, 0.0);
    defer cv_zero.deinit();
    try std.testing.expect(cv_zero.is_noop);
    try std.testing.expect(!std.mem.eql(u8, &cv.runtime_digest, &cv_zero.runtime_digest));
}

test "glp_v5: spec_version, strict bool, conflict checks, add+preserve_norm, and norm floor" {
    const a = std.testing.allocator;
    const v0 = [_]f32{ 1, 0, 0, 0 };
    const dims = [_]u64{4};
    var sha_h: std.crypto.hash.sha2.Sha256 = .init(.{});
    sha_h.update(std.mem.sliceAsBytes(&v0));
    var digest: [32]u8 = undefined;
    sha_h.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    const tensors = [_]gguf.OutTensor{
        .{ .name = "direction.2", .dims = &dims, .kind = gguf.f32_type, .data = std.mem.sliceAsBytes(&v0) },
    };
    const expect: ModelExpectation = .{ .hidden_size = 4, .num_streams = 1, .num_layers = 8 };

    const helper = struct {
        fn buildAndParse(alloc: std.mem.Allocator, sv: u32, mode_s: []const u8, extra: []const gguf.Entry, exp: ModelExpectation, hhex: []const u8, ts: []const gguf.OutTensor, why: *Why) !ControlVector {
            var list: std.ArrayList(gguf.Entry) = .empty;
            defer list.deinit(alloc);
            try list.appendSlice(alloc, &.{
                .{ .key = "general.architecture", .value = .{ .string = "controlvector" } },
                .{ .key = "glp.spec_version", .value = .{ .u32v = sv } },
                .{ .key = "glp.mode", .value = .{ .string = mode_s } },
                .{ .key = "glp.hook_point", .value = .{ .string = residual_site } },
                .{ .key = "glp.content_sha256", .value = .{ .string = hhex } },
            });
            try list.appendSlice(alloc, extra);
            const buf = try gguf.write(alloc, list.items, ts);
            defer alloc.free(buf);
            return parse(alloc, buf, exp, why);
        }
    };

    // Valid v5 with native keys + matching legacy aliases
    var why: Why = .{};
    var ok_cv = try helper.buildAndParse(a, 5, "project", &.{
        .{ .key = "glp.apply_scope", .value = .{ .string = "decode_only" } },
        .{ .key = "controlvector.apply_scope", .value = .{ .string = "decode_only" } },
        .{ .key = "glp.preserve_norm", .value = .{ .boolv = true } },
        .{ .key = "controlvector.preserve_norm", .value = .{ .boolv = true } },
    }, expect, &hex, &tensors, &why);
    defer ok_cv.deinit();
    try std.testing.expectEqual(@as(u32, 5), ok_cv.spec_version);
    try std.testing.expectEqual(ApplyScope.decode_only, ok_cv.apply_scope);
    try std.testing.expect(ok_cv.preserve_norm);

    // Norm floor <= 1e-6 skips rescale cleanly (no NaN/Inf)
    var tiny = [_]f32{ 1e-7, 0, 0, 0 };
    ok_cv.applyCpu(&tiny, 1, 1, 4, 2);
    for (tiny) |x| try std.testing.expect(std.math.isFinite(x));

    // Zero-edit (orthogonal vector) is untouched
    var orth = [_]f32{ 0, 3, 4, 0 };
    ok_cv.applyCpu(&orth, 1, 1, 4, 2);
    try std.testing.expectEqual(@as(f32, 3), orth[1]);
    try std.testing.expectEqual(@as(f32, 4), orth[2]);

    // Fail-closed matrix
    const BadCase = struct { sv: u32, mode_s: []const u8, extra: []const gguf.Entry };
    const bads = [_]BadCase{
        .{ .sv = 4, .mode_s = "project", .extra = &.{.{ .key = "glp.apply_scope", .value = .{ .string = "all" } }} },
        .{ .sv = 4, .mode_s = "project", .extra = &.{.{ .key = "glp.preserve_norm", .value = .{ .boolv = false } }} },
        .{ .sv = 6, .mode_s = "project", .extra = &.{} },
        .{ .sv = 5, .mode_s = "project", .extra = &.{.{ .key = "glp.apply_scope", .value = .{ .string = "prefill_only" } }} },
        .{ .sv = 5, .mode_s = "project", .extra = &.{.{ .key = "glp.preserve_norm", .value = .{ .u32v = 1 } }} },
        .{ .sv = 5, .mode_s = "project", .extra = &.{.{ .key = "glp.preserve_norm", .value = .{ .string = "true" } }} },
        .{ .sv = 5, .mode_s = "add", .extra = &.{.{ .key = "glp.preserve_norm", .value = .{ .boolv = true } }} },
        .{ .sv = 5, .mode_s = "project", .extra = &.{
            .{ .key = "glp.apply_scope", .value = .{ .string = "decode_only" } },
            .{ .key = "controlvector.apply_scope", .value = .{ .string = "all" } },
        } },
        .{ .sv = 5, .mode_s = "project", .extra = &.{
            .{ .key = "glp.preserve_norm", .value = .{ .boolv = true } },
            .{ .key = "controlvector.preserve_norm", .value = .{ .boolv = false } },
        } },
    };
    for (bads) |bc| {
        why = .{};
        try std.testing.expectError(error.BadControlVector, helper.buildAndParse(a, bc.sv, bc.mode_s, bc.extra, expect, &hex, &tensors, &why));
    }
}
