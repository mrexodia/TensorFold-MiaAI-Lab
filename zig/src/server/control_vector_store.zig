//! Thread-safe registry and Tier 1 / Tier 2 resolution for GLP v1-v4 control vectors.
const std = @import("std");
const Allocator = std.mem.Allocator;
const api = @import("engine_api");
const glp_v4 = api.glp_v4;
const json = @import("json.zig");
const errors = @import("errors.zig");
const Cx = errors.Cx;

/// Reference-counted control vector handle safe to hold across concurrent inference and DELETE calls.
pub const Entry = struct {
    gpa: Allocator,
    name: []u8,
    cv: glp_v4.ControlVector,
    ephemeral: bool = true,
    refs: std.atomic.Value(u32) = .init(1),

    pub fn acquire(e: *Entry) void {
        _ = e.refs.fetchAdd(1, .acq_rel);
    }

    pub fn release(e: *Entry) void {
        if (e.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = e.gpa;
            gpa.free(e.name);
            e.cv.deinit();
            gpa.destroy(e);
        }
    }
};

pub const StartupPair = struct {
    name: []const u8,
    path: []const u8,
};

pub const Store = struct {
    mutex: std.Io.Mutex = .init,
    entries: std.ArrayList(*Entry) = .empty,
    default_name: ?[]u8 = null,

    pub fn deinit(self: *Store, gpa: Allocator) void {
        for (self.entries.items) |e| e.release();
        self.entries.deinit(gpa);
        if (self.default_name) |d| gpa.free(d);
        self.default_name = null;
    }

    pub fn setDefault(self: *Store, gpa: Allocator, io: std.Io, name: []const u8) !void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.findLocked(name) == null) return error.UnknownDefaultControlVector;
        const dup = try gpa.dupe(u8, name);
        if (self.default_name) |old| gpa.free(old);
        self.default_name = dup;
    }

    /// Register or replace a control vector by name; takes ownership of `cv`.
    /// Returns a newly acquired ref to the stored Entry (caller must release).
    pub fn put(
        self: *Store,
        gpa: Allocator,
        io: std.Io,
        name: []const u8,
        cv: glp_v4.ControlVector,
        ephemeral: bool,
    ) Allocator.Error!*Entry {
        const name_copy = try gpa.dupe(u8, name);
        errdefer gpa.free(name_copy);
        const entry = try gpa.create(Entry);
        errdefer gpa.destroy(entry);
        entry.* = .{
            .gpa = gpa,
            .name = name_copy,
            .cv = cv,
            .ephemeral = ephemeral,
            .refs = .init(2), // 1 for the store, 1 for the returned caller ref
        };

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.findIndexLocked(name)) |idx| {
            const old = self.entries.items[idx];
            self.entries.items[idx] = entry;
            old.release();
        } else {
            self.entries.append(gpa, entry) catch |e| {
                // Drop both store ref and caller ref cleanly.
                entry.refs.store(1, .release);
                entry.cv = undefined; // caller owns cv on err? No, we take ownership on success only.
                gpa.free(name_copy);
                gpa.destroy(entry);
                return e;
            };
        }
        return entry;
    }

    /// Remove a vector by name. Returns true if found and deleted, false if not found.
    pub fn delete(self: *Store, io: std.Io, name: []const u8) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const idx = self.findIndexLocked(name) orelse return false;
        const old = self.entries.orderedRemove(idx);
        old.release();
        return true;
    }

    /// Snapshot all currently registered entries with acquired refs (caller must release each and free the slice).
    pub fn snapshot(self: *Store, gpa: Allocator, io: std.Io) Allocator.Error!struct {
        entries: []*Entry,
        default_name: ?[]u8,
    } {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const list = try gpa.alloc(*Entry, self.entries.items.len);
        errdefer gpa.free(list);
        for (self.entries.items, list) |e, *slot| {
            e.acquire();
            slot.* = e;
        }
        const def = if (self.default_name) |d| try gpa.dupe(u8, d) else null;
        return .{ .entries = list, .default_name = def };
    }

    /// Resolve a spec string (`"<name>"` or `"<name>:<alpha>"`) into an acquired Entry.
    /// Returns null if unknown name; returns error.InvalidAlpha if `:alpha` is malformed.
    pub fn resolveSpec(
        self: *Store,
        gpa: Allocator,
        io: std.Io,
        spec: []const u8,
    ) (Allocator.Error || error{ InvalidAlpha, UnknownVector })!*Entry {
        const parsed = parseSpec(spec) catch return error.InvalidAlpha;
        const base = blk: {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            const e = self.findLocked(parsed.name) orelse return error.UnknownVector;
            e.acquire();
            break :blk e;
        };
        const alpha_override = parsed.alpha orelse return base;
        defer base.release();

        var cloned = base.cv.withAlphaOverride(gpa, alpha_override) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.BadControlVector => return error.InvalidAlpha,
        };
        errdefer cloned.deinit();
        const name_copy = try gpa.dupe(u8, spec);
        errdefer gpa.free(name_copy);
        const override_entry = try gpa.create(Entry);
        override_entry.* = .{
            .gpa = gpa,
            .name = name_copy,
            .cv = cloned,
            .ephemeral = true,
            .refs = .init(1),
        };
        return override_entry;
    }

    /// Resolve Tier 2 `control_vector` field (never inherits default_control_vector).
    pub fn resolveTier2(
        self: *Store,
        gpa: Allocator,
        io: std.Io,
        cx: *Cx,
        raw_field: ?json.Value,
    ) errors.Refused!?*Entry {
        const val = raw_field orelse return null;
        if (val == .null) return null;
        if (val != .string or val.string.len == 0) {
            return cx.refuse("control_vector must be a non-empty string or null");
        }
        return self.resolveSpec(gpa, io, val.string) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidAlpha => return cx.fail(.request, "control_vector '{s}': invalid alpha override (expected finite float)", .{val.string}),
            error.UnknownVector => return cx.fail(.request, "unknown control_vector '{s}'", .{val.string}),
        };
    }

    /// Resolve Tier 1 control vector according to docs/protocol.md §1.4 precedence rules.
    pub fn resolveTier1(
        self: *Store,
        gpa: Allocator,
        io: std.Io,
        cx: *Cx,
        body: json.Value,
    ) errors.Refused!?*Entry {
        const model_str: ?[]const u8 = if (body.get("model")) |m| (if (m == .string) m.string else null) else null;
        const alias: ?[]const u8 = if (model_str) |ms| splitModelAlias(ms).alias else null;

        const has_field = body == .object and body.object.contains("control_vector");
        const field_val = if (has_field) body.object.get("control_vector").? else null;

        if (has_field) {
            // Explicit `"control_vector": null` forces stock and overrides both @preset and default.
            if (field_val.? == .null) return null;
            if (field_val.? != .string or field_val.?.string.len == 0) {
                return cx.refuse("control_vector must be a non-empty string or null");
            }
            const spec = field_val.?.string;
            if (alias) |al| {
                if (std.mem.eql(u8, al, "stock") or !std.mem.eql(u8, al, spec)) {
                    return cx.fail(.request, "conflicting control vector selection: model alias '@{s}' conflicts with control_vector '{s}'", .{ al, spec });
                }
            }
            return self.resolveSpec(gpa, io, spec) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidAlpha => return cx.fail(.request, "control_vector '{s}': invalid alpha override (expected finite float)", .{spec}),
                error.UnknownVector => return cx.fail(.request, "unknown control_vector '{s}'", .{spec}),
            };
        }

        // Field omitted: check @alias first, then default_control_vector, then stock.
        if (alias) |al| {
            if (std.mem.eql(u8, al, "stock")) return null;
            return self.resolveSpec(gpa, io, al) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidAlpha => return cx.fail(.request, "model alias '@{s}': invalid alpha override", .{al}),
                error.UnknownVector => return cx.fail(.request, "unknown control_vector alias '@{s}'", .{al}),
            };
        }

        // Bare model id: inherit default_control_vector if configured.
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const def_name = self.default_name orelse return null;
        const e = self.findLocked(def_name) orelse return null;
        e.acquire();
        return e;
    }

    fn findLocked(self: *const Store, name: []const u8) ?*Entry {
        const idx = self.findIndexLocked(name) orelse return null;
        return self.entries.items[idx];
    }

    fn findIndexLocked(self: *const Store, name: []const u8) ?usize {
        for (self.entries.items, 0..) |e, i| {
            if (std.mem.eql(u8, e.name, name)) return i;
        }
        return null;
    }
};

pub const ModelSplit = struct {
    base: []const u8,
    alias: ?[]const u8,
};

/// Split `<model_id>@<preset>` into `{ base, alias }`. No `@` -> `{ model, null }`.
pub fn splitModelAlias(model: []const u8) ModelSplit {
    const at = std.mem.lastIndexOfScalar(u8, model, '@') orelse return .{ .base = model, .alias = null };
    if (at == 0 or at + 1 >= model.len) return .{ .base = model, .alias = null };
    return .{ .base = model[0..at], .alias = model[at + 1 ..] };
}

pub const ParsedSpec = struct {
    name: []const u8,
    alpha: ?f32 = null,
};

/// Parse `"<name>"` or `"<name>:<alpha>"` where `<alpha>` is a finite float.
pub fn parseSpec(spec: []const u8) error{InvalidSpec}!ParsedSpec {
    if (spec.len == 0) return error.InvalidSpec;
    const colon = std.mem.lastIndexOfScalar(u8, spec, ':') orelse return .{ .name = spec, .alpha = null };
    if (colon == 0 or colon + 1 >= spec.len) return error.InvalidSpec;
    const alpha_str = spec[colon + 1 ..];
    const alpha = std.fmt.parseFloat(f32, alpha_str) catch return error.InvalidSpec;
    if (!std.math.isFinite(alpha)) return error.InvalidSpec;
    return .{ .name = spec[0..colon], .alpha = alpha };
}

/// Parse a CLI `--control-vector NAME=PATH` argument.
pub fn parseCliPair(raw: []const u8) ?StartupPair {
    const eq = std.mem.indexOfScalar(u8, raw, '=') orelse return null;
    const name = std.mem.trim(u8, raw[0..eq], " \t");
    const path = std.mem.trim(u8, raw[eq + 1 ..], " \t");
    if (name.len == 0 or path.len == 0) return null;
    if (std.mem.eql(u8, name, "stock")) return null;
    if (std.mem.indexOfAny(u8, name, "@:/\\") != null) return null;
    return .{ .name = name, .path = path };
}

/// Validate a vector registration name (reject reserved "stock", empty, path separators, `@`, `:`).
pub fn validName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    if (std.mem.eql(u8, name, "stock")) return false;
    for (name) |ch| {
        if (ch <= 0x20 or ch == 0x7f or ch == '@' or ch == ':' or ch == '/' or ch == '\\') return false;
    }
    return true;
}

test "splitModelAlias and parseSpec" {
    const s1 = splitModelAlias("LFM2.5-24B@calm");
    try std.testing.expectEqualStrings("LFM2.5-24B", s1.base);
    try std.testing.expectEqualStrings("calm", s1.alias.?);

    const s2 = splitModelAlias("LFM2.5-24B@calm:0.75");
    try std.testing.expectEqualStrings("LFM2.5-24B", s2.base);
    try std.testing.expectEqualStrings("calm:0.75", s2.alias.?);

    const p1 = try parseSpec("calm:0.75");
    try std.testing.expectEqualStrings("calm", p1.name);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), p1.alpha.?, 1e-6);

    const p2 = try parseSpec("calm");
    try std.testing.expectEqualStrings("calm", p2.name);
    try std.testing.expect(p2.alpha == null);

    try std.testing.expectError(error.InvalidSpec, parseSpec("calm:nan"));
    try std.testing.expectError(error.InvalidSpec, parseSpec("calm:abc"));
}
