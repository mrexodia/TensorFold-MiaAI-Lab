//! Tier 1 (`GET /v1/control_vectors`) and Tier 2 (`/v1/diagnostics/*`) HTTP routes.
const std = @import("std");
const Allocator = std.mem.Allocator;
const api = @import("engine_api");
const glp_v4 = api.glp_v4;
const diag_api = api.diagnostics_api;
const safetensors = api.glp_safetensors;
const json = @import("json.zig");
const Value = json.Value;
const errors = @import("errors.zig");
const Cx = errors.Cx;
const http_conn = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const multipart = @import("multipart.zig");
const routes = @import("routes.zig");
const cvec_store = @import("control_vector_store.zig");
const clock = @import("clock.zig");
const Server = @import("server.zig").Server;
const Conn = http_conn.Conn;

fn hexDigit(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

fn percentDecode(a: Allocator, raw: []const u8) Allocator.Error!?[]const u8 {
    if (std.mem.indexOfAny(u8, raw, "%+") == null) return null;
    var out = try a.alloc(u8, raw.len);
    var n: usize = 0;
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '%' and i + 2 < raw.len) {
            if (hexDigit(raw[i + 1])) |hi| if (hexDigit(raw[i + 2])) |lo| {
                out[n] = (hi << 4) | lo;
                n += 1;
                i += 3;
                continue;
            };
        }
        out[n] = if (raw[i] == '+') ' ' else raw[i];
        n += 1;
        i += 1;
    }
    return out[0..n];
}

pub const delete_prefix = "/v1/diagnostics/control_vectors/";

/// Max upload body for POST /v1/diagnostics/control_vectors (256 MiB).
const max_glp_upload_bytes: usize = 256 << 20;
/// Max JSON body for capture/logprobs requests (64 MiB).
const max_diag_json_bytes: usize = 64 << 20;

fn sendError(conn: *Conn, a: Allocator, code: u16, kind: []const u8, err_code: []const u8, message: []const u8) void {
    const inner = json.newObject(a) catch return;
    inner.put(a, "message", .{ .string = message }) catch return;
    inner.put(a, "type", .{ .string = kind }) catch return;
    inner.put(a, "code", .{ .string = err_code }) catch return;
    const outer = json.newObject(a) catch return;
    outer.put(a, "error", .{ .object = inner }) catch return;
    routes.sendValue(conn, a, code, .{ .object = outer });
}

fn sendBinary(conn: *Conn, code: u16, content_type: []const u8, body: []const u8) void {
    sendBinaryOr(conn, code, content_type, body) catch {};
}

fn sendBinaryOr(conn: *Conn, code: u16, content_type: []const u8, body: []const u8) !void {
    try conn.startResponse(code, null);
    try conn.addHeader("Content-Type", content_type);
    var len_buf: [24]u8 = undefined;
    try conn.addHeader("Content-Length", try std.fmt.bufPrint(&len_buf, "{d}", .{body.len}));
    if (conn.close) try conn.addHeader("Connection", "close");
    try conn.finish(body);
}

/// Extract a query parameter value from `raw_path` (e.g. `/v1/diagnostics/control_vectors?name=foo`).
fn queryParam(a: Allocator, raw_path: []const u8, key: []const u8) Allocator.Error!?[]const u8 {
    const q = std.mem.indexOfScalar(u8, raw_path, '?') orelse return null;
    const query = raw_path[q + 1 ..];
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (!std.mem.eql(u8, pair[0..eq], key)) continue;
        const raw_val = pair[eq + 1 ..];
        return (try percentDecode(a, raw_val)) orelse raw_val;
    }
    return null;
}

/// Build ModelExpectation from live DiagnosticsMeta.
pub fn expectationFromMeta(srv: *const Server, a: Allocator, meta: api.DiagnosticsMeta) glp_v4.ModelExpectation {
    const qsha = computeQuantSha256(srv, a, meta);
    const qsha_copy = a.dupe(u8, &qsha) catch "";
    return .{
        .hidden_size = meta.hidden_size,
        .num_streams = meta.num_streams,
        .num_layers = meta.num_layers,
        .quant_sha256 = qsha_copy,
        .kv_cache_quant = meta.kv_cache_quant,
    };
}

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn computeQuantSha256(srv: *const Server, a: Allocator, meta: api.DiagnosticsMeta) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("tensorfold-quant-v1\n");
    hasher.update(meta.engine);
    hasher.update("\n");
    hasher.update(meta.quant_spec);
    hasher.update("\n");
    hasher.update(meta.kv_cache_quant);
    hasher.update("\n");
    hasher.update(srv.config.served_name);
    hasher.update("\n");
    if (srv.config.model_dir.len > 0) {
        const dir = std.Io.Dir.cwd();
        if (std.fs.path.join(a, &.{ srv.config.model_dir, "config.json" })) |p| {
            if (dir.readFileAlloc(srv.io, p, a, .limited(4 << 20))) |bytes| {
                hasher.update(bytes);
            } else |_| {}
        } else |_| {}
        if (std.fs.path.join(a, &.{ srv.config.model_dir, "model.safetensors.index.json" })) |p| {
            if (dir.readFileAlloc(srv.io, p, a, .limited(16 << 20))) |bytes| {
                hasher.update(bytes);
            } else |_| {}
        } else |_| {}
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

/// GET /v1/control_vectors
pub fn listControlVectors(srv: *Server, conn: *Conn, a: Allocator) void {
    const snap = srv.cvecs.snapshot(srv.gpa, srv.io) catch return sendError(conn, a, 500, "server_error", "out_of_memory", "out of memory");
    defer {
        for (snap.entries) |e| e.release();
        srv.gpa.free(snap.entries);
        if (snap.default_name) |d| srv.gpa.free(d);
    }

    const root = json.newObject(a) catch return;
    if (snap.default_name) |d| {
        root.put(a, "default_control_vector", .{ .string = a.dupe(u8, d) catch return }) catch return;
    } else {
        root.put(a, "default_control_vector", .null) catch return;
    }

    const arr = a.alloc(Value, snap.entries.len) catch return;
    for (snap.entries, arr) |e, *slot| {
        const o = json.newObject(a) catch return;
        const alias = std.fmt.allocPrint(a, "{s}@{s}", .{ srv.config.served_name, e.name }) catch return;
        o.put(a, "name", .{ .string = a.dupe(u8, e.name) catch return }) catch return;
        o.put(a, "model_alias", .{ .string = alias }) catch return;
        o.put(a, "layout", .{ .string = e.cv.layout.name() }) catch return;
        o.put(a, "mode", .{ .string = e.cv.mode.name() }) catch return;
        o.put(a, "spec_version", json.intValue(a, e.cv.spec_version) catch return) catch return;
        o.put(a, "rank", json.intValue(a, e.cv.rank) catch return) catch return;
        o.put(a, "hook_point", .{ .string = a.dupe(u8, e.cv.hook_point) catch return }) catch return;
        o.put(a, "alpha_default", .{ .float = @floatCast(e.cv.alpha_default) }) catch return;

        const layers_val = a.alloc(Value, e.cv.layers.len) catch return;
        for (e.cv.layers, layers_val) |l, *ls| {
            ls.* = json.intValue(a, l.layer_id) catch return;
        }
        o.put(a, "layers", .{ .array = layers_val }) catch return;
        o.put(a, "content_sha256", .{ .string = a.dupe(u8, &e.cv.content_sha256) catch return }) catch return;
        o.put(a, "runtime_digest", .{ .string = a.dupe(u8, &e.cv.runtime_digest) catch return }) catch return;

        const warns_val = a.alloc(Value, e.cv.warnings.len) catch return;
        for (e.cv.warnings, warns_val) |w, *ws| {
            ws.* = .{ .string = a.dupe(u8, w) catch return };
        }
        o.put(a, "provenance_warnings", .{ .array = warns_val }) catch return;
        slot.* = .{ .object = o };
    }
    root.put(a, "control_vectors", .{ .array = arr }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = root });
}

/// GET /v1/diagnostics/info
pub fn info(srv: *Server, conn: *Conn, a: Allocator) void {
    const meta = srv.engine.diagnosticsMeta() orelse {
        return sendError(conn, a, 501, "not_implemented_error", "diagnostics_unsupported", "this engine does not support /v1/diagnostics/*");
    };
    const o = json.newObject(a) catch return;
    o.put(a, "protocol_version", json.intValue(a, 1) catch return) catch return;
    o.put(a, "engine", .{ .string = meta.engine }) catch return;
    o.put(a, "engine_version", .{ .string = srv.config.engine_version }) catch return;
    o.put(a, "server", .{ .string = "tensorfold" }) catch return;
    o.put(a, "model_id", .{ .string = srv.config.served_name }) catch return;

    const qsha = computeQuantSha256(srv, a, meta);
    o.put(a, "quant_sha256", .{ .string = a.dupe(u8, &qsha) catch return }) catch return;
    o.put(a, "quant_spec", .{ .string = meta.quant_spec }) catch return;
    o.put(a, "num_layers", json.intValue(a, meta.num_layers) catch return) catch return;
    o.put(a, "hidden_size", json.intValue(a, meta.hidden_size) catch return) catch return;
    o.put(a, "num_streams", json.intValue(a, meta.num_streams) catch return) catch return;
    o.put(a, "kv_cache_quant", .{ .string = meta.kv_cache_quant }) catch return;
    const ctx_len: u32 = if (srv.info.context_window > 0) srv.info.context_window else meta.context_length;
    o.put(a, "context_length", json.intValue(a, ctx_len) catch return) catch return;

    const sites_arr = a.alloc(Value, meta.supported_sites.len) catch return;
    for (meta.supported_sites, sites_arr) |s, *slot| slot.* = .{ .string = s };
    o.put(a, "supported_sites", .{ .array = sites_arr }) catch return;

    const modes_arr = a.alloc(Value, meta.supported_stream_modes.len) catch return;
    for (meta.supported_stream_modes, modes_arr) |m, *slot| slot.* = .{ .string = m };
    o.put(a, "supported_stream_modes", .{ .array = modes_arr }) catch return;

    const tmpl = srv.text.templateSource();
    if (tmpl.len > 0) {
        const tsha = sha256Hex(tmpl);
        o.put(a, "chat_template_sha256", .{ .string = a.dupe(u8, &tsha) catch return }) catch return;
        o.put(a, "chat_template", .{ .string = tmpl }) catch return;
    } else {
        o.put(a, "chat_template_sha256", .{ .string = "" }) catch return;
        o.put(a, "chat_template", .null) catch return;
    }

    if (srv.markers.open.len > 0 and srv.markers.close.len > 0) {
        const tags = a.alloc(Value, 2) catch return;
        tags[0] = .{ .string = srv.markers.open };
        tags[1] = .{ .string = srv.markers.close };
        o.put(a, "reasoning_tags", .{ .array = tags }) catch return;
    } else {
        o.put(a, "reasoning_tags", .{ .array = &.{} }) catch return;
    }

    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// POST /v1/diagnostics/control_vectors
pub fn registerControlVector(srv: *Server, conn: *Conn, a: Allocator) void {
    const body_res = http_body.read(conn, a, max_glp_upload_bytes) catch {
        return sendError(conn, a, 500, "server_error", "out_of_memory", "out of memory reading upload body");
    };
    const raw_body = switch (body_res) {
        .ok => |b| b,
        .refused => |msg| return sendError(conn, a, 400, "invalid_request_error", "bad_body", msg),
    };

    const meta = srv.engine.diagnosticsMeta() orelse {
        return sendError(conn, a, 501, "not_implemented_error", "diagnostics_unsupported", "this engine does not support /v1/diagnostics/*");
    };

    var name_opt: ?[]const u8 = null;
    var file_bytes: ?[]const u8 = null;

    const ct = conn.header("Content-Type") orelse "";
    if (multipart.boundary(ct)) |bound| {
        const parts = multipart.parse(a, raw_body, bound) catch {
            return sendError(conn, a, 400, "invalid_request_error", "malformed_multipart", "malformed multipart/form-data upload");
        };
        for (parts) |p| {
            if (std.mem.eql(u8, p.name, "name")) {
                name_opt = std.mem.trim(u8, p.body, " \t\r\n");
            } else if (std.mem.eql(u8, p.name, "file")) {
                file_bytes = p.body;
            }
        }
    } else {
        file_bytes = raw_body;
        name_opt = (queryParam(a, conn.path, "name") catch null) orelse conn.header("X-Control-Vector-Name");
    }

    const name = name_opt orelse return sendError(conn, a, 400, "invalid_request_error", "missing_name", "missing control vector name (?name=..., X-Control-Vector-Name, or multipart 'name' field)");
    if (!cvec_store.validName(name)) {
        return sendError(conn, a, 400, "invalid_request_error", "invalid_name", "invalid control vector name (empty, reserved 'stock', or contains forbidden characters)");
    }
    const payload = file_bytes orelse return sendError(conn, a, 400, "invalid_request_error", "missing_file", "missing control vector binary payload");
    if (payload.len == 0) {
        return sendError(conn, a, 400, "invalid_request_error", "empty_file", "control vector payload is empty");
    }

    const expect = expectationFromMeta(srv, a, meta);
    var why: glp_v4.Why = .{};
    var cv = glp_v4.parse(srv.gpa, payload, expect, &why) catch |err| {
        const detail = if (why.text().len > 0) why.text() else @errorName(err);
        const msg = std.fmt.allocPrint(a, "invalid GLP control vector: {s}", .{detail}) catch "invalid GLP control vector";
        return sendError(conn, a, 400, "invalid_request_error", "invalid_control_vector", msg);
    };
    errdefer cv.deinit();

    const entry = srv.cvecs.put(srv.gpa, srv.io, name, cv, true) catch {
        return sendError(conn, a, 500, "server_error", "out_of_memory", "out of memory storing control vector");
    };
    defer entry.release();

    const resp = json.newObject(a) catch return;
    resp.put(a, "name", .{ .string = a.dupe(u8, entry.name) catch return }) catch return;
    resp.put(a, "content_sha256", .{ .string = a.dupe(u8, &entry.cv.content_sha256) catch return }) catch return;
    resp.put(a, "runtime_digest", .{ .string = a.dupe(u8, &entry.cv.runtime_digest) catch return }) catch return;

    const layers_arr = a.alloc(Value, entry.cv.layers.len) catch return;
    for (entry.cv.layers, layers_arr) |l, *ls| ls.* = json.intValue(a, l.layer_id) catch return;
    resp.put(a, "layers", .{ .array = layers_arr }) catch return;
    resp.put(a, "cache_isolated", .{ .bool = true }) catch return;

    const warns_arr = a.alloc(Value, entry.cv.warnings.len) catch return;
    for (entry.cv.warnings, warns_arr) |w, *ws| ws.* = .{ .string = a.dupe(u8, w) catch return };
    resp.put(a, "provenance_warnings", .{ .array = warns_arr }) catch return;

    routes.sendValue(conn, a, 200, .{ .object = resp });
}

/// DELETE /v1/diagnostics/control_vectors/{name}
pub fn deleteControlVector(srv: *Server, conn: *Conn, a: Allocator, raw_name: []const u8) void {
    const name = (percentDecode(a, raw_name) catch null) orelse raw_name;
    if (!srv.cvecs.delete(srv.io, name)) {
        return sendError(conn, a, 404, "invalid_request_error", "control_vector_not_found", "control vector not found");
    }
    const resp = json.newObject(a) catch return;
    resp.put(a, "deleted", .{ .bool = true }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = resp });
}

const PositionMode = union(enum) {
    last,
    offset: i64,
    all,
    sample: usize,
    after_think,
};

fn parsePositionMode(val: ?Value) error{InvalidPosition}!PositionMode {
    const v = val orelse return .last;
    switch (v) {
        .null => return .last,
        .int => {
            const idx = v.int64() orelse return error.InvalidPosition;
            return .{ .offset = idx };
        },
        .string => |s| {
            if (std.mem.eql(u8, s, "last_prompt_token") or std.mem.eql(u8, s, "last")) return .last;
            if (std.mem.eql(u8, s, "all")) return .all;
            if (std.mem.eql(u8, s, "after_think")) return .after_think;
            if (std.mem.startsWith(u8, s, "sample_")) {
                const k = std.fmt.parseInt(usize, s["sample_".len..], 10) catch return error.InvalidPosition;
                if (k == 0) return error.InvalidPosition;
                return .{ .sample = k };
            }
            if (std.fmt.parseInt(i64, s, 10)) |idx| {
                return .{ .offset = idx };
            } else |_| return error.InvalidPosition;
        },
        else => return error.InvalidPosition,
    }
}

fn isMultiPos(mode: PositionMode) bool {
    return switch (mode) {
        .all, .sample => true,
        .last, .offset, .after_think => false,
    };
}

fn formatPositionMeta(a: Allocator, mode: PositionMode) Allocator.Error![]const u8 {
    return switch (mode) {
        .last => "last_prompt_token",
        .all => "all",
        .after_think => "after_think",
        .offset => |idx| std.fmt.allocPrint(a, "{d}", .{idx}),
        .sample => |k| std.fmt.allocPrint(a, "sample_{d}", .{k}),
    };
}

/// Parse a tokenized prompt string (JSON array of int token IDs).
fn parseTokenizedPrompt(a: Allocator, s: []const u8, vocab: u32) error{ InvalidTokens, OutOfMemory }![]u32 {
    const parsed = switch (try json.parse(a, s)) {
        .ok => |v| v,
        .err => return error.InvalidTokens,
    };
    if (parsed != .array or parsed.array.len == 0) return error.InvalidTokens;
    const ids = try a.alloc(u32, parsed.array.len);
    for (parsed.array, ids) |item, *slot| {
        if (item != .int) return error.InvalidTokens;
        const v = item.int64() orelse return error.InvalidTokens;
        if (v < 0 or v >= vocab) return error.InvalidTokens;
        slot.* = @intCast(v);
    }
    return ids;
}

/// POST /v1/diagnostics/capture
pub fn capture(srv: *Server, conn: *Conn, a: Allocator) void {
    const t0 = clock.nowNs(srv.io);
    var cx: Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, max_diag_json_bytes) catch {
        return sendError(conn, a, cx.status(), "invalid_request_error", "invalid_json", cx.message);
    };
    if (body != .object) {
        return sendError(conn, a, 400, "invalid_request_error", "invalid_body", "request body must be a JSON object");
    }

    const meta = srv.engine.diagnosticsMeta() orelse {
        return sendError(conn, a, 501, "not_implemented_error", "diagnostics_unsupported", "this engine does not support /v1/diagnostics/*");
    };

    // prompts
    const prompts_val = body.get("prompts") orelse return sendError(conn, a, 400, "invalid_request_error", "missing_prompts", "missing 'prompts' array");
    if (prompts_val != .array or prompts_val.array.len == 0) {
        return sendError(conn, a, 400, "invalid_request_error", "invalid_prompts", "'prompts' must be a non-empty array of strings");
    }

    // tokenized
    const tokenized: bool = if (body.get("tokenized")) |tv| switch (tv) {
        .bool => |b| b,
        .null => false,
        else => return sendError(conn, a, 400, "invalid_request_error", "invalid_tokenized", "'tokenized' must be a boolean"),
    } else false;

    // sites
    var sites: std.ArrayList([]const u8) = .empty;
    if (body.get("sites")) |sv| {
        if (sv == .null) {
            sites.append(a, meta.supported_sites[0]) catch return;
        } else if (sv == .array and sv.array.len > 0) {
            for (sv.array) |item| {
                if (item != .string) return sendError(conn, a, 400, "invalid_request_error", "invalid_sites", "'sites' elements must be strings");
                var supported = false;
                for (meta.supported_sites) |ok_site| {
                    if (std.mem.eql(u8, ok_site, item.string)) {
                        supported = true;
                        break;
                    }
                }
                if (!supported) {
                    const msg = std.fmt.allocPrint(a, "unsupported capture site '{s}'", .{item.string}) catch "unsupported capture site";
                    return sendError(conn, a, 400, "invalid_request_error", "unsupported_site", msg);
                }
                sites.append(a, item.string) catch return;
            }
        } else {
            return sendError(conn, a, 400, "invalid_request_error", "invalid_sites", "'sites' must be a non-empty array of strings");
        }
    } else {
        sites.append(a, meta.supported_sites[0]) catch return;
    }

    // stream_mode
    const stream_mode_str: []const u8 = if (body.get("stream_mode")) |smv| switch (smv) {
        .null => meta.supported_stream_modes[0],
        .string => |s| s,
        else => return sendError(conn, a, 400, "invalid_request_error", "invalid_stream_mode", "'stream_mode' must be a string"),
    } else meta.supported_stream_modes[0];

    var stream_mode_ok = false;
    for (meta.supported_stream_modes) |m| {
        if (std.mem.eql(u8, m, stream_mode_str)) {
            stream_mode_ok = true;
            break;
        }
    }
    if (!stream_mode_ok) {
        const msg = std.fmt.allocPrint(a, "unsupported stream_mode '{s}'", .{stream_mode_str}) catch "unsupported stream_mode";
        return sendError(conn, a, 400, "invalid_request_error", "unsupported_stream_mode", msg);
    }
    const stream_mode = glp_v4.StreamConvention.parse(stream_mode_str) orelse {
        return sendError(conn, a, 400, "invalid_request_error", "unsupported_stream_mode", "invalid stream_mode");
    };

    // layers
    var layers: std.ArrayList(u32) = .empty;
    if (body.get("layers")) |lv| {
        if (lv == .null) {
            for (0..meta.num_layers) |l| layers.append(a, @intCast(l)) catch return;
        } else if (lv == .array and lv.array.len > 0) {
            for (lv.array) |item| {
                if (item != .int) return sendError(conn, a, 400, "invalid_request_error", "invalid_layers", "'layers' elements must be integers");
                const li = item.int64() orelse return sendError(conn, a, 400, "invalid_request_error", "invalid_layers", "invalid layer index");
                if (li < 0 or li >= meta.num_layers) {
                    const msg = std.fmt.allocPrint(a, "layer index {d} out of range [0, {d})", .{ li, meta.num_layers }) catch "layer index out of range";
                    return sendError(conn, a, 400, "invalid_request_error", "layer_out_of_range", msg);
                }
                const lu: u32 = @intCast(li);
                if (std.mem.indexOfScalar(u32, layers.items, lu) == null) {
                    layers.append(a, lu) catch return;
                }
            }
            std.mem.sort(u32, layers.items, {}, std.sort.asc(u32));
        } else {
            return sendError(conn, a, 400, "invalid_request_error", "invalid_layers", "'layers' must be null or a non-empty integer array");
        }
    } else {
        for (0..meta.num_layers) |l| layers.append(a, @intCast(l)) catch return;
    }

    // position
    const pos_mode = parsePositionMode(body.get("position")) catch {
        return sendError(conn, a, 400, "invalid_request_error", "invalid_position", "invalid 'position' (expected 'last_prompt_token', 'last', 'all', 'sample_K', 'after_think', or integer)");
    };

    // control_vector (Tier 2: NEVER inherits default_control_vector)
    const cv_entry = srv.cvecs.resolveTier2(srv.gpa, srv.io, &cx, body.get("control_vector")) catch {
        return sendError(conn, a, cx.status(), "invalid_request_error", "invalid_control_vector", cx.message);
    };
    defer if (cv_entry) |e| e.release();

    // Tokenize all prompts and compute capture positions per prompt
    const n_prompts = prompts_val.array.len;
    const tok_prompts = a.alloc([]const u32, n_prompts) catch return;
    const pos_lists = a.alloc([]const u32, n_prompts) catch return;
    const token_counts = a.alloc(usize, n_prompts) catch return;

    const ctx_limit: usize = if (srv.info.context_window > 0) srv.info.context_window else meta.context_length;

    for (prompts_val.array, 0..) |pv, p_idx| {
        if (pv != .string) return sendError(conn, a, 400, "invalid_request_error", "invalid_prompts", "'prompts' elements must be strings");
        const ids: []const u32 = if (tokenized)
            parseTokenizedPrompt(a, pv.string, meta.vocab_size) catch |err| switch (err) {
                error.OutOfMemory => return sendError(conn, a, 500, "server_error", "out_of_memory", "out of memory"),
                error.InvalidTokens => return sendError(conn, a, 400, "invalid_request_error", "invalid_tokens", "tokenized prompt must be a non-empty JSON array of valid token IDs"),
            }
        else
            srv.text.encode(a, pv.string, true) catch {
                return sendError(conn, a, 500, "server_error", "tokenize_failed", "failed to tokenize prompt");
            };
        if (ids.len == 0) {
            return sendError(conn, a, 400, "invalid_request_error", "empty_prompt", "prompt tokenized to 0 tokens");
        }
        if (ctx_limit > 0 and ids.len > ctx_limit) {
            return sendError(conn, a, 400, "invalid_request_error", "context_length_exceeded", "prompt exceeds context_length");
        }
        tok_prompts[p_idx] = ids;
        token_counts[p_idx] = ids.len;

        const seq_len = ids.len;
        switch (pos_mode) {
            .last => {
                const arr = a.alloc(u32, 1) catch return;
                arr[0] = @intCast(seq_len - 1);
                pos_lists[p_idx] = arr;
            },
            .offset => |raw_off| {
                const clamped: usize = if (raw_off < 0) blk: {
                    const shifted = @as(i64, @intCast(seq_len)) + raw_off;
                    break :blk @intCast(@max(0, @min(shifted, @as(i64, @intCast(seq_len - 1)))));
                } else @intCast(@min(raw_off, @as(i64, @intCast(seq_len - 1))));
                const arr = a.alloc(u32, 1) catch return;
                arr[0] = @intCast(clamped);
                pos_lists[p_idx] = arr;
            },
            .all => {
                const arr = a.alloc(u32, seq_len) catch return;
                for (0..seq_len) |t| arr[t] = @intCast(t);
                pos_lists[p_idx] = arr;
            },
            .sample => |k| {
                const n = @min(k, seq_len);
                const arr = a.alloc(u32, n) catch return;
                if (n == 1) {
                    arr[0] = 0;
                } else {
                    for (0..n) |i| {
                        const f = @as(f64, @floatFromInt(i)) * @as(f64, @floatFromInt(seq_len - 1)) / @as(f64, @floatFromInt(n - 1));
                        arr[i] = @intFromFloat(@floor(f));
                    }
                }
                pos_lists[p_idx] = arr;
            },
            .after_think => {
                // Capture first token after closing think tag if present in prompt, else last prompt token.
                var target: usize = seq_len - 1;
                if (srv.think_close_end) |cid| {
                    var i: usize = seq_len;
                    while (i > 0) {
                        i -= 1;
                        if (ids[i] == cid) {
                            target = @min(i + 1, seq_len - 1);
                            break;
                        }
                    }
                }
                const arr = a.alloc(u32, 1) catch return;
                arr[0] = @intCast(target);
                pos_lists[p_idx] = arr;
            },
        }
    }

    const cv_ptr: ?*const glp_v4.ControlVector = if (cv_entry) |e| &e.cv else null;
    const spec: diag_api.CaptureSpec = .{
        .prompts = tok_prompts,
        .layers = layers.items,
        .positions = pos_lists,
        .stream_mode = stream_mode,
        .control_vector = cv_ptr,
        .steer_from_pos = 0,
    };

    const res = srv.engine.diagnosticsOp(a, &.{ .capture = spec });
    var cap_out = switch (res) {
        .capture => |c| c,
        .err => |msg| return sendError(conn, a, 500, "server_error", "capture_failed", msg),
        .logprobs => return sendError(conn, a, 500, "server_error", "unexpected_result", "unexpected diagnostics result"),
    };
    defer cap_out.deinit();

    // Build safetensors descriptors for every (prompt, site, layer)
    const multi_pos = isMultiPos(pos_mode);
    const total_tensors = n_prompts * sites.items.len * layers.items.len;
    const tensors = a.alloc(safetensors.TensorF32, total_tensors) catch return;
    var t_idx: usize = 0;

    // Offset calculation in flat cap_out.data:
    // For prompt p, each layer has pos_lists[p].len * row_width floats.
    var prompt_offsets = a.alloc(usize, n_prompts) catch return;
    {
        var off: usize = 0;
        for (0..n_prompts) |p| {
            prompt_offsets[p] = off;
            off += layers.items.len * pos_lists[p].len * cap_out.row_width;
        }
    }

    for (0..n_prompts) |p| {
        const n_pos = pos_lists[p].len;
        const layer_stride = n_pos * cap_out.row_width;
        for (sites.items) |site| {
            for (layers.items, 0..) |layer_id, li| {
                const start = prompt_offsets[p] + li * layer_stride;
                const slice = cap_out.data[start .. start + layer_stride];
                const key_name = std.fmt.allocPrint(a, "p{d}.layer.{d}.{s}", .{ p, layer_id, site }) catch return;

                const shape: []const usize = blk: {
                    if (!multi_pos) {
                        if (stream_mode == .per_stream) {
                            const s = a.alloc(usize, 2) catch return;
                            s[0] = meta.num_streams;
                            s[1] = meta.hidden_size;
                            break :blk s;
                        } else {
                            const s = a.alloc(usize, 1) catch return;
                            s[0] = cap_out.row_width;
                            break :blk s;
                        }
                    } else {
                        if (stream_mode == .per_stream) {
                            const s = a.alloc(usize, 3) catch return;
                            s[0] = n_pos;
                            s[1] = meta.num_streams;
                            s[2] = meta.hidden_size;
                            break :blk s;
                        } else {
                            const s = a.alloc(usize, 2) catch return;
                            s[0] = n_pos;
                            s[1] = cap_out.row_width;
                            break :blk s;
                        }
                    }
                };
                tensors[t_idx] = .{ .name = key_name, .shape = shape, .data = slice };
                t_idx += 1;
            }
        }
    }

    const elapsed_ms: f64 = clock.seconds(clock.nowNs(srv.io) - t0) * 1000.0;
    const qsha = computeQuantSha256(srv, a, meta);
    const pos_str = formatPositionMeta(a, pos_mode) catch return;

    var tc_buf: std.ArrayList(u8) = .empty;
    tc_buf.append(a, '[') catch return;
    for (token_counts, 0..) |tc, i| {
        if (i > 0) tc_buf.append(a, ',') catch return;
        tc_buf.print(a, "{d}", .{tc}) catch return;
    }
    tc_buf.append(a, ']') catch return;

    const elapsed_str = std.fmt.allocPrint(a, "{d:.3}", .{elapsed_ms}) catch return;
    const meta_entries = [_]safetensors.MetaEntry{
        .{ .key = "quant_sha256", .value = &qsha },
        .{ .key = "kv_cache_quant", .value = meta.kv_cache_quant },
        .{ .key = "stream_mode", .value = stream_mode_str },
        .{ .key = "position", .value = pos_str },
        .{ .key = "token_counts", .value = tc_buf.items },
        .{ .key = "elapsed_ms", .value = elapsed_str },
    };

    const st_bytes = safetensors.encodeF32(a, &meta_entries, tensors) catch {
        return sendError(conn, a, 500, "server_error", "encode_failed", "failed to encode safetensors response");
    };
    sendBinary(conn, 200, "application/octet-stream", st_bytes);
}

/// POST /v1/diagnostics/logprobs
pub fn logprobs(srv: *Server, conn: *Conn, a: Allocator) void {
    const t0 = clock.nowNs(srv.io);
    var cx: Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, max_diag_json_bytes) catch {
        return sendError(conn, a, cx.status(), "invalid_request_error", "invalid_json", cx.message);
    };
    if (body != .object) {
        return sendError(conn, a, 400, "invalid_request_error", "invalid_body", "request body must be a JSON object");
    }

    const meta = srv.engine.diagnosticsMeta() orelse {
        return sendError(conn, a, 501, "not_implemented_error", "diagnostics_unsupported", "this engine does not support /v1/diagnostics/*");
    };

    const prompt_val = body.get("prompt") orelse return sendError(conn, a, 400, "invalid_request_error", "missing_prompt", "missing 'prompt' string");
    if (prompt_val != .string) return sendError(conn, a, 400, "invalid_request_error", "invalid_prompt", "'prompt' must be a string");

    const cont_str: ?[]const u8 = if (body.get("continuation")) |cv| switch (cv) {
        .null => null,
        .string => |s| if (s.len > 0) s else null,
        else => return sendError(conn, a, 400, "invalid_request_error", "invalid_continuation", "'continuation' must be a string or null"),
    } else null;

    const top_k: u32 = if (body.get("top_k")) |kv| switch (kv) {
        .null => 64,
        .int => blk: {
            const v = kv.int64() orelse return sendError(conn, a, 400, "invalid_request_error", "invalid_top_k", "'top_k' must be a non-negative integer");
            if (v < 0 or v > 65536) return sendError(conn, a, 400, "invalid_request_error", "invalid_top_k", "'top_k' out of range");
            break :blk @intCast(v);
        },
        else => return sendError(conn, a, 400, "invalid_request_error", "invalid_top_k", "'top_k' must be an integer"),
    } else 64;

    const max_positions: u32 = if (body.get("max_positions")) |mv| switch (mv) {
        .null => 50,
        .int => blk: {
            const v = mv.int64() orelse return sendError(conn, a, 400, "invalid_request_error", "invalid_max_positions", "'max_positions' must be a positive integer");
            if (v < 1 or v > 65536) return sendError(conn, a, 400, "invalid_request_error", "invalid_max_positions", "'max_positions' out of range");
            break :blk @intCast(v);
        },
        else => return sendError(conn, a, 400, "invalid_request_error", "invalid_max_positions", "'max_positions' must be an integer"),
    } else 50;

    const include_prompt_nll: bool = if (body.get("include_prompt_nll")) |iv| switch (iv) {
        .null => false,
        .bool => |b| b,
        else => return sendError(conn, a, 400, "invalid_request_error", "invalid_include_prompt_nll", "'include_prompt_nll' must be a boolean"),
    } else false;

    // Optional target_token_ids: list[list[int]]
    var target_token_ids: ?[]const []const u32 = null;
    if (body.get("target_token_ids")) |ttv| {
        if (ttv != .null) {
            if (ttv != .array) return sendError(conn, a, 400, "invalid_request_error", "invalid_target_token_ids", "'target_token_ids' must be an array of integer arrays");
            const rows = a.alloc([]const u32, ttv.array.len) catch return;
            for (ttv.array, rows) |rv, *slot| {
                if (rv != .array) return sendError(conn, a, 400, "invalid_request_error", "invalid_target_token_ids", "'target_token_ids' entries must be integer arrays");
                const ids = a.alloc(u32, rv.array.len) catch return;
                for (rv.array, ids) |idv, *id_slot| {
                    if (idv != .int) return sendError(conn, a, 400, "invalid_request_error", "invalid_target_token_ids", "'target_token_ids' values must be integers");
                    const n = idv.int64() orelse return sendError(conn, a, 400, "invalid_request_error", "invalid_target_token_ids", "invalid token id");
                    id_slot.* = if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else std.math.maxInt(u32);
                }
                slot.* = ids;
            }
            target_token_ids = rows;
        }
    }

    // control_vector (Tier 2: never inherits default)
    const cv_entry = srv.cvecs.resolveTier2(srv.gpa, srv.io, &cx, body.get("control_vector")) catch {
        return sendError(conn, a, cx.status(), "invalid_request_error", "invalid_control_vector", cx.message);
    };
    defer if (cv_entry) |e| e.release();

    const prompt_ids = srv.text.encode(a, prompt_val.string, true) catch {
        return sendError(conn, a, 500, "server_error", "tokenize_failed", "failed to tokenize prompt");
    };
    if (prompt_ids.len == 0) {
        return sendError(conn, a, 400, "invalid_request_error", "empty_prompt", "prompt tokenized to 0 tokens");
    }

    const cont_ids: []const u32 = if (cont_str) |cs|
        srv.text.encode(a, cs, false) catch {
            return sendError(conn, a, 500, "server_error", "tokenize_failed", "failed to tokenize continuation");
        }
    else
        &.{};

    var full_tokens: []const u32 = prompt_ids;
    var score_positions: []u32 = undefined;
    var scored_tokens: []?u32 = undefined;

    if (cont_ids.len > 0) {
        const n = @min(cont_ids.len, @as(usize, max_positions));
        const combined = a.alloc(u32, prompt_ids.len + n) catch return;
        @memcpy(combined[0..prompt_ids.len], prompt_ids);
        @memcpy(combined[prompt_ids.len..], cont_ids[0..n]);
        full_tokens = combined;

        score_positions = a.alloc(u32, n) catch return;
        scored_tokens = a.alloc(?u32, n) catch return;
        for (0..n) |i| {
            score_positions[i] = @intCast(prompt_ids.len - 1 + i);
            scored_tokens[i] = cont_ids[i];
        }
    } else if (include_prompt_nll and prompt_ids.len >= 2) {
        const n = @min(prompt_ids.len - 1, @as(usize, max_positions));
        const start = prompt_ids.len - n;
        score_positions = a.alloc(u32, n) catch return;
        scored_tokens = a.alloc(?u32, n) catch return;
        for (0..n) |i| {
            score_positions[i] = @intCast(start - 1 + i);
            scored_tokens[i] = prompt_ids[start + i];
        }
    } else {
        score_positions = a.alloc(u32, 1) catch return;
        scored_tokens = a.alloc(?u32, 1) catch return;
        score_positions[0] = @intCast(prompt_ids.len - 1);
        scored_tokens[0] = null;
    }

    const ctx_limit: usize = if (srv.info.context_window > 0) srv.info.context_window else meta.context_length;
    if (ctx_limit > 0 and full_tokens.len > ctx_limit) {
        return sendError(conn, a, 400, "invalid_request_error", "context_length_exceeded", "prompt + continuation exceeds context_length");
    }

    const cv_ptr: ?*const glp_v4.ControlVector = if (cv_entry) |e| &e.cv else null;
    const steer_from: i32 = if (cv_ptr) |cv| blk: {
        if (cv.apply_scope != .decode_only) break :blk 0;
        if (cont_ids.len == 0 and include_prompt_nll and prompt_ids.len >= 2) break :blk 0;
        break :blk @intCast(if (prompt_ids.len > 0) prompt_ids.len - 1 else 0);
    } else 0;

    const spec: diag_api.LogprobsSpec = .{
        .tokens = full_tokens,
        .score_positions = score_positions,
        .scored_tokens = scored_tokens,
        .top_k = top_k,
        .target_token_ids = target_token_ids,
        .control_vector = cv_ptr,
        .steer_from_pos = steer_from,
    };

    const res = srv.engine.diagnosticsOp(a, &.{ .logprobs = spec });
    var lp_out = switch (res) {
        .logprobs => |l| l,
        .err => |msg| return sendError(conn, a, 500, "server_error", "logprobs_failed", msg),
        .capture => return sendError(conn, a, 500, "server_error", "unexpected_result", "unexpected diagnostics result"),
    };
    defer lp_out.deinit();

    const elapsed_ms: f64 = clock.seconds(clock.nowNs(srv.io) - t0) * 1000.0;
    const resp = json.newObject(a) catch return;
    resp.put(a, "num_tokens", json.intValue(a, lp_out.positions.len) catch return) catch return;
    resp.put(a, "mean_nll", .{ .float = lp_out.mean_nll }) catch return;

    const pos_arr = a.alloc(Value, lp_out.positions.len) catch return;
    for (lp_out.positions, pos_arr) |p, *slot| {
        const po = json.newObject(a) catch return;
        po.put(a, "token_id", json.intValue(a, p.token_id) catch return) catch return;
        po.put(a, "token_logprob", .{ .float = p.token_logprob }) catch return;

        const ids_arr = a.alloc(Value, p.top_k_ids.len) catch return;
        for (p.top_k_ids, ids_arr) |id, *is| is.* = json.intValue(a, id) catch return;
        po.put(a, "top_k_ids", .{ .array = ids_arr }) catch return;

        const lps_arr = a.alloc(Value, p.top_k_logprobs.len) catch return;
        for (p.top_k_logprobs, lps_arr) |lp, *ls| ls.* = .{ .float = lp };
        po.put(a, "top_k_logprobs", .{ .array = lps_arr }) catch return;
        slot.* = .{ .object = po };
    }
    resp.put(a, "positions", .{ .array = pos_arr }) catch return;
    resp.put(a, "elapsed_ms", .{ .float = elapsed_ms }) catch return;

    routes.sendValue(conn, a, 200, .{ .object = resp });
}
