//! Tier 2 diagnostics backend (activation capture and teacher-forced logprobs) for DeepSeek-V4.1-Flash TP2/TP4 CUDA.
const std = @import("std");
const Allocator = std.mem.Allocator;
const cuda = @import("cuda");
const lanes = @import("lanes");
const diag = lanes.diagnostics;
const glp_v4 = lanes.glp_v4;
const model = @import("model.zig");
const lanes_mod = @import("lanes.zig");

pub fn backend(ln: *lanes_mod.Lanes) diag.DiagnosticsBackend {
    return .{
        .ctx = ln,
        .meta = metaFn,
        .exec = execFn,
    };
}

fn selfOf(ctx: *anyopaque) *lanes_mod.Lanes {
    return @ptrCast(@alignCast(ctx));
}

fn metaFn(ctx: *anyopaque) diag.ModelMeta {
    const ln = selfOf(ctx);
    const m = ln.m;
    return .{
        .engine = "tensorfold-dsv41",
        .num_layers = @intCast(m.cfg.layers),
        .hidden_size = @intCast(m.cfg.hidden),
        .num_streams = @intCast(m.cfg.hc),
        .vocab_size = @intCast(m.cfg.vocab),
        .kv_cache_quant = "fp4_bf16",
        .quant_spec = "exl3-mul1",
        .context_length = @intCast(m.window_cap),
        .supported_sites = &.{"residual_stream_post_layer"},
        .supported_stream_modes = &.{ "concat", "mean", "per_stream", "single" },
    };
}

fn execFn(ctx: *anyopaque, gpa: Allocator, op: *const diag.DiagOp) diag.DiagResult {
    const ln = selfOf(ctx);
    return switch (op.*) {
        .capture => |spec| runCapture(ln, gpa, spec) catch |err| .{ .err = @errorName(err) },
        .logprobs => |spec| runLogprobs(ln, gpa, spec) catch |err| .{ .err = @errorName(err) },
    };
}

fn rowWidth(m: *const model.Model, mode: glp_v4.StreamConvention) usize {
    return switch (mode) {
        .concat, .per_stream => m.cfg.hc * m.cfg.hidden,
        .mean, .single => m.cfg.hidden,
    };
}

fn runCapture(ln: *lanes_mod.Lanes, gpa: Allocator, spec: diag.CaptureSpec) !diag.DiagResult {
    const m = ln.m;
    if (spec.prompts.len == 0 or spec.layers.len == 0) return error.InvalidCaptureSpec;

    const rw = rowWidth(m, spec.stream_mode);
    var total_floats: usize = 0;
    for (spec.prompts, spec.positions) |p, pos| {
        if (p.len == 0 or pos.len == 0) return error.InvalidCaptureSpec;
        const size = std.mem.alignForward(usize, p.len + m.eng.round_rows + 2, model.chunk_rows);
        if (size > m.request_cap) return error.PromptTooLong;
        total_floats += spec.layers.len * pos.len * rw;
    }

    const out_data = try gpa.alloc(f32, total_floats);
    errdefer gpa.free(out_data);

    var row_idx_dev = try cuda.DeviceBuffer.alloc(m.ctx.d, model.chunk_rows * @sizeOf(i32));
    defer row_idx_dev.free();
    const row_idx_host = try gpa.alloc(i32, model.chunk_rows);
    defer gpa.free(row_idx_host);

    var seq_i32: std.ArrayList(i32) = .empty;
    defer seq_i32.deinit(gpa);

    defer {
        m.joinAhead();
        m.fill_seq = &.{};
        ln.syncControlVector(null, -1, null) catch {};
    }

    var out_off: usize = 0;
    for (spec.prompts, spec.positions) |prompt, pos_list| {
        const prompt_floats = spec.layers.len * pos_list.len * rw;
        var cap_dev = try cuda.DeviceBuffer.alloc(m.ctx.d, prompt_floats * @sizeOf(f32));
        defer cap_dev.free();

        try seq_i32.resize(gpa, prompt.len);
        for (prompt, seq_i32.items) |tok, *dst| dst.* = @intCast(tok);
        const size = std.mem.alignForward(usize, prompt.len + m.eng.round_rows + 2, model.chunk_rows);
        try ln.diagFillBegin(seq_i32.items, size);

        var start: usize = 0;
        var pos_cursor: usize = 0;
        while (start < prompt.len) {
            const n = @min(model.chunk_rows, prompt.len - start);
            const end = start + n;
            var chunk_pos_n: usize = 0;
            const pos_offset = pos_cursor;
            while (pos_cursor < pos_list.len and pos_list[pos_cursor] < end) : (pos_cursor += 1) {
                const gp = pos_list[pos_cursor];
                if (gp >= start) {
                    row_idx_host[chunk_pos_n] = @intCast(gp - start);
                    chunk_pos_n += 1;
                }
            }

            if (chunk_pos_n > 0) {
                const bytes = std.mem.sliceAsBytes(row_idx_host[0..chunk_pos_n]);
                try m.ctx.d.check(m.ctx.d.api.cuMemcpyHtoDAsync_v2(row_idx_dev.ptr, bytes.ptr, bytes.len, m.stream.handle), "cuMemcpyHtoDAsync(cap_rows)");
            }

            var cap_plan: cuda.control_vector.CapturePlan = .{
                .row_indices_dev = row_idx_dev.ptr,
                .num_pos = chunk_pos_n,
                .out_dev = cap_dev.ptr,
                .pos_offset = pos_offset,
                .total_positions = pos_list.len,
                .layers = spec.layers,
                .stream_mode = @intFromEnum(spec.stream_mode),
                .out_dim = rw,
            };

            const cap_sfp: i32 = if (spec.control_vector) |cv|
                (if (cv.apply_scope == .decode_only) @intCast(if (prompt.len > 0) prompt.len - 1 else 0) else spec.steer_from_pos)
            else
                spec.steer_from_pos;
            try ln.syncControlVector(spec.control_vector, cap_sfp, if (chunk_pos_n > 0) &cap_plan else null);
            try ln.diagFillChunk(start, n);
            start = end;
        }

        try m.stream.synchronize();
        const dst_bytes = std.mem.sliceAsBytes(out_data[out_off .. out_off + prompt_floats]);
        try cap_dev.download(0, dst_bytes);
        out_off += prompt_floats;
    }

    return .{ .capture = .{
        .data = out_data,
        .row_width = rw,
        .gpa = gpa,
    } };
}

fn runLogprobs(ln: *lanes_mod.Lanes, gpa: Allocator, spec: diag.LogprobsSpec) !diag.DiagResult {
    const m = ln.m;
    if (spec.tokens.len == 0 or spec.score_positions.len == 0) return error.InvalidLogprobsSpec;
    const size = std.mem.alignForward(usize, spec.tokens.len + m.eng.round_rows + 2, model.chunk_rows);
    if (size > m.request_cap) return error.PromptTooLong;

    const n_pos = spec.score_positions.len;
    const out_positions = try gpa.alloc(diag.LogprobPos, n_pos);
    var filled: usize = 0;
    errdefer {
        for (out_positions[0..filled]) |p| {
            if (p.top_k_ids.len > 0) gpa.free(p.top_k_ids);
            if (p.top_k_logprobs.len > 0) gpa.free(p.top_k_logprobs);
        }
        gpa.free(out_positions);
    }

    const seq_i32 = try gpa.alloc(i32, spec.tokens.len);
    defer gpa.free(seq_i32);
    for (spec.tokens, seq_i32) |tok, *dst| dst.* = @intCast(tok);

    var chunk_rows_buf: std.ArrayList(u32) = .empty;
    defer chunk_rows_buf.deinit(gpa);
    var chunk_orig_buf: std.ArrayList(usize) = .empty;
    defer chunk_orig_buf.deinit(gpa);

    defer {
        m.joinAhead();
        m.fill_seq = &.{};
        ln.syncControlVector(null, -1, null) catch {};
    }

    try ln.diagFillBegin(seq_i32, size);
    try ln.syncControlVector(spec.control_vector, spec.steer_from_pos, null);

    var start: usize = 0;
    var pos_cursor: usize = 0;
    while (start < spec.tokens.len) {
        const n = @min(model.chunk_rows, spec.tokens.len - start);
        const end = start + n;
        try ln.diagFillChunk(start, n);

        chunk_rows_buf.clearRetainingCapacity();
        chunk_orig_buf.clearRetainingCapacity();
        while (pos_cursor < n_pos and spec.score_positions[pos_cursor] < end) : (pos_cursor += 1) {
            const gp = spec.score_positions[pos_cursor];
            if (gp >= start) {
                try chunk_rows_buf.append(gpa, @intCast(gp - start));
                try chunk_orig_buf.append(gpa, pos_cursor);
            }
        }

        if (chunk_rows_buf.items.len > 0) {
            try ln.diagSendHeadRows(chunk_rows_buf.items);
            for (chunk_rows_buf.items, chunk_orig_buf.items) |local_row, orig_idx| {
                try m.headRow(local_row);
                const logits = try m.promptLogitsHost();
                const target_ids = diag.targetIdsForPos(spec.target_token_ids, orig_idx);
                out_positions[orig_idx] = try diag.computeLogprobRowF32(gpa, logits, spec.scored_tokens[orig_idx], spec.top_k, target_ids);
                filled = orig_idx + 1;
            }
        }
        start = end;
    }

    var sum_nll: f64 = 0.0;
    for (out_positions) |p| sum_nll += -p.token_logprob;
    const mean_nll = if (n_pos > 0) sum_nll / @as(f64, @floatFromInt(n_pos)) else 0.0;

    return .{ .logprobs = .{
        .positions = out_positions,
        .mean_nll = mean_nll,
        .gpa = gpa,
    } };
}
